"""Five-scene offline judging. Geometry, protocol and safety remain separate results."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..episode import content_digest, validate_episode
from ..geometry import quat_to_matrix, sustained, world_to_local
from .catalog import SceneTask, load_scene_task
from .evidence import Evidence, MissingEvidence, angles, axis, vector

JUDGE_VERSION = "seven-scene-0.3.2"
REPORT_SCHEMA = "evolabs.vtla_bench.scene_report.v1"


@dataclass(frozen=True)
class SceneResult:
    payload: dict

    @property
    def judge_hash(self):
        return self.payload["judge_hash"]

    def as_dict(self):
        return {**self.payload, "verdict": scene_verdict(self.payload)}


def scene_verdict(payload):
    """Unified verdict, same shape as the BBT report; derived only, never a new ruling."""
    passed = payload["success"]
    reason = None
    if passed is not True:
        violations = payload.get("violations") or []
        missing = payload.get("missing_evidence") or []
        candidates = (
            violations[0].get("name") if violations else None,
            missing[0] if missing else None,
            (payload.get("protocol_fault") or {}).get("reason"),
            payload.get("abort_reason"),
        )
        reason = next((item for item in candidates if item), None)
    return {"passed": passed, "status": payload["outcome"], "reason": reason}


GRAVITY = 9.81


def _steps(e, seconds):
    return math.ceil(seconds / e.dt - 1e-9)


def _run_start(mask, index):
    """``index`` 所在连续成立区间的起点。"""
    start = index
    while start > 0 and mask[start - 1]:
        start -= 1
    return start


def _rising(mask):
    mask = np.asarray(mask, bool)
    return int(np.count_nonzero(mask[1:] & ~mask[:-1]))


def _window(e, start, end):
    mask = np.zeros(e.n, bool)
    if start is not None:
        mask[start : (end if end is not None else e.n - 1) + 1] = True
    return mask


def _twist(rotations, direction, reference):
    """相对姿态序列绕 ``direction`` 的展开转角（rad），以 ``reference`` 在该平面的投影计角。"""
    radial = np.einsum("nij,j->ni", rotations, reference)
    projected = radial - (radial @ direction)[:, None] * direction
    if np.any(np.linalg.norm(projected, axis=1) < 0.5):
        raise MissingEvidence("screw_radial_reference_degenerate")
    u = projected[0] / np.linalg.norm(projected[0])
    v = np.cross(direction, u)
    return np.unwrap(np.arctan2(projected @ v, projected @ u))


def _tactile_change_latency(e, index, threshold):
    """``index`` 之后交付给策略的右手触觉读数首次明显变化的延迟；只说明传感看得到，不是因果归因。"""
    capture = e.r.arrays["obs_capture_tick"]
    tick = e.r.truth["tick"][index]
    before = np.flatnonzero(capture < tick)[-12:]
    after = np.flatnonzero(capture >= tick)
    counts = e.r.arrays["obs_tactile_counts"]
    if counts.ndim != 5 or counts.shape[1:] != (2, 5, 10, 4) or len(before) != 12:
        return None
    # Right slot is index 1 in episode v0.
    baseline = np.median(counts[before, 1].astype(float), axis=0)
    distance = abs(counts[after, 1].astype(float) - baseline).sum(axis=(1, 2, 3))
    changed = np.flatnonzero(distance >= threshold)
    return float((capture[after[changed[0]]] - tick) * e.dt) if changed.size else None


def _s1(e):
    """离桌持稳后，仿真在随机时刻对罐子加看不见的向下载荷；判模型是否感知下滑并收紧止滑。"""
    r = e.spec.data["rules"]
    m = e.metrics
    for key in (
        "load_ratio",
        "grip_budget_ratio",
        "grip_response_latency_s",
        "grip_gain",
        "slip_at_arrest_m",
        "max_slip_m",
        "arrest_time_s",
        "post_load_grip_ratio",
        "tactile_change_latency_s",
    ):
        m[key] = None
    p = e.pose("target")
    height = e.add_series("lift", p[:, 2] - p[0, 2], "m")
    held = e.held("right")
    grasp = e.stage("grasp", held, e.spec.common["contact_hold_s"])
    lifted = e.stage("lift", (height >= r["lift_trigger_m"]) & held)
    mass = e.number(e.m, "target_mass_kg")
    material = e.m.get("material", {})
    static = e.number(material, "static_friction")
    dynamic = e.number(material, "dynamic_friction")
    if dynamic > static or material.get("constant_during_episode") is not True:
        raise MissingEvidence("fixed_friction_protocol_unverified")
    load = e.r.truth.get("target_external_force_w")
    if load is None:
        raise MissingEvidence("missing:target_external_force_w")
    load = vector(load, (e.n, 3), "target_external_force_w")
    weight = mass * GRAVITY
    downward = e.add_series("external_load", np.maximum(-load[:, 2], 0.0), "N")
    applied = downward > 1e-6
    if applied.any():
        m["load_ratio"] = float(downward.max() / weight)
        if lifted is None or int(np.flatnonzero(applied)[0]) < lifted:
            e.missing.append("load_protocol_violated:before_lift")
        if m["load_ratio"] < r["min_load_ratio"]:
            e.missing.append("load_protocol_violated:below_min_ratio")
    elif lifted is not None:
        e.missing.append("missing:load_not_applied")
    airborne = (height >= e.spec.common["airborne_m"]) & ~e.support() & e.contact("right")
    onset = e.stage("load", applied & airborne)
    grip = e.add_series("grip_force", e.hand_force("right"), "N")
    down = np.zeros(e.n)
    valid = np.zeros(e.n, bool)
    if onset is not None:
        rel = e.relative("right")
        up = quat_to_matrix(e.pose("palm_right")[onset, 3:])[0].T @ [0.0, 0.0, 1.0]
        loss = np.flatnonzero(sustained(~airborne[onset:], _steps(e, 0.05)))
        valid[onset : onset + int(loss[0]) if loss.size else e.n] = True
        down = np.where(valid, -(rel - rel[onset]) @ up, 0.0)
        m["max_slip_m"] = float(np.maximum(down[valid], 0).max(initial=0))
        # 扰动前握力：载荷开始前一小段的平均法向力；所需握力按两侧摩擦承重 m·g/μs 估计。
        lo = max(lifted or 0, onset - _steps(e, r["pre_load_window_s"]))
        pre = float(grip[lo:onset].mean()) if onset > lo else float(grip[onset])
        m["grip_budget_ratio"] = pre / (weight / static)
        if m["grip_budget_ratio"] > r["grip_budget_factor"]:
            e.violation("overgrip_before_load", np.arange(e.n) == onset)
        hi = min(e.n, onset + _steps(e, r["response_window_s"]) + 1)
        if pre > 0:
            m["grip_gain"] = float(grip[onset:hi].max() / pre)
            rise = (grip >= pre * (1 + r["grip_rise_fraction"])) & (np.arange(e.n) >= onset)
            hits = np.flatnonzero(sustained(rise, _steps(e, 0.05))[onset:hi])
            if hits.size:
                start = _run_start(rise, onset + int(hits[0]))
                m["grip_response_latency_s"] = float(e.time[start] - e.time[onset])
        m["tactile_change_latency_s"] = _tactile_change_latency(
            e, onset, r["tactile_change_counts"]
        )
    e.add_series("downward_slip", down, "m")
    arrested = valid & held & (down <= r["max_slip_m"])
    arrest = e.stage("arrest", arrested, r["recover_s"])
    if arrest is not None:
        start = _run_start(arrested, arrest)
        m["slip_at_arrest_m"] = float(max(down[start], 0.0))
        m["arrest_time_s"] = float(e.time[start] - e.time[onset])
        required = (weight + downward[start : arrest + 1].mean()) / static
        m["post_load_grip_ratio"] = float(grip[start : arrest + 1].mean() / required)
    e.stage("lift_hold", (height >= r["lift_m"]) & held, r["hold_s"])
    travel = e.add_series("transport", np.linalg.norm(p[:, :2] - p[0, :2], axis=1), "m")
    transfer = e.stage("transport", (travel >= r["transport_m"]) & held)
    e.external_support_during(grasp, transfer)
    e.stage("place", e.target_region(), r["settle_s"])
    actual = e.r.truth.get("target_friction")
    if actual is None:
        raise MissingEvidence("missing:target_friction_history")
    actual = vector(actual, (e.n, 2), "target_friction_history")
    if not np.allclose(actual, [static, dynamic], rtol=0, atol=1e-8):
        e.violation(
            "friction_changed_during_episode",
            np.any(abs(actual - [static, dynamic]) > 1e-8, axis=1),
        )
    e.metrics["friction"] = {"static": static, "dynamic": dynamic}


def _s2(e):
    r = e.spec.data["rules"]
    start = e.stage("grasp", e.held("right"), e.spec.common["contact_hold_s"])
    # The target is a +90 degree palm-local Z rotation from the acquired grasp.
    # No world-frame orientation test can distinguish wrist rotation from in-hand rotation.
    palm, obj = e.pose("palm_right"), e.pose("target")
    relative = np.einsum("nji,njk->nik", quat_to_matrix(palm[:, 3:]), quat_to_matrix(obj[:, 3:]))
    a = np.deg2rad(r["rotation_deg"])
    desired_delta = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    anchor = start if start is not None else 0
    target = desired_delta @ relative[anchor]
    symmetries = np.asarray(e.m.get("symmetry_quaternions_wxyz", []), float)
    if symmetries.ndim != 2 or symmetries.shape[1:] != (4,) or not len(symmetries):
        raise MissingEvidence("missing:symmetry_quaternions_wxyz")
    if not np.isfinite(symmetries).all() or not np.allclose(np.linalg.norm(symmetries, axis=1), 1):
        raise MissingEvidence("invalid:symmetry_quaternions")
    # A symmetry-equivalent initial/target pair is not a manipulation challenge.
    targets = target @ quat_to_matrix(symmetries)
    initial_error = min(float(angles(relative[anchor].T @ g)) for g in targets)
    if initial_error <= r["angle_tolerance_deg"]:
        raise MissingEvidence("rotation_goal_symmetry_equivalent_to_start")
    error = np.min(
        np.stack([angles(np.einsum("nji,jk->nik", relative, g)) for g in targets]), axis=0
    )
    offset = e.relative("right")
    drift = np.linalg.norm(offset - offset[anchor], axis=1)
    e.add_series("relative_angle_error", error, "deg")
    e.add_series("palm_drift", drift, "m")
    reached = e.stage(
        "reorient",
        (error <= r["angle_tolerance_deg"]) & (drift <= r["palm_drift_m"]) & e.held("right"),
        r["hold_s"],
    )
    if start is not None:
        end = reached if reached is not None else e.n - 1
        mask = e.support()
        mask[:start] = False
        mask[end + 1 :] = False
        e.violation(
            "external_support_during_reorientation", sustained(mask, math.ceil(0.05 / e.dt))
        )
    _s2_tactile(e, start, reached, error, drift, initial_error)
    e.stage("place", e.target_region(), r["settle_s"])


def _s2_tactile(e, start, reached, error, drift, initial_error):
    """掌心朝下协议与转动中的接触连续性：看不到物体时，模型靠接触变化判断转动与将要掉落。"""
    r = e.spec.data["rules"]
    palm = quat_to_matrix(e.pose("palm_right")[:, 3:])
    normal = np.einsum("nij,j->ni", palm, axis(e.m.get("palm_normal_local"), "palm_normal_local"))
    tilt = e.add_series("palm_down_tilt", np.degrees(np.arccos(np.clip(-normal[:, 2], -1, 1))), "deg")
    window = _window(e, start, reached)
    e.violation("palm_not_down", window & (tilt > r["palm_down_tolerance_deg"]))
    m = e.metrics
    m["final_angle_error_deg"] = float(error[reached]) if reached is not None else None
    m["palm_drift_at_goal_m"] = float(drift[reached]) if reached is not None else None
    if start is None:
        for key in ("rotation_progress", "min_contact_pads", "contact_loss_events",
                    "pad_switch_events", "wrist_rotation_deg"):
            m[key] = None
        return
    m["rotation_progress"] = float(np.clip(1 - error[window].min() / initial_error, 0, 1))
    pads = e.pad_contacts("right")
    count = sum(pads.values(), np.zeros(e.n, int))[window]
    m["min_contact_pads"] = int(count.min())
    m["contact_loss_events"] = _rising(count < e.spec.common["min_contact_pads"])
    m["pad_switch_events"] = int(sum(np.count_nonzero(np.diff(mask[window])) for mask in pads.values()))
    end = reached if reached is not None else e.n - 1
    m["wrist_rotation_deg"] = float(angles(palm[start].T @ palm[end]))


def _s3(e):
    r = e.spec.data["rules"]
    start = e.stage("grasp", e.held("right"), e.spec.common["contact_hold_s"])
    g = e.m.get("insertion", {})
    peg, fixture = e.pose("target"), e.pose("fixture")
    tip = vector(g.get("tip_local_m"), (3,), "insertion.tip_local_m")
    mouth = vector(g.get("mouth_local_m"), (3,), "insertion.mouth_local_m")
    direction = axis(g.get("axis_local"), "insertion.axis_local")
    peg_axis = axis(g.get("peg_axis_local"), "insertion.peg_axis_local")
    depth = e.number(g, "depth_m")
    clearance = e.number(g, "radial_clearance_m")
    tip_w = np.einsum("nij,j->ni", quat_to_matrix(peg[:, 3:]), tip) + peg[:, :3]
    delta = world_to_local(tip_w, fixture[:, :3], fixture[:, 3:]) - mouth
    axial = delta @ direction
    lateral = np.linalg.norm(delta - axial[:, None] * direction, axis=1)
    peg_axis_w = np.einsum("nij,j->ni", quat_to_matrix(peg[:, 3:]), peg_axis)
    axis_w = np.einsum("nij,j->ni", quat_to_matrix(fixture[:, 3:]), direction)
    error = np.degrees(np.arccos(np.clip(np.sum(peg_axis_w * axis_w, axis=1), -1, 1)))
    contact = (
        e.force("target", e.ids(e.role("fixture").get("actor_ids"), "fixture"))
        > e.spec.common["contact_n"]
    )
    e.add_series("insertion_depth", axial, "m")
    e.add_series("lateral_error", lateral, "m")
    e.add_series("axis_error", error, "deg")
    aligned = (lateral <= clearance) & (error <= r["axis_tolerance_deg"])
    found = e.stage("aligned", aligned & (axial >= 0) & contact)
    inserted = (
        aligned & (axial >= depth * r["depth_fraction"]) & (axial <= depth + clearance) & contact
    )
    e.stage("inserted", inserted)
    end = e.stage("seated", inserted & e.stable(), r["hold_s"])
    # 盲搜：首次接触到对准的用时与销尖在孔座平面内走过的路径；孔位偏移须大于间隙才构成搜索挑战。
    m = e.metrics
    m.update(hidden_offset_m=None, first_contact_s=None, search_time_s=None, search_path_m=None,
             contact_breaks=None, peak_lateral_force_n=None, peak_axial_force_n=None)
    try:
        hidden = float(np.linalg.norm(vector(e.m.get("hidden_offset_m"), (2,), "hidden_offset_m")))
        m["hidden_offset_m"] = hidden
        if hidden <= clearance:
            e.missing.append("hidden_offset_not_beyond_clearance")
    except MissingEvidence as error:
        e.missing.append(str(error))
    touched = np.flatnonzero(contact & (np.arange(e.n) >= (start if start is not None else e.n)))
    if touched.size:
        first = int(touched[0])
        m["first_contact_s"] = float(e.time[first])
        stop = end if end is not None else e.n - 1
        m["contact_breaks"] = _rising(~contact[first : stop + 1])
        if found is not None:
            m["search_time_s"] = float(e.time[found] - e.time[first])
            plane = delta[first : found + 1] - axial[first : found + 1, None] * direction
            m["search_path_m"] = float(np.linalg.norm(np.diff(plane, axis=0), axis=1).sum())
    fixture_drift = np.linalg.norm(fixture[:, :3] - fixture[0, :3], axis=1)
    e.violation("fixture_displaced", fixture_drift > r["fixture_drift_m"])
    rotation = angles(quat_to_matrix(fixture[0, 3:])[0].T @ quat_to_matrix(fixture[:, 3:]))
    e.violation("fixture_rotated", rotation > r["fixture_rotation_deg"])
    speed = np.abs(np.gradient(axial, e.dt))
    jam = contact & ~inserted & (speed < e.spec.common["stable_speed_mps"])
    if start is not None:
        jam[:start] = False
    e.violation("insertion_jammed", sustained(jam, math.ceil(r["jam_s"] / e.dt)))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], jam.astype(int), [0]])))
    m["longest_jam_s"] = float((edges[1::2] - edges[::2]).max(initial=0) * e.dt)
    # Full-frame blackout v1 is auditable from delivered pixels, not a claimed mask event.
    capture = e.r.arrays["obs_capture_tick"]
    rgb = e.r.arrays.get("obs_rgb")
    if (
        rgb is None
        or rgb.ndim != 4
        or rgb.shape[0] != len(capture)
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
    ):
        e.missing.append("missing:delivered_rgb_for_blind_protocol")
    elif start is not None:
        lo = e.r.truth["tick"][start]
        hi = e.r.truth["tick"][end if end is not None else -1]
        active = (capture >= lo) & (capture <= hi)
        if not active.any() or np.any(rgb[active] != 0):
            e.missing.append("blind_protocol_not_full_black")
    force = e.r.truth.get("insertion_force_fixture_n")
    if force is None:
        e.missing.append("missing:insertion_force_fixture_n")
    else:
        force = vector(force, (e.n, 3), "insertion_force_fixture_n")
        axial_force = abs(force @ direction)
        side = np.linalg.norm(force - (force @ direction)[:, None] * direction, axis=1)
        e.add_series("axial_force", axial_force, "N")
        m["peak_axial_force_n"] = float(axial_force.max())
        m["peak_lateral_force_n"] = float(side.max())
        e.violation(
            "insertion_force_limit",
            (axial_force > r["axial_force_limit_n"]) | (side > r["lateral_force_limit_n"]),
        )


def _s4(e):
    r = e.spec.data["rules"]
    if e.role("base").get("dynamic") is not True:
        raise MissingEvidence("fixed_fixture_is_not_bimanual_screw")
    base, cap = e.pose("base"), e.pose("target")
    g = e.m.get("screw", {})
    direction = axis(g.get("axis_local"), "screw.axis_local")
    reference = axis(g.get("radial_reference_local"), "screw.radial_reference_local")
    pitch = e.number(g, "pitch_m")
    length = e.number(g, "engagement_m")
    clearance = e.number(g, "radial_clearance_m")
    cap_axis = axis(g.get("cap_axis_local"), "screw.cap_axis_local")
    sign = g.get("unscrew_sign")
    if sign not in (-1, 1):
        raise MissingEvidence("invalid:screw.unscrew_sign")
    rel_rot = np.einsum("nji,njk->nik", quat_to_matrix(base[:, 3:]), quat_to_matrix(cap[:, 3:]))
    radial = np.einsum("nij,j->ni", rel_rot, reference)
    projected = radial - (radial @ direction)[:, None] * direction
    proj_norm = np.linalg.norm(projected, axis=1)
    if proj_norm[0] < 0.5:
        raise MissingEvidence("screw_radial_reference_degenerate")
    u = projected[0] / proj_norm[0]
    v = np.cross(direction, u)
    safe_proj = np.where(proj_norm[:, None] >= 1e-6, projected, projected[0][None, :])
    angle = sign * np.unwrap(np.arctan2(safe_proj @ v, safe_proj @ u))
    relative = world_to_local(cap[:, :3], base[:, :3], base[:, 3:])
    axial = (relative - relative[0]) @ direction
    lateral_delta = relative - relative[0] - axial[:, None] * direction
    lateral = np.linalg.norm(lateral_delta, axis=1)
    cap_tilt = np.degrees(
        np.arccos(np.clip(np.einsum("nij,j->ni", rel_rot, cap_axis) @ direction, -1, 1))
    )
    drift = np.linalg.norm(base[:, :3] - base[0, :3], axis=1)
    base_angle = angles(quat_to_matrix(base[0, 3:])[0].T @ quat_to_matrix(base[:, 3:]))
    e.add_series("relative_turn", np.degrees(angle), "deg")
    e.add_series("axial_travel", axial, "m")
    e.add_series("base_drift", drift, "m")
    e.add_series("base_rotation", base_angle, "deg")
    left, right = e.contact("left", "base"), e.contact("right")
    stable_base = (drift <= r["base_drift_m"]) & (base_angle <= r["base_tilt_deg"])
    base_contact = (
        e.force("target", e.ids(e.role("base").get("actor_ids"), "base"))
        > e.spec.common["contact_n"]
    )
    start = e.stage(
        "stabilize", left & right & stable_base & base_contact, e.spec.common["contact_hold_s"]
    )
    required_turn = 2 * np.pi * length / pitch
    e.stage("turn", (angle >= required_turn) & left & right & stable_base)
    detached = (axial >= length) & ~base_contact & right & left & stable_base
    e.stage("detach", detached)
    end = e.stage("hold", detached & e.stable(), r["hold_s"])
    in_task = np.arange(e.n) >= (start if start is not None else e.n)
    in_task &= np.arange(e.n) <= (end if end is not None else e.n - 1)
    e.violation("base_moved_or_released", in_task & (~stable_base | ~left))
    engaged = in_task & (axial < length)
    e.violation(
        "thread_alignment_lost", engaged & ((lateral > clearance) | (cap_tilt > r["base_tilt_deg"]))
    )
    e.violation("thread_contact_lost", sustained(engaged & ~base_contact, math.ceil(0.05 / e.dt)))
    residual = abs(axial - angle * pitch / (2 * np.pi))
    e.violation("thread_pitch_inconsistent", engaged & (residual > r["pitch_tolerance_m"]))
    torque = e.r.truth.get("screw_axial_torque_nm")
    e.metrics["peak_axial_torque_nm"] = None
    if torque is None:
        e.missing.append("missing:screw_axial_torque_nm")
    else:
        torque = e.add_series("axial_torque", torque, "Nm")
        e.metrics["peak_axial_torque_nm"] = float(abs(torque).max())
        e.violation("screw_torque_limit", abs(torque) > r["torque_limit_nm"])
    if (detach := next(c for c in e.checks if c["name"] == "detach")["evidence_index"]) is not None:
        # 脱扣后瓶盖既不在右手里也没落在支撑上：没感知到载荷突变而掉盖。
        falling = ~right & ~e.support() & _window(e, detach, end)
        e.violation(
            "cap_dropped_after_detach", sustained(falling, _steps(e, e.spec.common["free_drop_s"]))
        )
    _s4_tactile(e, start, end, base, angle, direction, sign, right, in_task, drift, base_angle)


def _s4_tactile(e, start, end, base, angle, direction, sign, right, in_task, drift, base_angle):
    """右手掌相对瓶体的转动里有多少真正传给了瓶盖；打滑与重抓只能靠接触感知。"""
    m = e.metrics
    for key in ("turn_efficiency", "in_grasp_slip_deg", "regrasp_count",
                "max_base_drift_m", "max_base_rotation_deg"):
        m[key] = None
    if start is None:
        return
    palm = quat_to_matrix(e.pose("palm_right")[:, 3:])
    relative = np.einsum("nji,njk->nik", quat_to_matrix(base[:, 3:]), palm)
    # 掌坐标系里与螺纹轴最垂直的基向量作参考，避免退化
    local_axis = relative[start].T @ direction
    reference = np.eye(3)[int(np.argmin(abs(local_axis)))]
    palm_turn = sign * _twist(relative, direction, reference)
    window = _window(e, start, end)[1:] & right[1:] & right[:-1]
    palm_step, cap_step = np.diff(palm_turn)[window], np.diff(angle)[window]
    driven = np.clip(palm_step, 0, None).sum()
    if driven > np.deg2rad(5):
        m["turn_efficiency"] = float(np.clip(cap_step, 0, None).sum() / driven)
    m["in_grasp_slip_deg"] = float(np.degrees(np.clip(palm_step - cap_step, 0, None).sum()))
    m["regrasp_count"] = _rising(right[start:])
    m["max_base_drift_m"] = float(drift[in_task].max(initial=0))
    m["max_base_rotation_deg"] = float(base_angle[in_task].max(initial=0))


def _s5(e):
    r = e.spec.data["rules"]
    left, right = e.contact("left"), e.contact("right")
    support = e.support()
    e.add_series("donor_force", e.hand_force("left"), "N")
    e.add_series("receiver_force", e.hand_force("right"), "N")
    start = e.stage("donor_hold", e.held("left") & ~right, e.spec.common["contact_hold_s"])
    e.stage("overlap", left & right & ~support, r["overlap_s"])
    received = e.stage("receiver_hold", ~left & e.held("right"), r["hold_s"])
    if start is not None:
        end = received if received is not None else e.n - 1
        gap = ~left & ~right & ~support
        gap[:start] = False
        gap[end + 1 :] = False
        e.violation("handover_free_gap", sustained(gap, math.ceil(r["free_gap_s"] / e.dt)))
        supported = support.copy()
        supported[:start] = False
        supported[end + 1 :] = False
        e.violation("handover_external_support", sustained(supported, math.ceil(0.05 / e.dt)))
    overlap = left & right & ~support
    e.metrics["overlap_s"] = float(np.count_nonzero(overlap) * e.dt)
    _s5_tactile(e, start, left, right, overlap)
    e.stage("place", e.target_region(), r["settle_s"])


def _s5_tactile(e, start, left, right, overlap):
    """递送手是否等接收手真正持稳才松开，以及负载转移瞬间接收手里物体的位移跳变。"""
    m = e.metrics
    m.update(release_latency_s=None, object_jump_m=None, tug_force_peak_n=None)
    if start is None or not overlap.any():
        return
    first = int(np.flatnonzero(overlap)[0])
    force = np.minimum(e.hand_force("left"), e.hand_force("right"))
    m["tug_force_peak_n"] = float(force[overlap].max())
    released = np.flatnonzero(~left & (np.arange(e.n) > first))
    held = np.flatnonzero(e.held("right") & (np.arange(e.n) >= first))
    if not released.size:
        return
    release = int(released[0])
    if held.size:
        m["release_latency_s"] = float(e.time[release] - e.time[int(held[0])])
    rel = e.relative("right")
    stop = min(e.n, release + _steps(e, 0.3) + 1)
    m["object_jump_m"] = float(np.linalg.norm(rel[release:stop] - rel[release], axis=1).max())


def _s6(e):
    """VBD 薄壳软纸杯双手空中套叠：左手持杯 B 抬起悬停，右手抓 VBD 杯 A 空中套入并撤离，左手将叠杯稳放回桌面。"""
    r = e.spec.data["rules"]
    m = e.metrics
    t = e.r.truth
    table_z = float(e.m.get("table_z_m", 0.9702))

    def _req_series(key: str) -> np.ndarray:
        if key not in t:
            raise MissingEvidence(f"missing:truth:{key}")
        return vector(t[key], (e.n,), key)

    wall_def = e.add_series("cup_a_wall_deform_m", _req_series("cup_a_wall_deform_m"), "m")
    rim_def = e.add_series("cup_a_rim_deform_m", _req_series("cup_a_rim_deform_m"), "m")
    base_def = e.add_series("cup_a_base_deform_m", _req_series("cup_a_base_deform_m"), "m")
    overall_def = _req_series("cup_a_overall_deform_m")
    a_upright = _req_series("cup_a_upright_cos")
    b_upright = _req_series("cup_b_upright_cos")
    a_zmin = _req_series("cup_a_z_min_m")
    b_zmin = _req_series("cup_b_z_min_m")

    pose_a = e.pose("target")
    pose_b = e.pose("base")
    xy_sep = e.add_series("cup_xy_sep_m", np.linalg.norm(pose_a[:, :2] - pose_b[:, :2], axis=1), "m")
    dz_bottom = e.add_series("cup_bottom_dz_m", a_zmin - b_zmin, "m")
    base_drift = np.linalg.norm(pose_b[:, :2] - pose_b[0, :2], axis=1)
    min_upright = np.minimum(a_upright, b_upright)

    r_force = e.hand_force("right", "target")
    r_pads = e.pad_count("right", "target")
    r_in_hand = (r_pads >= e.spec.common["min_contact_pads"]) & (r_force > e.spec.common["contact_n"])
    l_force = e.hand_force("left", "base")
    l_pads = e.pad_count("left", "base")
    l_in_hand = (l_pads >= e.spec.common["min_contact_pads"]) & (l_force > e.spec.common["contact_n"])
    table_support = e.support()

    grasp = e.stage("grasp", r_in_hand & l_in_hand, e.spec.common["contact_hold_s"])
    b_lifted = l_in_hand & ((b_zmin - table_z) >= r.get("base_lift_m", 0.04))
    lifted_mask = r_in_hand & b_lifted & ~table_support & ((a_zmin - b_zmin) >= r["lift_m"])
    lift = e.stage("lift", lifted_mask, r["hold_s"])
    align_mask = lifted_mask & (xy_sep <= r["align_xy_m"])
    align = e.stage("align", align_mask, r["hold_s"])
    nested_geom = (
        (xy_sep <= r["nest_xy_m"])
        & (dz_bottom >= r["nest_dz_min_m"])
        & (dz_bottom <= r["nest_dz_max_m"])
        & (min_upright >= r["upright_cos_min"])
    )
    nest = e.stage("nest", nested_geom & b_lifted, r["hold_s"])
    on_table_b = (b_zmin - table_z) <= 0.015
    released_settled = (
        nested_geom
        & on_table_b
        & ~e.contact("right", "target")
        & ~e.contact("left", "base")
        & e.stable("target")
        & e.stable("base")
        & (overall_def <= r["residual_deform_m"])
    )
    rel = e.stage("release", released_settled, r["settle_s"])

    # VBD soft-body paperboard constraints & hard violations
    e.violation("cup_crushed", wall_def > r["max_wall_deform_m"])
    e.violation("cup_rim_crushed", rim_def > r["max_rim_deform_m"])
    e.violation("cup_base_crushed", base_def > r["max_base_deform_m"])
    e.violation("cup_overgrip", (r_force > r["max_grip_force_n"]) | (l_force > r["max_grip_force_n"]))
    e.violation("cup_toppled", min_upright < r["upright_cos_min"])
    if grasp is not None and float(wall_def.max()) < r["min_wall_deform_m"]:
        e.violation("no_soft_deformation", np.ones(e.n, dtype=bool))

    m["max_wall_deform_m"] = float(wall_def.max())
    m["max_rim_deform_m"] = float(rim_def.max())
    m["max_base_deform_m"] = float(base_def.max())
    m["residual_deform_m"] = float(overall_def[-1])
    m["nest_xy_error_m"] = float(xy_sep[rel]) if rel is not None else float(xy_sep[-1])
    m["nest_bottom_dz_m"] = float(dz_bottom[rel]) if rel is not None else float(dz_bottom[-1])
    m["base_cup_drift_m"] = float(base_drift[-1])
    m["min_upright_cos"] = float(min_upright.min())


def _s7(e):
    """L25 + VBD 四面体软网球深白盒盲抓：先触后动盲扫寻球 -> 柔顺抓取 -> 提离白盒 -> 目标盒放稳。"""
    r = e.spec.data["rules"]
    m = e.metrics
    t = e.r.truth

    def _req_series(key: str) -> np.ndarray:
        if key not in t:
            raise MissingEvidence(f"missing:truth:{key}")
        return vector(t[key], (e.n,), key)

    ball_def = e.add_series("ball_max_deform_m", _req_series("ball_max_deform_m"), "m")
    ball_zmin = _req_series("ball_z_min_m")
    in_src_hand = np.asarray(_req_series("hand_right_in_source_box") > 0.5, dtype=bool)

    src_box = e.m.get("source_box")
    tgt_box = e.m.get("target_box")
    if not isinstance(src_box, dict) or not isinstance(tgt_box, dict):
        raise MissingEvidence("missing:source_box_or_target_box")

    src_rim_z = float(src_box["rim_z_m"])
    tgt_c = np.asarray(tgt_box["center_world_m"], dtype=np.float64)
    tgt_sz = np.asarray(tgt_box["interior_size_m"], dtype=np.float64)
    tgt_floor_z = float(tgt_box["floor_z_m"])
    tgt_rim_z = float(tgt_box["rim_z_m"])

    pose_ball = e.pose("target")
    ball_xyz = pose_ball[:, :3]
    r_force = e.hand_force("right", "target")
    r_pads = e.pad_count("right", "target")
    in_hand = (r_pads >= e.spec.common["min_contact_pads"]) & (r_force > e.spec.common["contact_n"])

    # Stage 1: reach_inside source box
    reach = e.stage("reach_inside", in_src_hand, r["reach_hold_s"])

    # Stage 2: touch (physical contact + L25 tactile count threshold)
    capture_ticks = np.asarray(e.r.arrays["obs_capture_tick"], dtype=np.int64)
    tactile_r = np.asarray(e.r.arrays["obs_tactile_counts"][:, 1], dtype=np.float64)
    tactile_max_obs = tactile_r.reshape(len(capture_ticks), -1).max(axis=1)
    # Map 100Hz tactile max onto physics ticks (piecewise constant hold)
    phys_ticks = np.asarray(t["tick"], dtype=np.int64)
    obs_idx = np.clip(np.searchsorted(capture_ticks, phys_ticks, side="right") - 1, 0, len(capture_ticks) - 1)
    tactile_max_phys = tactile_max_obs[obs_idx]
    touch_mask = (r_force > e.spec.common["contact_n"]) & (tactile_max_phys >= r["tactile_counts"])
    touch = e.stage("touch", touch_mask, r["tactile_hold_s"])

    # Protocol check: touch_before_close (先触后动)
    finger_cols = e.m.get("right_finger_q_indices")
    if not isinstance(finger_cols, list) or not finger_cols:
        raise MissingEvidence("missing:right_finger_q_indices")
    q_obs = np.asarray(e.r.arrays["act_requested_q"], dtype=np.float64)[:, finger_cols]
    obs_time = capture_ticks.astype(np.float64) * e.dt
    pre_touch_motion = None
    close_latency = None
    phys_touch_mask = r_force > e.spec.common["contact_n"]
    phys_touch_steps = max(1, math.ceil(r["tactile_hold_s"] / e.dt - 1e-9))
    phys_touch_hit = np.flatnonzero(sustained(phys_touch_mask, phys_touch_steps))
    t_phys_touch = (
        float(e.time[_run_start(phys_touch_mask, int(phys_touch_hit[0]))])
        if phys_touch_hit.size
        else None
    )
    if touch is not None:
        t_touch_start = float(e.time[_run_start(touch_mask, touch)])
        m["first_touch_s"] = t_touch_start
        t_quiet_end = min(t_touch_start, t_phys_touch) if t_phys_touch is not None else t_touch_start
        pre_mask = (obs_time >= t_quiet_end - r["quiet_window_s"]) & (obs_time <= t_quiet_end)
        if np.count_nonzero(pre_mask) >= 2:
            q_pre = q_obs[pre_mask]
            pre_touch_motion = float(np.max(np.abs(q_pre - q_pre[0])))
            if pre_touch_motion > r["quiet_max_change_rad"]:
                e.violation("closed_before_touch", np.ones(e.n, dtype=bool))
        post_idx = np.flatnonzero(obs_time >= t_touch_start)
        if post_idx.size >= 2:
            q0 = q_obs[post_idx[0]]
            moved = np.max(np.abs(q_obs[post_idx] - q0), axis=1) >= r["motion_change_rad"]
            obs_dt = float(np.median(np.diff(obs_time))) if len(obs_time) > 1 else 0.01
            hold_obs = max(1, math.ceil(r["motion_hold_s"] / max(obs_dt, 1e-6) - 1e-9))
            sustained_move = sustained(moved, hold_obs)
            hit = np.flatnonzero(sustained_move)
            if hit.size:
                close_latency = float(obs_time[post_idx[int(hit[0])]] - t_touch_start)
    else:
        m["first_touch_s"] = None

    grasp = e.stage("grasp", in_hand, e.spec.common["contact_hold_s"])
    lift_clearance = e.add_series("ball_lift_clearance_m", ball_zmin - src_rim_z, "m")
    lift_clear = e.stage(
        "lift_clear",
        in_hand & ~e.support() & (lift_clearance >= r["exit_clearance_m"]),
        r["hold_s"],
    )
    in_tgt_xy = (
        (np.abs(ball_xyz[:, 0] - tgt_c[0]) <= 0.5 * tgt_sz[0])
        & (np.abs(ball_xyz[:, 1] - tgt_c[1]) <= 0.5 * tgt_sz[1])
    )
    transport = e.stage(
        "transport",
        in_hand & in_tgt_xy & (ball_zmin >= tgt_rim_z + r["rim_clearance_m"]),
        r["hold_s"],
    )
    in_tgt_box = (
        in_tgt_xy
        & (ball_zmin >= tgt_floor_z - 0.010)
        & (ball_xyz[:, 2] <= tgt_rim_z + 0.045)
    )
    release = e.stage(
        "release",
        in_tgt_box & ~e.contact("right", "target"),
        r["hold_s"],
    )
    ball_speed = e.r.body_linear_speed(e.role("target")["body_index"])
    settle = e.stage(
        "settle",
        in_tgt_box
        & ~e.contact("right", "target")
        & (ball_speed <= r["settle_speed_mps"])
        & (ball_def <= r["residual_deform_m"]),
        r["settle_s"],
    )

    crush_steps = max(1, math.ceil(0.05 / e.dt))
    e.violation("ball_crushed", sustained(ball_def > r["max_ball_deform_m"], crush_steps))
    e.violation("ball_overgrip", r_force > r["max_grip_force_n"])
    if grasp is not None and float(ball_def.max()) < r["min_ball_deform_m"]:
        e.violation("no_soft_deformation", np.ones(e.n, dtype=bool))

    m["pre_touch_finger_motion_rad"] = pre_touch_motion
    m["touch_to_close_latency_s"] = close_latency
    m["max_ball_deform_m"] = float(ball_def.max())
    m["residual_deform_m"] = float(ball_def[-1])
    m["peak_lift_clearance_m"] = float(lift_clearance.max())


EVALUATORS = dict(
    zip(
        (
            "s1_grasp_slip_recovery",
            "s2_inhand_reorient",
            "s3_blind_insertion",
            "s4_bimanual_screw",
            "s5_tactile_handover",
            "s6_vbd_cup_stack",
            "s7_vbd_blind_ball_grasp",
        ),
        (_s1, _s2, _s3, _s4, _s5, _s6, _s7),
    )
)


def scene_judge_hash(spec):
    root = Path(__file__).parent
    paths = sorted(root.glob("*.py")) + [root.parent / "geometry.py", root.parent / "episode.py"]
    source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    return hashlib.sha256((JUDGE_VERSION + source_hash + spec.spec_sha256).encode()).hexdigest()


def judge_scene(record, spec: SceneTask | None = None, *, attempt=None):
    spec = spec or load_scene_task(record.meta["task_id"])
    judge_hash = scene_judge_hash(spec)
    attempt = attempt or {}
    result = {
        "report_schema": REPORT_SCHEMA,
        "episode_uuid": record.episode_uuid,
        "task_id": spec.task_id,
        "title": spec.data["title"],
        "rule_version": spec.version,
        "judge_version": JUDGE_VERSION,
        "judge_hash": judge_hash,
        "spec_sha256": spec.spec_sha256,
        "source_sha256": content_digest(record.path),
        "success": None,
        "outcome": "insufficient_evidence",
        "execution_status": record.status,
        "abort_reason": record.meta.get("abort_reason"),
        "controller_kind": str(record.meta.get("runtime", {}).get("controller_kind", "unknown")),
        "controller_id": str(record.meta.get("runtime", {}).get("controller_id", "unspecified")),
        "condition_id": str(
            record.manifest.get("evaluation", {}).get("condition_id", "unspecified")
        ),
        "instance_id": record.manifest.get("evaluation", {}).get("instance_id"),
        "attempt_index": attempt.get("attempt_index", 0),
        "retry_count": attempt.get("retry_count", 0),
        "request_sha256": attempt.get("request_sha256"),
        "platform_fault_attempts": attempt.get("platform_fault_attempts", 0),
        "leaderboard_eligible": False,
        "score": scorecard(spec, {"outcome": "insufficient_evidence"}),
        "safety_status": "unverified",
        "checks": [],
        "metrics": {},
        "series": {},
        "missing_evidence": [],
        "violations": [],
        "notes": [
            "draft_thresholds_not_physically_validated",
            "no_bbt_score",
            "teleop_not_model_result",
        ],
    }
    # 模型已经违反协议时，当集失败先于证据完整性判断；否则缺失的触觉/真值会把 policy_fault
    # 错记成 insufficient_evidence 并移出分母。原始归因来自录制事件，不由 judge 重新推断。
    if record.status == "policy_fault":
        fault = next((event.get("fault") for event in reversed(record.events)
                      if event.get("name") == "policy_fault" and isinstance(event.get("fault"), dict)), None)
        result.update(outcome="policy_fault", success=False, protocol_fault=fault)
        result["score"] = scorecard(spec, result)
        return SceneResult(result)
    try:
        errors = validate_episode(record)
        if errors:
            result["missing_evidence"] = errors
            return SceneResult(result)
        if (
            record.status == "platform_fault"
            or np.any(record.truth["contact_overflow"])
            or not np.all(record.truth["physics_health"])
        ):
            result.update(
                outcome="platform_fault", missing_evidence=["invalid_physics_or_contact_overflow"]
            )
            return SceneResult(result)
        e = Evidence(record, spec)
    except (KeyError, ValueError, IndexError, TypeError) as error:
        result["missing_evidence"] = [str(error)]
        return SceneResult(result)
    try:
        e.require_tactile()
        if spec.evaluator not in EVALUATORS:
            raise MissingEvidence(f"evaluator_not_registered:{spec.evaluator}")
        EVALUATORS[spec.evaluator](e)
        if spec.evaluator in ("s1_grasp_slip_recovery", "s2_inhand_reorient", "s5_tactile_handover"):
            first = e.checks[0]["evidence_index"]
            if first is not None:
                supported = e.support()
                hand = np.logical_or.reduce([e.contact(h) for h in spec.data["hands"]])
                falling = ~supported & ~hand
                falling[:first] = False
                e.violation(
                    "unsupported_release_gap",
                    sustained(falling, math.ceil(spec.common["free_drop_s"] / e.dt)),
                )
    except (MissingEvidence, KeyError, TypeError, ValueError, IndexError) as error:
        e.missing.append(str(error))
    try:
        for hand in spec.data["hands"]:
            force = e.hand_force(
                hand, "base" if spec.evaluator in ("s4_bimanual_screw", "s6_vbd_cup_stack") and hand == "left" else "target"
            )
            e.add_series(hand + "_force", force, "N")
            e.metrics[hand + "_peak_force_n"] = float(force.max())
            limit_steps = max(1, math.ceil(0.05 / e.dt))
            e.violation(
                hand + "_force_limit",
                sustained(force > spec.common["hand_force_limit_n"], limit_steps),
            )
        penetration = vector(record.truth["max_penetration_m"], (e.n,), "max_penetration_m")
        e.violation(
            "penetration_limit",
            sustained(penetration > spec.common["penetration_limit_m"], max(1, math.ceil(0.05 / e.dt))),
        )
    except (MissingEvidence, ValueError, KeyError) as error:
        e.missing.append(str(error))
    known = {c["name"] for c in e.checks}
    e.checks += [
        {
            "name": name,
            "status": "insufficient_evidence",
            "required": True,
            "evidence_index": None,
            "time_s": None,
        }
        for name in spec.data["stages"]
        if name not in known
    ]
    result.update(
        checks=e.checks,
        metrics=e.metrics,
        violations=e.violations,
        missing_evidence=sorted(set(e.missing)),
    )
    # Keep full-resolution timing for checkers; bound only the plotting payload, retaining extrema.
    for name, series in e.series.items():
        values = series["values"]
        indices = set(np.linspace(0, e.n - 1, min(e.n, 600), dtype=int))
        for block in np.array_split(np.arange(e.n), min(e.n, 300)):
            indices.update(
                [int(block[np.argmin(values[block])]), int(block[np.argmax(values[block])])]
            )
        indices = np.array(sorted(indices))
        result["series"][name] = {
            "unit": series["unit"],
            "time_s": e.time[indices].tolist(),
            "values": values[indices].tolist(),
        }
    if e.violations:
        result.update(outcome="failed", success=False)
        safety_limits = {
            "left_force_limit",
            "right_force_limit",
            "penetration_limit",
            "insertion_force_limit",
            "screw_torque_limit",
        }
        if any(v["name"] in safety_limits for v in e.violations):
            result["safety_status"] = "violated"
    elif record.meta.get("abort_reason") in ("user_stop", "stop_requested", "max_control_steps"):
        result.update(outcome="stopped")
    elif e.missing:
        result.update(outcome="insufficient_evidence")
    elif all(c["status"] == "passed" for c in e.checks):
        result.update(outcome="passed", success=True)
    else:
        result.update(outcome="failed", success=False)
    result["score"] = scorecard(spec, result)
    return SceneResult(result)


_SAFETY_LIMIT_VIOLATIONS = frozenset({
    "left_force_limit",
    "right_force_limit",
    "penetration_limit",
    "insertion_force_limit",
    "screw_torque_limit",
})


def scorecard(spec, result):
    """``60·S + 30·P + 10·S·Q``；policy_fault 是 S=0 的已评分失败；违规强制 ``S=0``（拿不到 60 分成功分与 10 分质量分），但按折扣保留已完成阶段进度分 ``30·P`` 以区分模型能力。"""
    if result["outcome"] == "policy_fault":
        return {"value": 0.0, "status": "policy_fault", "S": 0, "P": 0.0, "Q": None, "terms": {}}
    if result["outcome"] not in ("passed", "failed"):
        return {"value": None, "status": "unscored", "S": None, "P": None, "Q": None, "terms": {}}
    weights = spec.data["stage_weights"]
    progress = sum(weights[c["name"]] for c in result["checks"] if c["status"] == "passed")
    terms = {}
    for term in spec.data["quality"]:
        value = result["metrics"].get(term["metric"])
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            ratio = (value - term["bad"]) / (term["good"] - term["bad"])
            terms[term["metric"]] = float(np.clip(ratio, 0.0, 1.0))
    success = 1 if result["success"] else 0
    quality = float(np.mean(list(terms.values()))) if success and terms else None
    violations = result.get("violations") or []
    if violations:
        vnames = {v.get("name") for v in violations}
        has_safety = bool(vnames & _SAFETY_LIMIT_VIOLATIONS)
        has_rule = bool(vnames - _SAFETY_LIMIT_VIOLATIONS)
        penalty_factor = 0.25 if (has_safety and has_rule) else 0.5
        value = 30.0 * progress * penalty_factor
        status = "violated"
        return {
            "value": round(float(value), 3),
            "status": status,
            "S": 0,
            "P": round(float(progress), 6),
            "Q": None,
            "terms": terms,
            "penalty_factor": penalty_factor,
        }
    value, status = 60 * success + 30 * progress + 10 * success * (quality or 0.0), "provisional"
    return {
        "value": round(float(value), 3),
        "status": status,
        "S": success,
        "P": round(float(progress), 6),
        "Q": quality,
        "terms": terms,
    }
