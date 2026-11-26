"""指标目录（交付计划 §6）。

每条指标都带 ``unit / source / window / support_n / missing_reason / rule_version``。
空窗口返回 ``null`` 并给出原因，**不把"没接触过"当成"接触得很好"**——一个从未触球的
策略在力柔和度上不能拿满分。

``source`` 标明 ``truth``（裁判私有真值）、``obs``（交付策略的观测）、
``act``（执行请求/接受目标）或明确的混合来源。混合行为诊断只作说明，不当因果证据。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import geometry as geo
from .checkers import (
    AttemptOutcome,
    JudgeContext,
    first_impact_impulse,
    hand_motion_after,
    touch_before_close,
)
from .scoring import ProgressBreakdown


def _metric(
    value: Any,
    *,
    unit: str,
    source: str,
    window: str,
    support_n: int,
    rule_version: str,
    missing_reason: str = "",
) -> dict[str, Any]:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        value = None
        missing_reason = missing_reason or "no_support"
    return {
        "value": value,
        "unit": unit,
        "source": source,
        "window": window,
        "support_n": int(support_n),
        "missing_reason": missing_reason,
        "rule_version": rule_version,
    }


def _path_length(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, dtype=bool), False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _duration(mask: np.ndarray, dt: float) -> float:
    return sum(max(0, end - start - 1) for start, end in _runs(mask)) * dt


def _completion_time(context: JudgeContext, outcome: AttemptOutcome) -> float | None:
    """Earliest verification point in the delivery that remains valid at the end."""
    stable = np.ones(context.n_steps, dtype=bool)
    residual = context.spec.rules.number("checkers.release_in.residual_force_n")
    last_commit = 0
    delivered = {a.object_uid for a in outcome.attempts if a.committed}
    if len(delivered) < context.spec.task.required_objects:
        return None
    for uid in delivered:
        commit = min(a.commit_index for a in outcome.per_object[uid] if a.committed)
        series = context.objects[uid]
        stable &= (
            series.inside_target
            & (series.robot_force_total < residual)
            & (series.speed <= context.spec.rules.number("checkers.settled_in.max_speed_mps"))
            & (
                series.angular_speed
                <= context.spec.rules.number("checkers.settled_in.max_angular_speed_radps")
            )
        )
        last_commit = max(last_commit, commit)
    intervals = _runs(stable)
    if not intervals or intervals[-1][1] != context.n_steps:
        return None
    start = intervals[-1][0]
    verification_steps = context.spec.steps(
        context.spec.rules.number("checkers.all_done.retreat_hold_s")
    )
    end = max(last_commit, start + verification_steps)
    if end >= context.n_steps:
        return None
    applied = context.record.arrays["act_applied_tick"]
    if not np.any((applied >= end - verification_steps) & (applied <= end)):
        return None
    return end * context.dt


def compute_metrics(
    context: JudgeContext,
    outcome: AttemptOutcome,
    progress: ProgressBreakdown,
    *,
    success: bool,
) -> dict[str, Any]:
    """一集的全部指标。judge 把它原样写进 report。"""

    spec = context.spec
    version = spec.rules.version
    record = context.record
    out: dict[str, Any] = {}

    def add(name: str, value: Any, **kwargs: Any) -> None:
        out[name] = _metric(value, rule_version=version, **kwargs)

    # ---- 结果 ---------------------------------------------------------
    add(
        "episode_duration_s",
        record.duration_s,
        unit="s",
        source="truth",
        window="episode",
        support_n=context.n_steps,
    )
    completion_time = _completion_time(context, outcome) if success else None
    add(
        "time_to_complete_s",
        completion_time,
        unit="s",
        source="truth",
        window="terminal_retained_delivery_verification",
        support_n=1 if completion_time is not None else 0,
        missing_reason=""
        if completion_time is not None
        else ("completion_window_evidence_missing" if success else "not_successful"),
    )

    # ---- 搜索 ---------------------------------------------------------
    out.update(_search_metrics(context, outcome, version))

    # ---- 接触与力 ------------------------------------------------------
    out.update(_force_metrics(context, outcome, version))

    # ---- 安全 ---------------------------------------------------------
    out.update(_safety_metrics(context, version))

    # ---- 效率 ---------------------------------------------------------
    out.update(_efficiency_metrics(context, version))

    # ---- 触觉行为诊断 ---------------------------------------------------
    out.update(_tactile_behaviour_metrics(context, outcome, version))

    # ---- 传感器健康 -----------------------------------------------------
    out.update(_sensor_health_metrics(context, version))

    out.update(_manipulation_metrics(context, outcome, version))

    # ---- attempt 统计 ---------------------------------------------------
    slips = sum(1 for a in outcome.attempts if a.invalid_reason == "slip")
    add(
        "slip_count",
        slips,
        unit="count",
        source="truth",
        window="episode",
        support_n=len(outcome.attempts),
    )
    regrasp = sum(max(0, len(attempts) - 1) for attempts in outcome.per_object.values())
    add(
        "regrasp_count",
        regrasp,
        unit="count",
        source="truth",
        window="episode",
        support_n=len(outcome.attempts),
    )
    add(
        "attempt_count",
        len(outcome.attempts),
        unit="count",
        source="truth",
        window="episode",
        support_n=len(outcome.attempts),
    )
    add(
        "chain_length",
        _chain_length(outcome, context),
        unit="count",
        source="truth",
        window="episode",
        support_n=len(outcome.attempts),
    )
    add(
        "retained_progress",
        progress.progress,
        unit="fraction",
        source="truth",
        window="episode",
        support_n=spec.task.required_objects,
    )
    return out


def _chain_length(outcome: AttemptOutcome, context: JudgeContext) -> int:
    """完整走完全部里程碑的球数。失败分布图用它看"最远到达"。"""

    return sum(1 for a in outcome.attempts if a.committed)


def _search_metrics(context: JudgeContext, outcome: AttemptOutcome, version: str) -> dict[str, Any]:
    dt = context.dt
    out: dict[str, Any] = {}

    first_touch = None
    first_lift = None
    for attempt in outcome.attempts:
        index = attempt.milestones.get("touch")
        if index is not None and (first_touch is None or index < first_touch):
            first_touch = index
        index = attempt.milestones.get("lift_clear")
        if index is not None and (first_lift is None or index < first_lift):
            first_lift = index

    out["time_to_first_contact_s"] = _metric(
        None if first_touch is None else first_touch * dt,
        unit="s",
        source="truth",
        window="reset_to_first_touch",
        support_n=0 if first_touch is None else 1,
        rule_version=version,
        missing_reason="" if first_touch is not None else "right_censored_no_contact",
    )
    lifted_attempt = min(
        (a for a in outcome.attempts if "lift_clear" in a.milestones),
        key=lambda a: a.milestones["lift_clear"],
        default=None,
    )
    out["contact_to_lift_s"] = _metric(
        None
        if lifted_attempt is None
        else (lifted_attempt.milestones["lift_clear"] - lifted_attempt.milestones["touch"]) * dt,
        unit="s",
        source="truth",
        window="touch_to_lift_clear",
        support_n=0 if lifted_attempt is None else 1,
        rule_version=version,
        missing_reason="" if lifted_attempt is not None else "no_lift",
    )

    # 搜索路径按掌心与各指腹分别算；不用"到已知目标的直线距离"伪装成最优路径。
    record = context.record
    for hand in context.spec.task.allowed_hands:
        palm_entry = record.manifest.get("palms", {}).get(hand)
        if palm_entry is None:
            out[f"search_path_palm_{hand}_m"] = _metric(
                None,
                unit="m",
                source="truth",
                window="reset_to_first_touch",
                support_n=0,
                rule_version=version,
                missing_reason="palm_body_not_recorded",
            )
            continue
        palm = record.body_position(int(palm_entry["body_index"]))
        end = first_touch if first_touch is not None else context.n_steps - 1
        out[f"search_path_palm_{hand}_m"] = _metric(
            _path_length(palm[: end + 1]),
            unit="m",
            source="truth",
            window="reset_to_first_touch",
            support_n=end + 1,
            rule_version=version,
        )
    return out


def _force_metrics(context: JudgeContext, outcome: AttemptOutcome, version: str) -> dict[str, Any]:
    spec = context.spec
    out: dict[str, Any] = {}
    budget = spec.task.force_budget_n

    forces: list[np.ndarray] = []
    drifts: list[float] = []
    release_heights: list[float] = []
    release_speeds: list[float] = []
    impacts: list[float] = []
    release_steps = spec.steps(spec.rules.number("checkers.release_in.hold_s"))

    for object_uid, series in context.objects.items():
        held = np.logical_or.reduce(list(series.held.values()))
        if held.any():
            forces.append(series.robot_force_total[held])
        for hand, hand_held in series.held.items():
            if not hand_held.any():
                continue
            offsets = geo.palm_frame_offset(context.record, spec, object_uid, hand)
            for start, end in _runs(hand_held):
                drifts.append(
                    float(np.linalg.norm(offsets[start:end] - offsets[start], axis=1).max())
                )
    for attempt in outcome.attempts:
        series = context.objects[attempt.object_uid]
        index = attempt.milestones.get("release_in")
        if index is not None:
            start = max(0, index - release_steps)
            release_heights.append(float(series.height_above_floor_target[start]))
            release_speeds.append(float(series.speed[start]))
            impulse = first_impact_impulse(context, attempt)
            if impulse is not None:
                impacts.append(impulse)

    combined = np.concatenate(forces) if forces else np.zeros(0)
    support = int(combined.size)
    for name, value in (
        ("grasp_force_mean_n", float(combined.mean()) if support else None),
        ("grasp_force_p95_n", float(np.percentile(combined, 95)) if support else None),
        ("grasp_force_peak_n", float(combined.max()) if support else None),
    ):
        out[name] = _metric(
            value,
            unit="N",
            source="truth",
            window="held",
            support_n=support,
            rule_version=version,
            missing_reason="" if support else "never_held",
        )

    if budget is not None and support:
        exposure = float(np.maximum(combined - budget, 0.0).sum() * context.dt)
        duration = float((combined > budget).sum() * context.dt)
    else:
        exposure = duration = None
    out["overforce_exposure_ns"] = _metric(
        exposure,
        unit="N*s",
        source="truth",
        window="held",
        support_n=support,
        rule_version=version,
        missing_reason="" if budget is not None else "task_has_no_force_budget",
    )
    out["overforce_duration_s"] = _metric(
        duration,
        unit="s",
        source="truth",
        window="held",
        support_n=support,
        rule_version=version,
        missing_reason="" if budget is not None else "task_has_no_force_budget",
    )

    out["palm_frame_drift_max_m"] = _metric(
        max(drifts) if drifts else None,
        unit="m",
        source="truth",
        window="contiguous_held_intervals",
        support_n=len(drifts),
        rule_version=version,
        missing_reason="" if drifts else "never_held",
    )
    out["release_height_m"] = _metric(
        float(np.mean(release_heights)) if release_heights else None,
        unit="m",
        source="truth",
        window="release_start",
        support_n=len(release_heights),
        rule_version=version,
        missing_reason="" if release_heights else "never_released",
    )
    out["release_speed_mps"] = _metric(
        float(np.mean(release_speeds)) if release_speeds else None,
        unit="m/s",
        source="truth",
        window="release_start",
        support_n=len(release_speeds),
        rule_version=version,
        missing_reason="" if release_speeds else "never_released",
    )
    out["first_impact_impulse_ns"] = _metric(
        float(np.mean(impacts)) if impacts else None,
        unit="N*s",
        source="truth",
        window="first_impact_event",
        support_n=len(impacts),
        rule_version=version,
        missing_reason="" if impacts else "no_impact_event",
    )

    # 壁接触暴露：指腹碰盒壁是允许的，但要报出来。
    record = context.record
    pads = tuple(record.actor_ids_by_pad().values())
    walls = tuple(context.source_box.actor_ids) + tuple(context.target_box.actor_ids)
    if pads and walls:
        impulse = record.contacts.impulse_by_step(pads, walls)
        value = float(impulse.sum())
        n_support = int((impulse > 0).sum())
    else:
        value, n_support = None, 0
    out["wall_contact_impulse_ns"] = _metric(
        value,
        unit="N*s",
        source="truth",
        window="episode",
        support_n=n_support,
        rule_version=version,
        missing_reason="" if pads and walls else "no_wall_actors",
    )
    return out


def _safety_metrics(context: JudgeContext, version: str) -> dict[str, Any]:
    record = context.record
    contacts = record.contacts
    out: dict[str, Any] = {}

    separation = contacts.separation_m
    depth = np.maximum(0.0, -separation) if separation.size else np.zeros(0)
    penetration_verified = record.meta.get("runtime", {}).get("penetration_verified", True)
    out["max_penetration_m"] = _metric(
        (float(depth.max()) if depth.size else 0.0) if penetration_verified else None,
        unit="m",
        source="truth",
        window="episode",
        support_n=int(depth.size),
        rule_version=version,
        missing_reason="" if penetration_verified else "penetration_not_verified",
    )
    out["contact_point_count"] = _metric(
        int(contacts.n_points),
        unit="count",
        source="truth",
        window="episode",
        support_n=context.n_steps,
        rule_version=version,
    )
    out["contact_overflow_steps"] = _metric(
        int(record.truth["contact_overflow"].sum()),
        unit="count",
        source="truth",
        window="episode",
        support_n=context.n_steps,
        rule_version=version,
    )

    arrays = record.arrays
    clipping = arrays.get("act_clipping_flags")
    if clipping is not None and clipping.size:
        rate = float(np.mean(clipping.astype(bool)))
        support = int(clipping.shape[0])
    else:
        rate, support = None, 0
    out["action_clipping_rate"] = _metric(
        rate,
        unit="fraction",
        source="act",
        window="episode",
        support_n=support,
        rule_version=version,
        missing_reason="" if support else "clipping_flags_not_recorded",
    )

    requested = arrays["act_requested_q"]
    accepted = arrays["act_accepted_q"]
    if requested.size:
        residual = float(np.abs(requested - accepted).max())
        support = int(requested.shape[0])
    else:
        residual, support = None, 0
    out["action_request_accept_gap_rad"] = _metric(
        residual,
        unit="rad",
        source="act",
        window="episode",
        support_n=support,
        rule_version=version,
        missing_reason="" if support else "no_actions",
    )
    return out


def _efficiency_metrics(context: JudgeContext, version: str) -> dict[str, Any]:
    arrays = context.record.arrays
    out: dict[str, Any] = {}

    q = arrays["obs_q_rad"].astype(np.float64)
    capture = arrays["obs_capture_tick"].astype(np.int64)
    intervals = np.diff(capture)
    regular = bool(intervals.size and np.all(intervals > 0) and np.all(intervals == intervals[0]))
    if q.shape[0] >= 4 and capture.size == q.shape[0] and regular:
        period = float(intervals[0]) * context.dt
        # jerk 用三阶差分，30 Hz 口径、无滤波：滤波会把控制抖动抹掉，那正是要看的东西。
        jerk = np.diff(q, n=3, axis=0) / (period**3)
        jerk_rms = float(np.sqrt(np.mean(jerk**2)))
        support = int(q.shape[0])
    else:
        jerk_rms = None
        support = int(q.shape[0])
    joint_path = float(np.abs(np.diff(q, axis=0)).sum()) if q.shape[0] >= 2 else None

    out["joint_jerk_rms_rad_s3"] = _metric(
        jerk_rms,
        unit="rad/s^3",
        source="obs",
        window="episode",
        support_n=support,
        rule_version=version,
        missing_reason=""
        if jerk_rms is not None
        else (
            "irregular_observation_intervals"
            if q.shape[0] >= 4 and not regular
            else "insufficient_samples"
        ),
    )
    out["joint_path_length_rad"] = _metric(
        joint_path,
        unit="rad",
        source="obs",
        window="episode",
        support_n=support,
        rule_version=version,
        missing_reason="" if joint_path is not None else "insufficient_samples",
    )

    request = arrays.get("act_request_wall_time_s")
    response = arrays.get("act_response_wall_time_s")
    if request is not None and response is not None and request.size == response.size:
        valid = (
            np.isfinite(request)
            & np.isfinite(response)
            & (request >= 0)
            & (response >= request)
            & (response > 0)
        )
        latency = float(np.mean(response[valid] - request[valid])) if valid.any() else None
        support = int(valid.sum())
    else:
        latency, support = None, 0
    out["policy_wall_latency_s"] = _metric(
        latency,
        unit="s",
        source="act",
        window="episode",
        support_n=support,
        rule_version=version,
        missing_reason="" if support else "wall_time_not_recorded",
    )
    return out


def _manipulation_metrics(
    context: JudgeContext, outcome: AttemptOutcome, version: str
) -> dict[str, Any]:
    """Stage-conditioned diagnostics; these do not introduce new success gates."""
    out = {}
    record, rules, dt = context.record, context.spec.rules, context.dt
    selected = [context.objects[uid] for uid in context.required_uids]

    def add(name, value, unit, window, support, missing="", source="truth"):
        out[name] = _metric(
            value,
            unit=unit,
            source=source,
            window=window,
            support_n=support,
            rule_version=version,
            missing_reason=missing,
        )

    holds, clear_holds, pads, touch_masks = [], [], [], []
    first_holds, lift_heights, clearances, speeds, target_errors, margins = [], [], [], [], [], []
    active_pad_samples = []
    for series in selected:
        held = np.logical_or.reduce(list(series.held.values()))
        pad_counts = np.sum(
            np.stack([state for hand in series.pad_states.values() for state in hand.values()]),
            axis=0,
        )
        touched = pad_counts > 0
        airborne = (
            held
            & (series.support_force < rules.number("checkers.lift_clear.support_force_n"))
            & (series.height_above_exit >= rules.number("checkers.lift_clear.exit_clearance_m"))
        )
        holds.append(held)
        clear_holds.append(airborne)
        pads.append(pad_counts)
        touch_masks.append(touched)
        if held.any():
            first_holds.append(int(np.flatnonzero(held)[0]) * dt)
        if touched.any():
            active_pad_samples.extend(pad_counts[touched].tolist())
        lift_heights.append(float(np.max(series.world_z - series.world_z[0])))
        clearances.append(float(series.height_above_exit.max()))
        box, local, radius = context.target_box, series.local_target, series.radius_m
        xy_center = [(box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2]
        target_errors.append(float(np.linalg.norm(local[-1, :2] - xy_center)))
        margins.append(
            float(
                min(
                    local[-1, 0] - box.xmin,
                    box.xmax - local[-1, 0],
                    local[-1, 1] - box.ymin,
                    box.ymax - local[-1, 1],
                )
                - radius
            )
        )
        speeds.append(float(series.speed[-1]))

    add(
        "time_to_stable_grasp_s",
        min(first_holds) if first_holds else None,
        "s",
        "first_held",
        len(first_holds),
        "" if first_holds else "never_held",
    )
    add(
        "max_object_lift_m",
        max(lift_heights) if lift_heights else None,
        "m",
        "episode",
        context.n_steps * len(selected),
    )
    add(
        "max_exit_clearance_m",
        max(clearances) if clearances else None,
        "m",
        "episode",
        context.n_steps * len(selected),
    )
    add(
        "contact_pad_count_mean",
        float(np.mean(active_pad_samples)) if active_pad_samples else None,
        "count",
        "active_pad_contact",
        len(active_pad_samples),
        "" if active_pad_samples else "no_contact",
    )
    add(
        "contact_pad_count_peak",
        max(active_pad_samples) if active_pad_samples else None,
        "count",
        "active_pad_contact",
        len(active_pad_samples),
        "" if active_pad_samples else "no_contact",
    )
    add(
        "stable_grasp_duration_s",
        sum(_duration(mask, dt) for mask in holds),
        "s",
        "held",
        sum(int(mask.sum()) for mask in holds),
    )
    longest = max(
        (max(0, end - start - 1) * dt for mask in clear_holds for start, end in _runs(mask)),
        default=None,
    )
    add(
        "unsupported_hold_longest_s",
        longest,
        "s",
        "held_above_exit_without_support",
        sum(int(mask.sum()) for mask in clear_holds),
        "" if longest is not None else "no_unsupported_hold",
    )
    add(
        "final_target_center_error_xy_m",
        max(target_errors) if target_errors else None,
        "m",
        "terminal_not_success_gate",
        len(target_errors),
    )
    add(
        "final_target_edge_margin_m",
        min(margins) if margins else None,
        "m",
        "terminal_ball_footprint",
        len(margins),
    )
    add("final_object_speed_mps", max(speeds) if speeds else None, "m/s", "terminal", len(speeds))

    transport_times, transport_paths, efficiencies, transport_speeds = [], [], [], []
    transit_samples, transit_held, support_samples = 0, 0, 0
    release_settle, settle_commit, final_stable = [], [], []
    for attempt in outcome.attempts:
        series = context.objects[attempt.object_uid]
        hand = attempt.hand_uid or context.spec.task.allowed_hands[0]
        lift = attempt.milestones.get("lift_clear")
        above = attempt.milestones.get("above_target")
        release = attempt.milestones.get("release_in")
        settled = attempt.milestones.get("settled_in")
        if lift is not None:
            end = min(
                index
                for index in (
                    attempt.deposited_index,
                    release,
                    attempt.invalidated_at,
                    context.n_steps - 1,
                )
                if index is not None
            )
            window = slice(lift, end + 1)
            count = max(0, end - lift + 1)
            transit_samples += count
            transit_held += int(series.held[hand][window].sum())
            support_samples += int(
                (
                    series.support_force[window]
                    >= rules.number("checkers.lift_clear.support_force_n")
                ).sum()
            )
            transport_speeds.extend(series.speed[window].tolist())
            if above is not None:
                points = record.body_position(series.body_index)[lift : above + 1]
                length = _path_length(points)
                transport_times.append((above - lift) * dt)
                transport_paths.append(length)
                if length > 1e-12:
                    efficiencies.append(
                        min(1.0, float(np.linalg.norm(points[-1] - points[0])) / length)
                    )
        if release is not None and settled is not None:
            release_settle.append((settled - release) * dt)
        if settled is not None and attempt.committed:
            settle_commit.append((attempt.commit_index - settled) * dt)
        if attempt.committed:
            stable = (
                series.inside_target
                & (series.robot_force_total < rules.number("checkers.release_in.residual_force_n"))
                & (series.speed <= rules.number("checkers.settled_in.max_speed_mps"))
                & (
                    series.angular_speed
                    <= rules.number("checkers.settled_in.max_angular_speed_radps")
                )
            )
            intervals = _runs(stable)
            final_stable.append(
                (intervals[-1][1] - max(intervals[-1][0], attempt.commit_index) - 1) * dt
                if intervals and intervals[-1][1] == context.n_steps
                else 0.0
            )

    for name, values, unit, window, reason in (
        (
            "lift_to_target_s",
            transport_times,
            "s",
            "same_attempt_lift_to_above_target",
            "target_not_reached",
        ),
        (
            "transport_object_path_m",
            transport_paths,
            "m",
            "same_attempt_lift_to_above_target",
            "target_not_reached",
        ),
        (
            "transport_path_directness",
            efficiencies,
            "fraction",
            "same_attempt_lift_to_above_target",
            "no_nonzero_completed_transport",
        ),
        (
            "release_to_settle_s",
            release_settle,
            "s",
            "same_attempt_release_to_settle",
            "never_settled_after_release",
        ),
        (
            "settle_to_commit_s",
            settle_commit,
            "s",
            "same_attempt_settle_to_commit",
            "never_committed",
        ),
    ):
        add(
            name,
            float(np.mean(values)) if values else None,
            unit,
            window,
            len(values),
            "" if values else reason,
        )
    add(
        "transport_speed_peak_mps",
        max(transport_speeds) if transport_speeds else None,
        "m/s",
        "lift_to_deposit_release_or_loss",
        len(transport_speeds),
        "" if transport_speeds else "no_lift",
    )
    add(
        "transport_held_ratio",
        transit_held / transit_samples if transit_samples else None,
        "fraction",
        "lift_to_deposit_release_or_loss",
        transit_samples,
        "" if transit_samples else "no_lift",
    )
    add(
        "transport_support_ratio",
        support_samples / transit_samples if transit_samples else None,
        "fraction",
        "lift_to_deposit_release_or_loss",
        transit_samples,
        "" if transit_samples else "no_lift",
    )
    add(
        "post_commit_stable_s",
        min(final_stable) if final_stable else None,
        "s",
        "terminal_contiguous_stable_after_commit",
        len(final_stable),
        "" if final_stable else "never_committed",
    )
    for label, entry in outcome.disturbance.items():
        for suffix, unit in (("shift_m", "m"), ("tilt_deg", "deg")):
            available = entry["available"]
            add(
                f"{label}_box_{suffix}",
                float(np.max(entry[suffix])) if available else None,
                unit,
                "episode",
                context.n_steps if available else 0,
                "" if available else "static_box_no_dynamic_motion_evidence",
            )

    out.update(_execution_metrics(context, version))
    return out


def _execution_metrics(context: JudgeContext, version: str) -> dict[str, Any]:
    arrays, out = context.record.arrays, {}

    def add(name, value, unit, support, missing="", source="act"):
        out[name] = _metric(
            value,
            unit=unit,
            source=source,
            window="episode",
            support_n=support,
            rule_version=version,
            missing_reason=missing,
        )

    accepted = arrays["act_accepted_q"].astype(float)
    capture, applied = arrays["obs_capture_tick"], arrays["act_applied_tick"]
    q = arrays["obs_q_rad"].astype(float)
    if len(accepted) >= 2:
        steps = np.max(np.abs(np.diff(accepted, axis=0)), axis=1)
        add("accepted_step_p95_rad", float(np.percentile(steps, 95)), "rad", len(steps))
        add("accepted_step_peak_rad", float(steps.max()), "rad", len(steps))
    else:
        for name in ("accepted_step_p95_rad", "accepted_step_peak_rad"):
            add(name, None, "rad", 0, "insufficient_actions")
    flags = arrays.get("act_clipping_flags")
    add(
        "clipped_action_frame_ratio",
        float(np.any(flags, axis=1).mean()) if flags is not None and flags.size else None,
        "fraction",
        len(accepted),
        "" if flags is not None and flags.size else "clipping_flags_not_recorded",
    )

    # Use a later observation, never the pre-action state that elicited the action.
    next_obs = np.searchsorted(capture, applied, side="right")
    eligible = next_obs < len(capture)
    indices = np.flatnonzero(eligible)
    if len(indices):
        next_action = np.r_[applied[1:], np.iinfo(np.int64).max]
        indices = indices[next_action[indices] > capture[next_obs[indices]]]
    residual = q[next_obs[indices]] - accepted[indices]
    add(
        "next_observation_target_rmse_rad",
        float(np.sqrt(np.mean(residual**2))) if residual.size else None,
        "rad",
        len(indices),
        "" if residual.size else "no_unambiguous_post_action_observation",
        source="act+obs",
    )
    add("post_action_observation_pairs", len(indices), "count", len(accepted), source="act+obs")
    request, response = (
        arrays.get("act_request_wall_time_s"),
        arrays.get("act_response_wall_time_s"),
    )
    latency = np.zeros(0)
    if request is not None and response is not None and request.shape == response.shape:
        valid = (
            np.isfinite(request)
            & np.isfinite(response)
            & (request >= 0)
            & (response >= request)
            & (response > 0)
        )
        latency = response[valid] - request[valid]
    add(
        "policy_wall_latency_p95_s",
        float(np.percentile(latency, 95)) if len(latency) else None,
        "s",
        len(latency),
        "" if len(latency) else "wall_time_not_recorded",
    )
    return out


def closure_onset(context: JudgeContext, hand: str) -> int | None:
    """合手起点：从 ``act`` 的屈曲通道推。

    定义（交付计划 §6 触觉行为诊断行）：相对 ReachInside→Touch 窗基线上升 ≥0.1 rad
    且 0.3 s 内不回落的第一个控制 tick。这是**说明性诊断**，不是因果证据——
    定时脚本一样会有漂亮的合手曲线。
    """

    meta = context.record.meta.get("action", {})
    indices = meta.get("hand_joint_indices", {}).get(hand)
    if not indices:
        return None
    arrays = context.record.arrays
    requested = arrays["act_requested_q"].astype(np.float64)
    applied = arrays["act_applied_tick"].astype(np.int64)
    if requested.shape[0] < 2:
        return None
    flexion = requested[:, list(indices)].mean(axis=1)

    baseline_n = max(1, requested.shape[0] // 10)
    baseline = float(np.median(flexion[:baseline_n]))
    period = float(np.median(np.diff(applied))) * context.dt if applied.size > 1 else context.dt
    hold_samples = max(1, round(0.3 / max(period, 1e-9)))

    rising = flexion - baseline >= 0.1
    for index in range(rising.size):
        if not rising[index]:
            continue
        end = index + hold_samples + 1
        if end > rising.size:
            break
        if bool(rising[index:end].all()):
            return int(applied[index])
    return None


def _tactile_behaviour_metrics(
    context: JudgeContext, outcome: AttemptOutcome, version: str
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    dt = context.dt

    first_touch = min(
        (a.milestones["touch"] for a in outcome.attempts if "touch" in a.milestones),
        default=None,
    )
    for hand in context.spec.task.allowed_hands:
        onset = closure_onset(context, hand)
        out[f"closure_onset_{hand}_s"] = _metric(
            None if onset is None else onset * dt,
            unit="s",
            source="act",
            window="episode",
            support_n=0 if onset is None else 1,
            rule_version=version,
            missing_reason=""
            if onset is not None
            else (
                "closure_onset_not_observed"
                if context.record.meta.get("action", {}).get("hand_joint_indices", {}).get(hand)
                else "no_hand_joint_index_map"
            ),
        )
        out[f"contact_to_closure_{hand}_s"] = _metric(
            None if (onset is None or first_touch is None) else (onset - first_touch) * dt,
            unit="s",
            source="act+truth",
            window="touch_to_closure",
            support_n=0 if (onset is None or first_touch is None) else 1,
            rule_version=version,
            missing_reason=""
            if (onset is not None and first_touch is not None)
            else "no_onset_or_touch",
        )

        # 先触后动：三项都按策略看得到的触觉读数与手指指令算，时刻以物理 tick 对齐。
        timing = touch_before_close(context, hand)
        touch = None if timing is None else timing["touch_tick"]
        motion = None if timing is None else timing["motion_tick"]
        reason = "rule_not_in_bundle" if timing is None else timing["status"]
        for name, value, unit in (
            ("tactile_first_feedback", None if touch is None else touch * dt, "s"),
            (
                "pre_touch_hand_change",
                None if timing is None else timing["pre_touch_change_rad"],
                "rad",
            ),
            (
                "touch_to_hand_motion",
                None if (touch is None or motion is None) else (motion - touch) * dt,
                "s",
            ),
        ):
            out[f"{name}_{hand}_{unit}"] = _metric(
                value,
                unit=unit,
                source="act+obs",
                window="touch_before_close",
                support_n=0 if value is None else 1,
                rule_version=version,
                missing_reason="" if value is not None else reason,
            )

        # 真值触球之后手指是否开始动。屏蔽触觉的对照集没有触觉读数，靠它看模型还合不合手。
        moved = None if first_touch is None else hand_motion_after(context, hand, first_touch)
        out[f"contact_to_hand_motion_{hand}_s"] = _metric(
            None if moved is None else (moved - first_touch) * dt,
            unit="s",
            source="act+truth",
            window="contact_to_hand_motion",
            support_n=0 if moved is None else 1,
            rule_version=version,
            missing_reason=""
            if moved is not None
            else "rule_not_in_bundle"
            if timing is None
            else "no_touch"
            if first_touch is None
            else "no_hand_motion_after_contact",
        )

    # 接触暴露率只是诊断：定时脚本也能刷高，不能叫"触觉使用度"。
    exposure = np.zeros(context.n_steps, dtype=bool)
    for series in context.objects.values():
        for hand in context.spec.task.allowed_hands:
            for state in series.pad_states.get(hand, {}).values():
                exposure |= state
    out["contact_exposure_ratio"] = _metric(
        float(exposure.mean()) if context.n_steps else None,
        unit="fraction",
        source="truth",
        window="episode",
        support_n=context.n_steps,
        rule_version=version,
    )
    return out


def _sensor_health_metrics(context: JudgeContext, version: str) -> dict[str, Any]:
    arrays = context.record.arrays
    out: dict[str, Any] = {}

    capture = arrays["obs_capture_tick"].astype(np.int64)
    period = context.spec.runtime.obs_period_ticks
    expected = (context.n_steps - 1) // period + 1 if period and context.n_steps else 0
    out["obs_capture_rate"] = _metric(
        float(capture.size) / expected if expected else None,
        unit="fraction",
        source="obs",
        window="episode",
        support_n=int(capture.size),
        rule_version=version,
        missing_reason="" if expected else "unknown_obs_period",
    )

    valid = arrays.get("obs_transport_valid")
    out["obs_transport_valid_ratio"] = _metric(
        float(np.mean(valid.astype(bool))) if valid is not None and valid.size else None,
        unit="fraction",
        source="obs",
        window="episode",
        support_n=0 if valid is None else int(valid.size),
        rule_version=version,
        missing_reason="" if valid is not None and valid.size else "transport_valid_not_recorded",
    )

    delivered = arrays.get("obs_delivered_tick")
    if delivered is not None and delivered.size and capture.size == delivered.size:
        lag = (delivered.astype(np.int64) - capture) * context.dt
        out["obs_delivery_lag_s"] = _metric(
            float(np.mean(lag)),
            unit="s",
            source="obs",
            window="episode",
            support_n=int(lag.size),
            rule_version=version,
        )
    else:
        out["obs_delivery_lag_s"] = _metric(
            None,
            unit="s",
            source="obs",
            window="episode",
            support_n=0,
            rule_version=version,
            missing_reason="delivered_tick_not_recorded",
        )

    counts = arrays["obs_tactile_counts"]
    saturation = context.spec.sensor.saturation_counts
    out["tactile_saturation_ratio"] = _metric(
        float(np.mean(counts >= saturation)) if counts.size else None,
        unit="fraction",
        source="obs",
        window="episode",
        support_n=int(counts.size),
        rule_version=version,
    )
    out["tactile_counts_peak"] = _metric(
        int(counts.max()) if counts.size else None,
        unit="counts",
        source="obs",
        window="episode",
        support_n=int(counts.size),
        rule_version=version,
    )
    return out
