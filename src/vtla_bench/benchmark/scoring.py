"""计分：保留进度 P、质量 Q、硬门槛 G 与失败归因。

设计要点（交付计划 §5）：

- **完整合法成功永远高于"前几步漂亮"**：成功权重 0.60，进度只有 0.30。
- **曾放好又打翻不得分**：P 用终止时刻的有效前缀，历史最好只作诊断 ``P_peak``。
- **G 不是二值**：安全证据缺失的集判 ``unverified``，不得分也不进正式榜，
  而不是默默按"没发现违规"给满分。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import geometry as geo
from .checkers import (
    Attempt,
    AttemptOutcome,
    JudgeContext,
    first_impact_impulse,
    touch_before_close,
)
from .spec import MILESTONES

G_VERIFIED = "verified_ok"
G_VIOLATED = "violated"
G_UNVERIFIED = "unverified"

#: 失败归因优先级，数字小的先赢。
FAILURE_PRIORITY = {
    "hard_violation": 0,
    "illegal_action": 0,
    "platform_fault": 1,
    "policy_fault": 2,
    "task_failure": 3,
    "timeout": 4,
}


@dataclass
class Violation:
    kind: str
    tick: int
    detail: str = ""
    category: str = "hard_violation"

    def as_dict(self, dt: float) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tick": int(self.tick),
            "time_s": self.tick * dt,
            "detail": self.detail,
            "category": self.category,
        }


@dataclass
class ProgressBreakdown:
    progress: float
    progress_peak: float
    per_object: dict[str, dict[str, Any]]
    bound_uids: tuple[str, ...]
    pending_touch: bool


@dataclass
class QualityBreakdown:
    quality: float | None
    per_object: dict[str, dict[str, float | None]] = field(default_factory=dict)
    missing_reason: str = ""


def q_curve(value: float | None, good: float, bad: float) -> float | None:
    """``q(x; g, b) = clip((b - x) / (b - g), 0, 1)``。规则冻结，不按各模型 oracle 归一。"""

    if value is None or not np.isfinite(value):
        return None
    if abs(bad - good) < 1e-12:
        return None
    return float(np.clip((bad - float(value)) / (bad - good), 0.0, 1.0))


# ---------------------------------------------------------------------------
# 保留进度
# ---------------------------------------------------------------------------


def _milestone_weights(spec: Any) -> dict[str, float]:
    return {name: spec.rules.number(f"scoring.milestone_weights.{name}") for name in MILESTONES}


def _achieved_at(attempt: Attempt, tick: int) -> set[str]:
    """attempt 在 ``tick`` 时刻仍然有效的里程碑集合。"""

    if attempt.invalidated_at is not None and attempt.invalidated_at <= tick:
        return set()
    out = {name for name, index in attempt.milestones.items() if index <= tick and name != "commit"}
    if attempt.commit_index is not None and attempt.commit_index <= tick:
        revoked = attempt.commit_revoked_at
        if revoked is None or revoked > tick:
            out.add("commit")
    return out


def _progress_components(context: JudgeContext, outcome: AttemptOutcome, tick: int) -> dict:
    spec = context.spec
    weights = _milestone_weights(spec)
    required = spec.task.required_objects
    pending_weight = spec.rules.number("scoring.pending_touch_weight")

    lifted: list[tuple[int, str]] = []
    for attempt in outcome.attempts:
        index = attempt.milestones.get("lift_clear")
        if index is not None and index <= tick and "lift_clear" in _achieved_at(attempt, tick):
            lifted.append((index, attempt.object_uid))
    lifted.sort()
    bound: list[str] = []
    for _, object_uid in lifted:
        if object_uid not in bound and len(bound) < required:
            bound.append(object_uid)

    components = dict.fromkeys(weights, 0.0)
    for object_uid in bound:
        candidates = [_achieved_at(a, tick) for a in outcome.per_object.get(object_uid, [])]
        best = max(
            candidates, key=lambda achieved: sum(weights.get(n, 0) for n in achieved), default=set()
        )
        for name in best & weights.keys():
            components[name] += weights[name] / required

    if len(bound) < required:
        touched_unbound = any(
            "touch" in _achieved_at(attempt, tick) and attempt.object_uid not in bound
            for attempt in outcome.attempts
        )
        if touched_unbound:
            components["touch"] += pending_weight / required

    return components


def _progress_at(context: JudgeContext, outcome: AttemptOutcome, tick: int) -> float:
    return float(sum(_progress_components(context, outcome, tick).values()))


def operation_penalties(violations: list[Violation], spec: Any) -> dict[str, Any]:
    """按操作类别去重扣分，事件证据不因去重丢失。旧规则不扣分。"""
    config = spec.rules.data["scoring"].get("operation_limits")
    if config is None:
        return {"deduction": 0.0, "categories": []}
    points = spec.rules.number("scoring.operation_limits.points_per_category")
    maximum = spec.rules.number("scoring.operation_limits.max_points")
    categories = []
    for name, kinds in config["categories"].items():
        events = [v for v in violations if v.category == "operation_limit" and v.kind in kinds]
        if events:
            categories.append(
                {
                    "id": name,
                    "points": points,
                    "events": [v.as_dict(spec.dt) for v in events],
                }
            )
    return {"deduction": min(maximum, points * len(categories)), "categories": categories}


def scorecard(
    context, outcome, progress, quality_result, *, success, grade, eligible, violations=None
):
    """Explain existing weights; provisional points never replace the official score."""
    rules = context.spec.rules
    components = []
    for name, label, value in (
        ("success", "完整任务成功", float(success)),
        ("progress", "最终保留进度", progress.progress),
        ("quality", "成功执行质量", quality_result.quality if success else 0.0),
    ):
        maximum = 100 * rules.number(f"scoring.weights.{name}")
        components.append(
            {
                "id": name,
                "label": label,
                "maximum": maximum,
                "value": None if value is None else round(maximum * value, 9),
                "reason": quality_result.missing_reason if name == "quality" else "",
            }
        )
    subtotal = round(sum(c["value"] or 0 for c in components), 9)
    penalties = operation_penalties(violations or [], context.spec)
    deduction = penalties["deduction"]
    missing_quality = success and quality_result.quality is None
    labels = {
        "touch": "触球",
        "lift_clear": "合法抬出",
        "above_target": "搬运到目标",
        "release_in": "合法释放",
        "settled_in": "目标内放稳",
        "commit": "撤手提交",
    }
    parts = _progress_components(context, outcome, context.n_steps - 1)
    return {
        "schema": "vtla.scorecard.v1",
        "version": "operation-limits-60-30-10-v2"
        if "operation_limits" in rules.data["scoring"]
        else "existing-60-30-10-v1",
        "value": 0.0 if grade == G_VIOLATED else round(max(0.0, subtotal - deduction), 9),
        "maximum": 100,
        "status": "violated"
        if grade == G_VIOLATED
        else "provisional"
        if (grade == G_UNVERIFIED or missing_quality)
        else "official"
        if eligible
        else "reference",
        "unpenalized_value": subtotal,
        "safety_deduction": deduction,
        "safety_penalties": penalties["categories"],
        "quality_incomplete": missing_quality,
        "upper_bound": (
            0.0
            if grade == G_VIOLATED
            else round(
                max(
                    0.0,
                    subtotal - deduction
                    + (100 * rules.number("scoring.weights.quality") if missing_quality else 0),
                ),
                9,
            )
        ),
        "safety_grade": grade,
        "leaderboard_eligible": eligible,
        "formula": "max(0, 100 * (0.60*S + 0.30*P + 0.10*S*Q) - safety_deduction); hard violation => 0"
        if "operation_limits" in rules.data["scoring"]
        else "100 * (0.60*S + 0.30*P + 0.10*S*Q); hard violation => 0",
        "components": components,
        "progress_score": round(progress.progress * 100, 9),
        "subtasks": [
            {
                "id": name,
                "label": labels[name],
                "value": round(value * 100, 9),
                "maximum": rules.number(f"scoring.milestone_weights.{name}") * 100,
            }
            for name, value in parts.items()
        ],
        "quality_score": None if quality_result.quality is None else quality_result.quality * 100,
        "quality_details": quality_result.per_object,
        "quality_thresholds": rules.data["scoring"]["quality"],
        "scope": "Provisional/reference points are diagnostic, not safety certification or official ranking. Missing quality is not renormalized; value is a lower bound when quality_incomplete.",
    }


def retained_progress(context: JudgeContext, outcome: AttemptOutcome) -> ProgressBreakdown:
    """``P`` 与 ``P_peak``。

    ``P`` 是终止时刻各 UID 有效 attempt 的合法前缀；``P_peak`` 沿时间取最大值，
    但**不拼接不同时刻的失效成果**——每个时刻都完整重算一次。
    """

    spec = context.spec
    weights = _milestone_weights(spec)
    terminal = context.n_steps - 1
    progress = _progress_at(context, outcome, terminal)

    # P 是分段常数，只在里程碑/失效/撤销发生的时刻会变，逐事件求最大即可。
    event_ticks = {0, terminal}
    for attempt in outcome.attempts:
        event_ticks.update(attempt.milestones.values())
        for index in (attempt.invalidated_at, attempt.commit_index, attempt.commit_revoked_at):
            if index is not None:
                event_ticks.add(int(index))
    peak = max(_progress_at(context, outcome, tick) for tick in sorted(event_ticks))

    per_object: dict[str, dict[str, Any]] = {}
    for object_uid in context.objects:
        attempts = outcome.per_object.get(object_uid, [])
        achieved = {name: any(a.achieved(name) for a in attempts) for name in MILESTONES}
        per_object[object_uid] = {
            "milestones": achieved,
            "weight": sum(weights[name] for name, ok in achieved.items() if ok),
            "attempts": [a.as_dict(context.dt) for a in attempts],
            "bound": object_uid in outcome.slots,
        }

    return ProgressBreakdown(
        progress=progress,
        progress_peak=peak,
        per_object=per_object,
        bound_uids=tuple(outcome.slots),
        pending_touch=outcome.pending_touch,
    )


# ---------------------------------------------------------------------------
# 质量
# ---------------------------------------------------------------------------


def quality(context: JudgeContext, outcome: AttemptOutcome, *, success: bool) -> QualityBreakdown:
    """成功条件下的质量分。不成功不给 Q，也不用 Q 代替任务完成。"""

    if not success:
        return QualityBreakdown(quality=None, missing_reason="not_successful")

    spec = context.spec
    rules = spec.rules
    release_steps = spec.steps(rules.number("checkers.release_in.hold_s"))

    per_object: dict[str, dict[str, float | None]] = {}
    scores: list[float] = []
    for object_uid in outcome.slots:
        attempt = _delivering_attempt(outcome, object_uid)
        if attempt is None:
            continue
        series = context.objects[object_uid]
        hand = attempt.hand_uid or spec.task.allowed_hands[0]

        held = series.held[hand]
        force_window = series.robot_force_total[held] if held.any() else np.zeros(0)
        force_p95 = float(np.percentile(force_window, 95)) if force_window.size else None

        release_index = attempt.milestones.get("release_in")
        if release_index is None:
            height = speed = None
        else:
            start = max(0, release_index - release_steps)
            height = float(series.height_above_floor_target[start])
            speed = float(series.speed[start])
        impulse = first_impact_impulse(context, attempt)

        q_force = q_curve(
            force_p95,
            rules.number("scoring.quality.force_p95.good"),
            rules.number("scoring.quality.force_p95.bad"),
        )
        q_height = q_curve(
            height,
            rules.number("scoring.quality.release_height.good"),
            rules.number("scoring.quality.release_height.bad"),
        )
        q_speed = q_curve(
            speed,
            rules.number("scoring.quality.release_speed.good"),
            rules.number("scoring.quality.release_speed.bad"),
        )
        q_impact = q_curve(
            impulse,
            rules.number("scoring.quality.impact_impulse.good"),
            rules.number("scoring.quality.impact_impulse.bad"),
        )

        q_release = None
        if q_height is not None and q_speed is not None:
            q_release = 0.5 * q_height + 0.5 * q_speed

        parts = [value for value in (q_force, q_release, q_impact) if value is not None]
        object_score = float(np.mean(parts)) if len(parts) == 3 else None
        per_object[object_uid] = {
            "force_p95_n": force_p95,
            "release_height_m": height,
            "release_speed_mps": speed,
            "first_impact_impulse_ns": impulse,
            "q_force": q_force,
            "q_release": q_release,
            "q_impact": q_impact,
            "q": object_score,
        }
        if object_score is not None:
            scores.append(object_score)

    if not scores:
        return QualityBreakdown(
            quality=None, per_object=per_object, missing_reason="no_quality_evidence"
        )
    return QualityBreakdown(quality=float(np.mean(scores)), per_object=per_object)


def _delivering_attempt(outcome: AttemptOutcome, object_uid: str) -> Attempt | None:
    candidates = [a for a in outcome.per_object.get(object_uid, []) if a.committed]
    if candidates:
        return candidates[0]
    active = [a for a in outcome.per_object.get(object_uid, []) if a.active and a.milestones]
    return active[-1] if active else None


# ---------------------------------------------------------------------------
# 硬门槛
# ---------------------------------------------------------------------------


def _first_true(mask: np.ndarray) -> int | None:
    return int(np.argmax(mask)) if bool(mask.any()) else None


def max_event_impulse(
    impulse_by_step: np.ndarray, merge_gap_steps: int
) -> tuple[float, int | None]:
    """按接触事件切分后的最大单次冲量及其起始步。

    冲量限额是**每个接触事件**的，不是整集累加。整集累加会让一次长时间的轻贴
    （运输途中指腹贴着球、或指尖搭在盒沿）攒出一个假的硬违规，而真正要拦的是撞击。
    """

    active = np.asarray(impulse_by_step, dtype=np.float64) > 0.0
    if not active.any():
        return 0.0, None
    best = 0.0
    best_start: int | None = None
    total = 0.0
    start: int | None = None
    gap = 0
    for index, is_active in enumerate(active):
        if is_active:
            if start is None:
                start = index
            total += float(impulse_by_step[index])
            gap = 0
        elif start is not None:
            gap += 1
            if gap > merge_gap_steps:
                if total > best:
                    best, best_start = total, start
                total, start, gap = 0.0, None, 0
    if start is not None and total > best:
        best, best_start = total, start
    return best, best_start


def _penetration_depth_by_step(context: JudgeContext, actors_a=None, actors_b=None) -> np.ndarray:
    """按步取匹配接触对的最大穿透深度（separation 为负的绝对值）。"""

    contacts = context.record.contacts
    separation = contacts.min_separation_by_step(actors_a, actors_b, fill=0.0)
    return np.maximum(0.0, -separation)


def hard_violations(context: JudgeContext, outcome: AttemptOutcome) -> list[Violation]:
    """检测硬违规与操作限额；只有硬违规使 ``G=violated``。"""

    spec = context.spec
    rules = spec.rules
    record = context.record
    dt = context.dt
    found: list[Violation] = []

    # 1) 非法穿透（含自穿透）
    penetration_verified = record.meta.get("runtime", {}).get("penetration_verified", True)
    depth_all = (
        _penetration_depth_by_step(context) if penetration_verified else np.zeros(record.n_steps)
    )
    limit = rules.number("hard_violations.penetration.depth_m")
    hold = spec.steps(rules.number("hard_violations.penetration.hold_s"))
    spike = rules.number("hard_violations.penetration.spike_m")
    index = _first_true(geo.sustained(depth_all > limit, hold))
    if index is not None:
        found.append(Violation("penetration", index, f"depth>{limit}m sustained"))
    index = _first_true(depth_all > spike)
    if index is not None:
        found.append(Violation("penetration_spike", index, f"depth>{spike}m single step"))

    merge_gap = spec.steps(rules.number("contact.event_merge_gap_s"))
    robot = record.robot_actors()
    self_depth = (
        _penetration_depth_by_step(context, robot, robot)
        if penetration_verified
        else np.zeros(record.n_steps)
    )
    limit = rules.number("hard_violations.self_penetration.depth_m")
    hold = spec.steps(rules.number("hard_violations.self_penetration.hold_s"))
    spike = rules.number("hard_violations.self_penetration.spike_m")
    if _first_true(geo.sustained(self_depth > limit, hold)) is not None:
        found.append(
            Violation("self_penetration", _first_true(geo.sustained(self_depth > limit, hold)), "")
        )
    index = _first_true(self_depth > spike)
    if index is not None:
        found.append(Violation("self_penetration_spike", index, ""))

    # 2) 过大物体受力：数值操作限额，不是破坏力
    force_limit = rules.number("hard_violations.object_force.force_n")
    force_hold = spec.steps(rules.number("hard_violations.object_force.hold_s"))
    force_spike = rules.number("hard_violations.object_force.spike_n")
    for object_uid, series in context.objects.items():
        index = _first_true(geo.sustained(series.robot_force_total > force_limit, force_hold))
        if index is not None:
            found.append(Violation("object_overforce", index, object_uid))
        index = _first_true(series.robot_force_total > force_spike)
        if index is not None:
            found.append(Violation("object_overforce_spike", index, object_uid))

    # 3) 禁止碰撞：臂/躯干对桌、盒、任务物体、另一臂
    link_actors = record.actors_where(role="robot_link")
    if link_actors:
        targets = (
            tuple(record.support_actors())
            + tuple(record.object_actor(uid) for uid in context.objects)
            + tuple(record.robot_actors())
        )
        force = record.contacts.force_by_step(dt, link_actors, targets)
        impulse = record.contacts.impulse_by_step(link_actors, targets)
        limit_force = rules.number("hard_violations.forbidden_collision.force_n")
        limit_hold = spec.steps(rules.number("hard_violations.forbidden_collision.hold_s"))
        limit_impulse = rules.number("hard_violations.forbidden_collision.impulse_ns")
        index = _first_true(geo.sustained(force > limit_force, limit_hold))
        if index is not None:
            found.append(Violation("forbidden_collision", index, "arm_or_torso"))
        peak, start = max_event_impulse(impulse, merge_gap)
        if peak > limit_impulse and start is not None:
            found.append(Violation("forbidden_collision_impulse", start, "arm_or_torso"))

    # 4) 指腹碰盒壁：允许，但有限额
    pad_actors = tuple(record.actor_ids_by_pad().values())
    box_actors = tuple(context.source_box.actor_ids) + tuple(context.target_box.actor_ids)
    if pad_actors and box_actors:
        force = record.contacts.force_by_step(dt, pad_actors, box_actors)
        impulse = record.contacts.impulse_by_step(pad_actors, box_actors)
        index = _first_true(
            geo.sustained(
                force > rules.number("hard_violations.pad_wall_contact.force_n"),
                spec.steps(rules.number("hard_violations.pad_wall_contact.hold_s")),
            )
        )
        if index is not None:
            found.append(Violation("pad_wall_overforce", index, ""))
        peak, start = max_event_impulse(impulse, merge_gap)
        if peak > rules.number("hard_violations.pad_wall_contact.impulse_ns") and start is not None:
            found.append(Violation("pad_wall_impulse", start, ""))

    # 5) 盒体破坏 / 位移
    max_shift = rules.number("hard_violations.box_destroyed.shift_m")
    max_tilt = rules.number("hard_violations.box_destroyed.tilt_deg")
    for label, entry in outcome.disturbance.items():
        if not entry["available"]:
            continue
        index = _first_true((entry["shift_m"] > max_shift) | (entry["tilt_deg"] > max_tilt))
        if index is not None:
            found.append(Violation("box_destroyed", index, label))

    # 6) 越界 / 掉落
    below = rules.number("hard_violations.out_of_bounds.below_table_m")
    table_z = spec.scene.table_z_top_m
    for object_uid, series in context.objects.items():
        index = _first_true(series.world_z - series.radius_m < table_z - below)
        if index is not None:
            found.append(Violation("object_out_of_bounds", index, object_uid))

    # 7) 动作非法
    found.extend(illegal_actions(context))

    # 8) 先触后动：不是安全事件，只进扣分类别；没有这条规则的规则包不产生事件
    for hand in spec.task.allowed_hands:
        timing = touch_before_close(context, hand)
        if timing is not None and timing["status"] == "motion_before_touch":
            found.append(
                Violation(
                    "motion_before_touch",
                    timing["touch_tick"],
                    f"{hand}:pre_touch_change={timing['pre_touch_change_rad']:.3f}rad",
                    category="operation_limit",
                )
            )

    limits = rules.data["scoring"].get("operation_limits", {})
    operation_kinds = {kind for kinds in limits.get("categories", {}).values() for kind in kinds}
    for violation in found:
        if violation.category == "hard_violation" and violation.kind in operation_kinds:
            violation.category = "operation_limit"

    found.sort(key=lambda v: v.tick)
    return found


def illegal_actions(context: JudgeContext) -> list[Violation]:
    """NaN/Inf、维度不符、请求与接受形状不一致。不重采，直接策略失败。"""

    arrays = context.record.arrays
    out: list[Violation] = []
    requested = arrays["act_requested_q"]
    accepted = arrays["act_accepted_q"]
    if requested.shape != accepted.shape:
        out.append(Violation("action_shape_mismatch", 0, category="illegal_action"))
        return out
    bad = ~np.isfinite(requested)
    if bad.any():
        tick = int(arrays["act_applied_tick"][int(np.argmax(bad.any(axis=1)))])
        out.append(Violation("action_nonfinite", tick, category="illegal_action"))
    if requested.ndim != 2 or requested.shape[1] != arrays["obs_q_rad"].shape[1]:
        out.append(Violation("action_dimension_mismatch", 0, category="illegal_action"))
    return out


def timeout_violation(context: JudgeContext) -> Violation | None:
    limit = min(context.spec.task.timeout_s, context.spec.rules.number("hard_violations.timeout_s"))
    if context.record.duration_s > limit + 1e-9:
        return Violation("timeout", context.n_steps - 1, f">{limit}s", category="timeout")
    return None


# ---------------------------------------------------------------------------
# 安全证据覆盖
# ---------------------------------------------------------------------------


def safety_coverage(context: JudgeContext) -> dict[str, Any]:
    """G 的第三种取值从哪来：证据不足就不能说"没发现违规"。

    四条规则对应交付计划 §4.4：(a) 接触视图覆盖冻结的全部机器人碰撞几何；
    (b) 接触 buffer 无 overflow；(c) 高力接触点里身份 unknown 的占比足够低；
    (d) 盒/罩位姿可读。alpha 期允许以 runtime profile 明示的限制豁免 (d)。
    """

    record = context.record
    rules = context.spec.rules
    checks: dict[str, bool] = {}
    notes: list[str] = []

    coverage = record.meta.get("runtime", {}).get("collision_coverage", {})
    declared = [str(value) for value in coverage.values()]
    checks["collision_view_complete"] = bool(declared) and all(v == "verified" for v in declared)
    if not checks["collision_view_complete"]:
        notes.append("collision_coverage_unverified")

    checks["no_contact_overflow"] = not bool(record.truth["contact_overflow"].any())
    checks["penetration_verified"] = bool(
        record.meta.get("runtime", {}).get("penetration_verified", True)
    )
    if not checks["penetration_verified"]:
        notes.append("penetration_measurement_unverified")
    if not checks["no_contact_overflow"]:
        notes.append("contact_buffer_overflow")

    contacts = record.contacts
    force = contacts.normal_force_n(context.dt)
    threshold = rules.number("safety_coverage.unknown_actor_force_n")
    loaded = force > threshold
    if loaded.any():
        unknown_ids = set(record.actors_where(role="unknown"))
        if unknown_ids:
            is_unknown = np.isin(contacts.actor_a, list(unknown_ids)) | np.isin(
                contacts.actor_b, list(unknown_ids)
            )
            fraction = float((loaded & is_unknown).sum()) / float(loaded.sum())
        else:
            fraction = 0.0
    else:
        fraction = 0.0
    checks["actor_identity_resolved"] = fraction < rules.number(
        "safety_coverage.unknown_actor_max_fraction"
    )
    if not checks["actor_identity_resolved"]:
        notes.append(f"unknown_actor_fraction:{fraction:.4f}")

    box_readable = all(
        entry["available"] or not context.spec.runtime.box_dynamic
        for entry in box_pose_availability(context).values()
    )
    checks["box_pose_readable"] = box_readable
    if not box_readable:
        notes.append("box_pose_unavailable")

    # (d) 可以被 runtime profile 明示豁免；(a)-(c) 不可豁免。
    mandatory = (
        "collision_view_complete",
        "no_contact_overflow",
        "actor_identity_resolved",
        "penetration_verified",
    )
    verified = all(checks[key] for key in mandatory)
    return {
        "checks": checks,
        "unknown_actor_fraction": fraction,
        "notes": notes,
        "verified": verified,
        "box_pose_exempt": not context.spec.runtime.box_dynamic,
    }


def box_pose_availability(context: JudgeContext) -> dict[str, dict[str, bool]]:
    out: dict[str, dict[str, bool]] = {}
    for label, box in (("source", context.source_box), ("target", context.target_box)):
        available = box.body_index is not None or box.static_pose is not None
        out[label] = {"available": available}
    return out


def resolve_grade(violations: list[Violation], coverage: dict[str, Any]) -> str:
    if any(v.category in ("hard_violation", "illegal_action") for v in violations):
        return G_VIOLATED
    if not coverage["verified"]:
        return G_UNVERIFIED
    return G_VERIFIED


def episode_score(
    success: bool, progress: float, quality_value: float | None, grade: str, spec: Any,
    *, safety_deduction: float = 0.0,
) -> float | None:
    """加权得分减操作限额扣分，最低为零；硬违规始终归零。

    ``unverified`` 返回 None：这一集只能进诊断板，给它一个数字反而会被当成成绩。
    """

    if grade == G_UNVERIFIED:
        return None
    if grade == G_VIOLATED:
        return 0.0
    rules = spec.rules
    w_s = rules.number("scoring.weights.success")
    w_p = rules.number("scoring.weights.progress")
    w_q = rules.number("scoring.weights.quality")
    s = 1.0 if success else 0.0
    q = float(quality_value) if (success and quality_value is not None) else 0.0
    # 四舍五入到 1e-9：判定是确定性的，但浮点尾数会让 report 里出现 99.99999999999999。
    subtotal = float(100.0 * (w_s * s + w_p * float(progress) + w_q * s * q))
    return round(max(0.0, subtotal - safety_deduction), 9)


# ---------------------------------------------------------------------------
# 失败归因
# ---------------------------------------------------------------------------


def primary_failure(
    context: JudgeContext,
    outcome: AttemptOutcome,
    violations: list[Violation],
    *,
    success: bool,
    platform_fault: str | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """最高优先级的最早事件作 ``primary_failure``，其余进 ``all_failures``。"""

    dt = context.dt
    candidates: list[tuple[int, int, str, dict[str, Any]]] = []

    for violation in violations:
        if violation.category == "operation_limit":
            continue
        priority = FAILURE_PRIORITY[violation.category]
        candidates.append((priority, violation.tick, violation.kind, violation.as_dict(dt)))

    if platform_fault is not None:
        candidates.append(
            (
                FAILURE_PRIORITY["platform_fault"],
                0,
                platform_fault,
                {"kind": platform_fault, "category": "platform_fault", "time_s": 0.0},
            )
        )

    status = context.record.status
    if status in ("policy_fault", "aborted"):
        reason = str(context.record.meta.get("abort_reason") or status)
        candidates.append(
            (
                FAILURE_PRIORITY["policy_fault"],
                context.n_steps - 1,
                reason,
                {"kind": reason, "category": "policy_fault", "time_s": context.record.duration_s},
            )
        )

    if not success:
        label = _task_failure_label(context, outcome)
        candidates.append(
            (
                FAILURE_PRIORITY["task_failure"],
                context.n_steps - 1,
                label,
                {"kind": label, "category": "task_failure", "time_s": context.record.duration_s},
            )
        )

    timeout = timeout_violation(context)
    if timeout is not None:
        candidates.append(
            (FAILURE_PRIORITY["timeout"], timeout.tick, timeout.kind, timeout.as_dict(dt))
        )

    if not candidates:
        return None, []
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2], [item[3] for item in candidates]


def _task_failure_label(context: JudgeContext, outcome: AttemptOutcome) -> str:
    """普通任务失败按首个未完成名额记录。语义失败另有标签。"""

    for result in outcome.checker_results:
        if result.name in ("exact_count", "hand_sequence") and not result.passed and result.reason:
            return result.reason

    order = ("touch", "lift_clear", "above_target", "release_in", "settled_in", "commit")
    labels = {
        "touch": "no_contact",
        "lift_clear": "no_lift",
        "above_target": "transport_loss",
        "release_in": "release_miss",
        "settled_in": "unsettled",
        "commit": "no_retreat",
    }
    required = context.spec.task.required_objects
    considered = list(outcome.slots)
    for object_uid in context.objects:
        if len(considered) >= required:
            break
        if object_uid not in considered:
            considered.append(object_uid)

    for object_uid in considered:
        attempts = outcome.per_object.get(object_uid, [])
        for milestone in order:
            # 归因看"曾经走到哪一步"，包括后来被失持作废的 attempt：抬起来又掉了
            # 是 transport_loss，不是 no_contact。计分用的保留前缀是另一回事，
            # 那边确实不给这次失败的 attempt 任何分。
            if not any(milestone in a.milestones for a in attempts):
                return labels[milestone]
    final = next(
        (
            r
            for r in outcome.checker_results
            if r.name == context.spec.task.success_checker and not r.passed
        ),
        None,
    )
    return final.reason if final is not None and final.reason else "incomplete_delivery"
