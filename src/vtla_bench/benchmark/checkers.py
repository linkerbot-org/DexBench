"""checker 词表与 attempt 状态机（rules 0.2.0-draft）。

两条纪律贯穿全文：

**因果前置**。每个里程碑都要求同一个 ``(object_uid, attempt_id)`` 上的前一个里程碑
已经成立。把球拍进接收盒不会拿到放置分，因为它没有合法的 ``LiftClear``。

**保留而非历史最好**。曾经放好又打翻不得分：commit 会被后续接触撤销，失持会让整个
attempt 作废，进度按终止时刻的有效前缀算。历史最好只作为诊断量 ``P_peak``。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import geometry as geo
from .spec import MILESTONES


@dataclass(frozen=True)
class CheckerResult:
    """一条判据的结论。``evidence_indices`` 是支持该结论的物理步下标。"""

    name: str
    passed: bool
    t_start: float | None = None
    t_end: float | None = None
    object_uid: str | None = None
    hand_uid: str | None = None
    attempt_id: int | None = None
    evidence_indices: tuple[int, ...] = ()
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "object_uid": self.object_uid,
            "hand_uid": self.hand_uid,
            "attempt_id": self.attempt_id,
            "evidence_indices": list(self.evidence_indices[:16]),
            "reason": self.reason,
        }


@dataclass
class Attempt:
    """一个球的一次取放尝试。同球可以重试，旧证据不复用。"""

    attempt_id: int
    object_uid: str
    hand_uid: str | None
    start_index: int
    milestones: dict[str, int] = field(default_factory=dict)
    caged_index: int | None = None
    deposited_index: int | None = None
    invalidated_at: int | None = None
    invalid_reason: str = ""
    commit_index: int | None = None
    commit_revoked_at: int | None = None

    @property
    def active(self) -> bool:
        return self.invalidated_at is None

    @property
    def committed(self) -> bool:
        return self.commit_index is not None and self.commit_revoked_at is None

    def achieved(self, milestone: str) -> bool:
        """终止时仍然有效的里程碑。attempt 作废后什么都不留。"""

        if not self.active:
            return False
        if milestone == "commit":
            return self.committed
        return milestone in self.milestones

    def as_dict(self, dt: float) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "object_uid": self.object_uid,
            "hand_uid": self.hand_uid,
            "start_time_s": self.start_index * dt,
            "milestones": {name: index * dt for name, index in sorted(self.milestones.items())},
            "milestone_ticks": dict(sorted(self.milestones.items())),
            "caged_time_s": None if self.caged_index is None else self.caged_index * dt,
            "deposited_time_s": None if self.deposited_index is None else self.deposited_index * dt,
            "invalidated_at_s": None if self.invalidated_at is None else self.invalidated_at * dt,
            "invalid_reason": self.invalid_reason,
            "commit_time_s": None if self.commit_index is None else self.commit_index * dt,
            "commit_revoked_at_s": (
                None if self.commit_revoked_at is None else self.commit_revoked_at * dt
            ),
            "active": self.active,
            "committed": self.committed,
        }


@dataclass
class ObjectSeries:
    """一个球的全部逐步派生量。checker 只读这些数组，不再回头碰原始 CSR。"""

    object_uid: str
    body_index: int
    radius_m: float
    mass_kg: float
    local_source: np.ndarray
    local_target: np.ndarray
    inside_source: np.ndarray
    inside_target: np.ndarray
    speed: np.ndarray
    angular_speed: np.ndarray
    support_force: np.ndarray
    robot_force_total: np.ndarray
    hand_force: dict[str, np.ndarray]
    held: dict[str, np.ndarray]
    pad_states: dict[str, dict[str, np.ndarray]]
    height_above_exit: np.ndarray
    height_above_rim_target: np.ndarray
    height_above_floor_target: np.ndarray
    footprint_in_target: np.ndarray
    retreat_clearance: np.ndarray
    world_z: np.ndarray


@dataclass
class JudgeContext:
    """一集判定的共享上下文。judge / scoring / metrics 都从这里取派生量。"""

    record: Any
    spec: Any
    source_box: geo.BoxGeometry
    target_box: geo.BoxGeometry
    objects: dict[str, ObjectSeries]
    required_uids: tuple[str, ...]

    @property
    def dt(self) -> float:
        return self.record.dt

    @property
    def n_steps(self) -> int:
        return self.record.n_steps


def target_contains_ball(box: geo.BoxGeometry, local: np.ndarray, radius: float, spec: Any) -> np.ndarray:
    """复杂与简单体系共用任务已有的目标容纳口径。"""
    epsilon = spec.rules.number("geometry.inside_epsilon_m")
    if spec.task.data.get("target_containment", "full_volume") == "footprint_on_floor":
        return box.on_floor_inset(
            local, radius, epsilon, spec.rules.number("checkers.deposited.floor_gap_m")
        )
    return box.inside_ball(local, radius, epsilon)


def build_context(record: Any, spec: Any) -> JudgeContext:
    """一次性算出所有 checker 需要的逐步量。"""

    rules = spec.rules
    epsilon = rules.number("geometry.inside_epsilon_m")
    inset = rules.number("geometry.footprint_inset_m")

    source_box = geo.BoxGeometry.from_manifest(
        spec.task.source_box, record.box_entry(spec.task.source_box)
    )
    target_box = geo.BoxGeometry.from_manifest(
        spec.task.target_box, record.box_entry(spec.task.target_box)
    )

    hands = tuple(spec.task.allowed_hands)
    objects: dict[str, ObjectSeries] = {}
    for object_uid in record.object_uids():
        entry = record.object_entry(object_uid)
        body_index = int(entry["body_index"])
        radius = float(entry.get("radius_m", spec.scene.object_radius_m))
        mass = float(entry.get("mass_kg", spec.scene.object_mass_kg))
        position = record.body_position(body_index)

        local_source = source_box.to_local(record, position)
        local_target = target_box.to_local(record, position)

        pad_states = {
            hand: geo.pad_contact_states(record, spec, object_uid, hand) for hand in hands
        }
        held = {hand: geo.held_mask(record, spec, object_uid, hand) for hand in hands}
        hand_force = {hand: geo.hand_object_force(record, object_uid, hand) for hand in hands}

        object_actor = record.object_actor(object_uid)
        retreat_targets = tuple(target_box.actor_ids) + (object_actor,)
        clearance = record.contacts.min_separation_by_step(record.robot_actors(), retreat_targets)

        objects[object_uid] = ObjectSeries(
            object_uid=object_uid,
            body_index=body_index,
            radius_m=radius,
            mass_kg=mass,
            local_source=local_source,
            local_target=local_target,
            inside_source=source_box.at_source(local_source, radius, epsilon),
            inside_target=target_contains_ball(target_box, local_target, radius, spec),
            speed=record.body_linear_speed(body_index),
            angular_speed=record.body_angular_speed(body_index),
            support_force=geo.support_force(record, object_uid),
            robot_force_total=geo.hand_object_force(record, object_uid, None),
            hand_force=hand_force,
            held=held,
            pad_states=pad_states,
            height_above_exit=source_box.height_above_exit(local_source, radius),
            height_above_rim_target=target_box.height_above_rim(local_target, radius),
            height_above_floor_target=target_box.height_above_floor(local_target, radius),
            footprint_in_target=target_box.footprint_inset_contains_xy(local_target, radius, inset),
            retreat_clearance=clearance,
            world_z=position[:, 2],
        )

    required = tuple(record.manifest.get("required_object_uids", ())) or tuple(objects)
    return JudgeContext(
        record=record,
        spec=spec,
        source_box=source_box,
        target_box=target_box,
        objects=objects,
        required_uids=required,
    )


# ---------------------------------------------------------------------------
# 逐步条件序列
# ---------------------------------------------------------------------------


def _pad_count(series: ObjectSeries, hand: str) -> np.ndarray:
    states = series.pad_states.get(hand, {})
    if not states:
        return np.zeros(series.speed.shape[0], dtype=np.int64)
    return np.sum(np.stack(list(states.values()), axis=0), axis=0)


def _touch_series(context: JudgeContext, series: ObjectSeries, hand: str) -> np.ndarray:
    """任一允许手的指腹接触激活，且球仍在起点盒里。"""

    return (_pad_count(series, hand) >= 1) & series.inside_source


def _caged_series(context: JudgeContext, series: ObjectSeries, hand: str) -> np.ndarray:
    rules = context.spec.rules
    min_pads = rules.integer("checkers.caged.min_pads")
    steps = context.spec.steps(rules.number("checkers.caged.hold_s"))
    return geo.sustained(_pad_count(series, hand) >= min_pads, steps)


def _lift_clear_series(context: JudgeContext, series: ObjectSeries, hand: str) -> np.ndarray:
    """抬出出口平面、仍被握住、且完全脱离所有非机器人支撑。"""

    rules = context.spec.rules
    clearance = rules.number("checkers.lift_clear.exit_clearance_m")
    support_limit = rules.number("checkers.lift_clear.support_force_n")
    steps = context.spec.steps(rules.number("checkers.lift_clear.hold_s"))
    instant = (
        (series.height_above_exit >= clearance)
        & series.held[hand]
        & (series.support_force < support_limit)
    )
    return geo.sustained(instant, steps)


def _above_target_series(context: JudgeContext, series: ObjectSeries, hand: str) -> np.ndarray:
    rules = context.spec.rules
    rim_clearance = rules.number("checkers.above_target.rim_clearance_m")
    steps = context.spec.steps(rules.number("checkers.above_target.hold_s"))
    instant = (
        series.footprint_in_target
        & (series.height_above_rim_target >= rim_clearance)
        & series.held[hand]
    )
    return geo.sustained(instant, steps)


def _deposited_series(context: JudgeContext, series: ObjectSeries) -> np.ndarray:
    """已合法下放并由目标盒支撑。进入之后失持规则不再适用，可以缓慢卸载。"""

    rules = context.spec.rules
    floor_gap = rules.number("checkers.deposited.floor_gap_m")
    max_speed = rules.number("checkers.deposited.max_speed_mps")
    steps = context.spec.steps(rules.number("checkers.deposited.hold_s"))
    on_floor = series.height_above_floor_target <= floor_gap
    instant = series.footprint_in_target & on_floor & (series.speed <= max_speed)
    return geo.sustained(instant, steps)


def _release_series(context: JudgeContext, series: ObjectSeries) -> np.ndarray:
    rules = context.spec.rules
    residual = rules.number("checkers.release_in.residual_force_n")
    steps = context.spec.steps(rules.number("checkers.release_in.hold_s"))
    return geo.sustained(series.robot_force_total < residual, steps)


def _settled_series(context: JudgeContext, series: ObjectSeries) -> np.ndarray:
    rules = context.spec.rules
    max_speed = rules.number("checkers.settled_in.max_speed_mps")
    max_omega = rules.number("checkers.settled_in.max_angular_speed_radps")
    residual = rules.number("checkers.release_in.residual_force_n")
    steps = context.spec.steps(rules.number("checkers.settled_in.hold_s"))
    instant = (
        series.inside_target
        & (series.robot_force_total < residual)
        & (series.speed <= max_speed)
        & (series.angular_speed <= max_omega)
    )
    return geo.sustained(instant, steps)


def _retreat_series(context: JudgeContext, series: ObjectSeries) -> np.ndarray:
    """机器人与已交付球、目标盒内腔之间的间隙足够大。

    间隙用接触对的最小 separation 近似：物理引擎只在接触偏移内报点，报不出来的步
    认为间隙足够。这个近似是保守方向以外的简化，写在 report 的 caveat 里。
    """

    rules = context.spec.rules
    clearance = rules.number("checkers.retreat.clearance_m")
    steps = context.spec.steps(rules.number("checkers.retreat.hold_s"))
    return geo.sustained(series.retreat_clearance >= clearance, steps)


def box_disturbance(context: JudgeContext) -> dict[str, Any]:
    """两个盒的位移与倾角。静态碰撞体没有位移证据，报 n/a。"""

    out: dict[str, Any] = {}
    for label, box in (("source", context.source_box), ("target", context.target_box)):
        if not box.dynamic or box.body_index is None:
            out[label] = {"available": False, "shift_m": None, "tilt_deg": None}
            continue
        position = context.record.body_position(box.body_index)
        quat = context.record.body_quaternion(box.body_index)
        shift = np.linalg.norm(position - position[0], axis=1)
        tilt = geo.tilt_deg(quat, quat[0:1])
        out[label] = {
            "available": True,
            "shift_m": shift,
            "tilt_deg": tilt,
        }
    return out


def _box_ok_series(context: JudgeContext, disturbance: dict[str, Any]) -> np.ndarray:
    rules = context.spec.rules
    max_shift = rules.number("checkers.commit.max_box_shift_m")
    max_tilt = rules.number("checkers.commit.max_box_tilt_deg")
    ok = np.ones(context.n_steps, dtype=bool)
    for entry in disturbance.values():
        if not entry["available"]:
            continue
        ok &= (entry["shift_m"] <= max_shift) & (entry["tilt_deg"] <= max_tilt)
    return ok


# ---------------------------------------------------------------------------
# attempt 状态机
# ---------------------------------------------------------------------------


@dataclass
class AttemptOutcome:
    attempts: list[Attempt]
    slots: list[str]
    checker_results: list[CheckerResult]
    pending_touch: bool
    per_object: dict[str, list[Attempt]]
    disturbance: dict[str, Any]


class AttemptMachine:
    """逐球逐 attempt 推进里程碑，处理名额绑定、失持、恢复与撤销。"""

    def __init__(self, context: JudgeContext) -> None:
        self.context = context
        self.spec = context.spec
        self.record = context.record
        self.rules = context.spec.rules
        self.slip_steps = context.spec.steps(self.rules.number("attempts.slip_break_s"))
        self.contact_force_on = self.rules.number("contact.activate_force_n")
        self._next_attempt_id = 1

    def run(self) -> AttemptOutcome:
        context = self.context
        hands = tuple(self.spec.task.allowed_hands)
        disturbance = box_disturbance(context)
        box_ok = _box_ok_series(context, disturbance)

        per_object: dict[str, list[Attempt]] = {}
        all_attempts: list[Attempt] = []
        results: list[CheckerResult] = []
        pending_touch = False

        for object_uid, series in context.objects.items():
            touch = {hand: _touch_series(context, series, hand) for hand in hands}
            caged = {hand: _caged_series(context, series, hand) for hand in hands}
            lift = {hand: _lift_clear_series(context, series, hand) for hand in hands}
            above = {hand: _above_target_series(context, series, hand) for hand in hands}
            deposited = _deposited_series(context, series)
            release = _release_series(context, series)
            settled = _settled_series(context, series)
            retreat = _retreat_series(context, series)
            any_hand_contact = np.zeros(context.n_steps, dtype=bool)
            for hand in hands:
                any_hand_contact |= _pad_count(series, hand) >= 1

            attempts = self._walk_object(
                object_uid,
                series,
                touch,
                caged,
                lift,
                above,
                deposited,
                release,
                settled,
                retreat,
                box_ok,
                any_hand_contact,
            )
            per_object[object_uid] = attempts
            all_attempts.extend(attempts)
            results.extend(self._results_for(object_uid, attempts))
            if attempts and not any(a.achieved("lift_clear") for a in attempts):
                pending_touch = pending_touch or any(a.achieved("touch") for a in attempts)

        # 交付名额按首次合法 LiftClear 的时间顺序绑定。
        lifted = [a for a in all_attempts if a.achieved("lift_clear")]
        lifted.sort(key=lambda a: a.milestones["lift_clear"])
        slots: list[str] = []
        for attempt in lifted:
            if attempt.object_uid not in slots and len(slots) < self.spec.task.required_objects:
                slots.append(attempt.object_uid)

        return AttemptOutcome(
            attempts=all_attempts,
            slots=slots,
            checker_results=results,
            pending_touch=pending_touch and not slots,
            per_object=per_object,
            disturbance=disturbance,
        )

    def _walk_object(
        self,
        object_uid: str,
        series: ObjectSeries,
        touch: dict[str, np.ndarray],
        caged: dict[str, np.ndarray],
        lift: dict[str, np.ndarray],
        above: dict[str, np.ndarray],
        deposited: np.ndarray,
        release: np.ndarray,
        settled: np.ndarray,
        retreat: np.ndarray,
        box_ok: np.ndarray,
        any_hand_contact: np.ndarray,
    ) -> list[Attempt]:
        rules = self.rules
        spec = self.spec
        release_steps = spec.steps(rules.number("checkers.release_in.hold_s"))
        lookback_steps = spec.steps(rules.number("checkers.release_in.held_lookback_s"))
        max_overshoot = rules.value("checkers.release_in.max_rim_overshoot_m")
        if max_overshoot is not None:
            max_overshoot = rules.number("checkers.release_in.max_rim_overshoot_m")
        slip_only_outside = rules.data["attempts"].get("slip_only_outside_target", False)
        min_lift = rules.number("checkers.lift_clear.min_lift_m")
        hands = tuple(spec.task.allowed_hands)

        attempts: list[Attempt] = []
        current: Attempt | None = None
        break_run = 0

        for k in range(self.context.n_steps):
            if current is None or not current.active:
                for hand in hands:
                    if touch[hand][k]:
                        current = Attempt(
                            attempt_id=self._next_attempt_id,
                            object_uid=object_uid,
                            hand_uid=hand,
                            start_index=k,
                        )
                        current.milestones["touch"] = k
                        self._next_attempt_id += 1
                        attempts.append(current)
                        break_run = 0
                        break
                continue

            hand = current.hand_uid or hands[0]

            if current.caged_index is None and caged[hand][k]:
                current.caged_index = k

            if "lift_clear" not in current.milestones:
                if lift[hand][k] and "touch" in current.milestones:
                    start_z = series.world_z[current.start_index]
                    if series.world_z[k] - start_z >= min_lift:
                        current.milestones["lift_clear"] = k
            else:
                # 新规则允许在目标盒上方自由释放，旧规则仍按接触断开计失持。
                if current.deposited_index is None and "release_in" not in current.milestones:
                    if any_hand_contact[k] or (slip_only_outside and series.footprint_in_target[k]):
                        break_run = 0
                    else:
                        break_run += 1
                        if break_run > self.slip_steps:
                            current.invalidated_at = k
                            current.invalid_reason = "slip"
                            current = None
                            continue

                if "above_target" not in current.milestones and above[hand][k]:
                    current.milestones["above_target"] = k

                if (
                    current.deposited_index is None
                    and deposited[k]
                    and "above_target" in current.milestones
                ):
                    current.deposited_index = k

                if "release_in" not in current.milestones and release[k]:
                    start = k - release_steps
                    if (
                        start >= 0
                        and self._release_start_legal(series, start, max_overshoot)
                        and self._release_precondition(
                            series, current, start, lookback_steps, hands
                        )
                    ):
                        current.milestones["release_in"] = k

                if (
                    "settled_in" not in current.milestones
                    and settled[k]
                    and "release_in" in current.milestones
                ):
                    current.milestones["settled_in"] = k

                if (
                    current.commit_index is None
                    and "settled_in" in current.milestones
                    and settled[k]
                    and retreat[k]
                    and box_ok[k]
                ):
                    current.commit_index = k
                    current.milestones["commit"] = k
                elif current.committed and any_hand_contact[k]:
                    # 提交后又碰球：撤销交付，若球仍在目标盒内可以恢复。
                    current.commit_revoked_at = k
                elif (
                    current.commit_index is not None
                    and current.commit_revoked_at is not None
                    and settled[k]
                    and retreat[k]
                    and box_ok[k]
                ):
                    current.commit_revoked_at = None

        return attempts

    def _release_start_legal(
        self, series: ObjectSeries, start: int, max_overshoot: float | None
    ) -> bool:
        return bool(
            series.footprint_in_target[start]
            and (max_overshoot is None or series.height_above_rim_target[start] <= max_overshoot)
        )

    def _release_precondition(
        self,
        series: ObjectSeries,
        attempt: Attempt,
        start: int,
        lookback_steps: int,
        hands: tuple[str, ...],
    ) -> bool:
        """释放前必须持过物，或者已经合法落到盒底（缓慢松手路径）。"""

        if attempt.deposited_index is not None and attempt.deposited_index <= start:
            return True
        low = max(0, start - lookback_steps)
        for hand in hands:
            if series.held[hand][low : start + 1].any():
                return True
        return False

    def _results_for(self, object_uid: str, attempts: list[Attempt]) -> list[CheckerResult]:
        dt = self.context.dt
        out: list[CheckerResult] = []
        names = ("touch", "lift_clear", "above_target", "release_in", "settled_in", "commit")
        best = {name: None for name in names}
        best_attempt: dict[str, Attempt] = {}
        for attempt in attempts:
            for name in names:
                if attempt.achieved(name) and best[name] is None:
                    best[name] = attempt.milestones.get(name)
                    best_attempt[name] = attempt
        for name in names:
            index = best[name]
            attempt = best_attempt.get(name)
            out.append(
                CheckerResult(
                    name=name,
                    passed=index is not None,
                    t_start=None if index is None else index * dt,
                    t_end=None if index is None else index * dt,
                    object_uid=object_uid,
                    hand_uid=None if attempt is None else attempt.hand_uid,
                    attempt_id=None if attempt is None else attempt.attempt_id,
                    evidence_indices=() if index is None else (int(index),),
                    reason="" if index is not None else _milestone_failure_reason(name),
                )
            )
        caged = next(
            (a.caged_index for a in attempts if a.active and a.caged_index is not None), None
        )
        out.append(
            CheckerResult(
                name="caged",
                passed=caged is not None,
                t_start=None if caged is None else caged * dt,
                object_uid=object_uid,
                evidence_indices=() if caged is None else (int(caged),),
                reason="" if caged is not None else "no_cage",
            )
        )
        return out


def _milestone_failure_reason(milestone: str) -> str:
    return {
        "touch": "no_contact",
        "lift_clear": "no_lift",
        "above_target": "transport_loss",
        "release_in": "release_miss",
        "settled_in": "unsettled",
        "commit": "no_retreat",
    }[milestone]


# ---------------------------------------------------------------------------
# 任务级 checker
# ---------------------------------------------------------------------------


def check_reach_inside(context: JudgeContext) -> CheckerResult:
    """指腹参考点进入起点盒内腔。纯诊断，不参与计分。"""

    rules = context.spec.rules
    steps = context.spec.steps(rules.number("checkers.reach_inside.hold_s"))
    record = context.record
    pad_actors = record.actor_ids_by_pad()
    inside = np.zeros(context.n_steps, dtype=bool)

    contacts = record.contacts
    if contacts.n_points:
        pads = [
            pad_actors[p]
            for hand in context.spec.task.allowed_hands
            for p in context.spec.scene.pads(hand)
            if p in pad_actors
        ]
        mask = np.isin(contacts.actor_a, pads) | np.isin(contacts.actor_b, pads)
        if mask.any():
            # 接触点是世界坐标，按当步盒位姿换算到盒局部系再判是否落在内腔里。
            points = contacts.point_w[mask].astype(np.float64)
            steps_of = contacts.step_of_point()[mask]
            origin, quat = context.source_box.pose(record)
            rotated = np.einsum(
                "nji,nj->ni", geo.quat_to_matrix(quat[steps_of]), points - origin[steps_of]
            )
            box = context.source_box
            hit = (
                (rotated[:, 0] >= box.xmin)
                & (rotated[:, 0] <= box.xmax)
                & (rotated[:, 1] >= box.ymin)
                & (rotated[:, 1] <= box.ymax)
                & (rotated[:, 2] >= box.z_floor)
                & (rotated[:, 2] <= box.z_rim)
            )
            if hit.any():
                inside[np.unique(steps_of[hit])] = True

    held = geo.sustained(inside, steps)
    index = int(np.argmax(held)) if held.any() else None
    return CheckerResult(
        name="reach_inside",
        passed=index is not None,
        t_start=None if index is None else index * context.dt,
        evidence_indices=() if index is None else (index,),
        reason="" if index is not None else "no_reach",
    )


def hand_motion_after(context: JudgeContext, hand: str, tick: int) -> int | None:
    """``tick`` 之后手指指令开始变化的物理 tick：相对 ``tick`` 时刻生效的指令，任一手指关节
    变化达到 ``motion_change_rad`` 并保持 ``motion_hold_s``。没有这条规则或没动过返回 None。"""

    rules = context.spec.rules
    arrays = context.record.arrays
    indices = context.record.meta.get("action", {}).get("hand_joint_indices", {}).get(hand)
    act_tick = arrays["act_applied_tick"].astype(np.int64)
    if "touch_before_close" not in rules.data["checkers"] or not indices or act_tick.size < 2:
        return None
    start = int(np.searchsorted(act_tick, tick, side="right")) - 1
    if start < 0:
        return None
    requested = arrays["act_requested_q"][:, list(indices)].astype(np.float64)
    moved = np.abs(requested[start:] - requested[start]).max(axis=1) >= rules.number(
        "checkers.touch_before_close.motion_change_rad"
    )
    period = float(np.median(np.diff(act_tick))) * context.dt
    hold = max(
        0,
        int(np.ceil(rules.number("checkers.touch_before_close.motion_hold_s") / max(period, 1e-9) - 1e-9)),
    )
    started = geo.sustained(moved, hold)
    return int(act_tick[start + int(np.argmax(started)) - hold]) if started.any() else None


def touch_before_close(context: JudgeContext, hand: str) -> dict[str, Any] | None:
    """先触后动：手上出现触觉读数之前，手指指令不应明显变化。

    只用策略自己看得到的量——``obs_tactile_counts`` 与手指的 ``act_requested_q``，
    不看真值接触。规则包没有这条规则、录制缺手指索引或触觉手序时返回 None。

    时序成立不等于因果：到点就合手的策略同样能通过，是否真的用了触觉要靠
    屏蔽触觉的配对集来证，这里只排除"还没摸到就开始合手"。
    """

    rules = context.spec.rules
    arrays = context.record.arrays
    indices = context.record.meta.get("action", {}).get("hand_joint_indices", {}).get(hand)
    order = [str(name) for name in context.spec.sensor.data.get("hand_order", ())]
    counts = arrays["obs_tactile_counts"]
    obs_tick = arrays["obs_capture_tick"].astype(np.int64)
    act_tick = arrays["act_applied_tick"].astype(np.int64)
    if (
        "touch_before_close" not in rules.data["checkers"]
        or not indices
        or hand not in order
        or counts.ndim < 2
        or counts.shape[1] != len(order)
        or obs_tick.size < 2
        or act_tick.size < 2
    ):
        return None

    def number(name: str) -> float:
        return rules.number(f"checkers.touch_before_close.{name}")

    def samples(seconds: float, ticks: np.ndarray) -> int:
        period = float(np.median(np.diff(ticks))) * context.dt
        return max(0, int(np.ceil(seconds / max(period, 1e-9) - 1e-9)))

    out: dict[str, Any] = {
        "status": "no_tactile_feedback",
        "touch_tick": None,
        "pre_touch_change_rad": None,
        "motion_tick": None,
    }
    hold = samples(number("tactile_hold_s"), obs_tick)
    peak = counts[:, order.index(hand)].reshape(counts.shape[0], -1).max(axis=1)
    felt = geo.sustained(peak >= number("tactile_counts"), hold)
    if not felt.any():
        return out
    touch = int(obs_tick[int(np.argmax(felt)) - hold])
    out["touch_tick"] = touch

    # 摸到时刻正在生效的那条指令是基准；之前没有指令就无从谈"先动"。
    requested = arrays["act_requested_q"][:, list(indices)].astype(np.float64)
    at_touch = int(np.searchsorted(act_tick, touch, side="right")) - 1
    if at_touch < 0:
        out["status"] = "no_motion_after_touch"
        return out
    window = requested[max(0, at_touch - samples(number("quiet_window_s"), act_tick)) : at_touch + 1]
    out["pre_touch_change_rad"] = float((window.max(axis=0) - window.min(axis=0)).max())
    out["motion_tick"] = hand_motion_after(context, hand, touch)

    if out["pre_touch_change_rad"] >= number("quiet_max_change_rad"):
        out["status"] = "motion_before_touch"
    elif out["motion_tick"] is None:
        out["status"] = "no_motion_after_touch"
    else:
        out["status"] = "touch_then_motion"
    return out


def check_exact_count(context: JudgeContext, outcome: AttemptOutcome) -> CheckerResult:
    """数量精确：交付数等于指令数，未选球没有越过出口且终局仍在起点盒。"""

    required = context.spec.task.required_objects
    committed = sorted({a.object_uid for a in outcome.attempts if a.committed})
    reasons: list[str] = []
    if len(committed) != required:
        reasons.append(f"count_{len(committed)}_vs_{required}")

    for object_uid, series in context.objects.items():
        if object_uid in committed:
            continue
        if bool((series.height_above_exit > 0.0).any()):
            reasons.append(f"unselected_left_source:{object_uid}")
        if not bool(series.inside_source[-1]):
            reasons.append(f"unselected_not_in_source:{object_uid}")

    # "每个 attempt 最多带一个离盒球"由状态机的构造保证：attempt 与 object_uid 一一绑定。
    return CheckerResult(
        name="exact_count",
        passed=not reasons,
        reason="wrong_count" if reasons else "",
        evidence_indices=(),
    )


def check_hand_sequence(context: JudgeContext, outcome: AttemptOutcome) -> CheckerResult:
    """指定手、指定顺序，且串行：下一球的 LiftClear 必须晚于上一次 Commit。"""

    sequence = context.spec.task.hand_sequence
    committed = [a for a in outcome.attempts if a.committed]
    committed.sort(key=lambda a: a.commit_index or 0)
    if len(committed) != len(sequence):
        return CheckerResult(name="hand_sequence", passed=False, reason="wrong_count")

    for attempt, expected_hand in zip(committed, sequence):
        if attempt.hand_uid != expected_hand:
            return CheckerResult(
                name="hand_sequence",
                passed=False,
                object_uid=attempt.object_uid,
                hand_uid=attempt.hand_uid,
                attempt_id=attempt.attempt_id,
                reason="wrong_hand",
            )

    for previous, following in itertools.pairwise(committed):
        if following.milestones.get("lift_clear", 0) <= (previous.commit_index or 0):
            return CheckerResult(
                name="hand_sequence",
                passed=False,
                object_uid=following.object_uid,
                attempt_id=following.attempt_id,
                reason="wrong_order",
            )

    return CheckerResult(name="hand_sequence", passed=True)


def check_force_budget(context: JudgeContext, outcome: AttemptOutcome) -> CheckerResult:
    """持物窗内 ``F_hand,o`` 从未连续超过公开的任务力预算。"""

    budget = context.spec.task.force_budget_n
    if budget is None:
        return CheckerResult(name="force_budget", passed=True, reason="not_applicable")
    steps = context.spec.steps(context.spec.rules.number("checkers.force_budget.hold_s"))

    for attempt in outcome.attempts:
        series = context.objects[attempt.object_uid]
        start = attempt.milestones.get("touch", attempt.start_index)
        end = attempt.milestones.get("release_in", context.n_steps - 1)
        window = series.robot_force_total[start : end + 1]
        if window.size == 0:
            continue
        exceeded = geo.sustained(window > budget, steps)
        if exceeded.any():
            index = start + int(np.argmax(exceeded))
            return CheckerResult(
                name="force_budget",
                passed=False,
                object_uid=attempt.object_uid,
                attempt_id=attempt.attempt_id,
                t_start=index * context.dt,
                evidence_indices=(index,),
                reason="force_budget_exceeded",
            )
    return CheckerResult(name="force_budget", passed=True)


def check_gentle_release(context: JudgeContext, outcome: AttemptOutcome) -> CheckerResult:
    """释放高度、释放速度与首次落盒冲量三项同时达标。"""

    rules = context.spec.rules
    max_height = rules.number("checkers.gentle_release.max_height_m")
    max_speed = rules.number("checkers.gentle_release.max_speed_mps")
    max_impulse = rules.number("checkers.gentle_release.max_impulse_ns")
    release_steps = context.spec.steps(rules.number("checkers.release_in.hold_s"))

    for attempt in outcome.attempts:
        if "release_in" not in attempt.milestones:
            continue
        series = context.objects[attempt.object_uid]
        start = max(0, attempt.milestones["release_in"] - release_steps)
        height = float(series.height_above_floor_target[start])
        speed = float(series.speed[start])
        impulse = first_impact_impulse(context, attempt)
        if (
            height > max_height
            or speed > max_speed
            or (impulse is not None and impulse > max_impulse)
        ):
            return CheckerResult(
                name="gentle_release",
                passed=False,
                object_uid=attempt.object_uid,
                attempt_id=attempt.attempt_id,
                t_start=start * context.dt,
                evidence_indices=(start,),
                reason="release_too_harsh",
            )
    return CheckerResult(name="gentle_release", passed=True)


def check_retain_challenge(context: JudgeContext, outcome: AttemptOutcome) -> CheckerResult:
    """脉冲后 1 s 内不失持、不借环境支撑、掌系漂移不超限。"""

    rules = context.spec.rules
    post_steps = context.spec.steps(rules.number("checkers.retain_challenge.post_window_s"))
    max_drift = rules.number("checkers.retain_challenge.max_drift_m")
    support_limit = rules.number("checkers.lift_clear.support_force_n")

    disturbance = context.record.manifest.get("disturbance", {})
    onset_tick = disturbance.get("onset_tick")
    if onset_tick is None:
        return CheckerResult(
            name="retain_challenge", passed=False, reason="no_disturbance_recorded"
        )
    onset = int(onset_tick)

    for attempt in outcome.attempts:
        if "lift_clear" not in attempt.milestones:
            continue
        hand = attempt.hand_uid or context.spec.task.allowed_hands[0]
        series = context.objects[attempt.object_uid]
        end = min(context.n_steps - 1, onset + post_steps)
        if not bool(series.held[hand][onset : end + 1].all()):
            return CheckerResult(
                name="retain_challenge",
                passed=False,
                object_uid=attempt.object_uid,
                attempt_id=attempt.attempt_id,
                reason="lost_during_impulse",
            )
        if bool((series.support_force[onset : end + 1] >= support_limit).any()):
            return CheckerResult(
                name="retain_challenge",
                passed=False,
                object_uid=attempt.object_uid,
                reason="environment_support_used",
            )
        offsets = geo.palm_frame_offset(context.record, context.spec, attempt.object_uid, hand)
        drift = np.linalg.norm(offsets[onset : end + 1] - offsets[onset], axis=1)
        if float(drift.max(initial=0.0)) > max_drift:
            return CheckerResult(
                name="retain_challenge",
                passed=False,
                object_uid=attempt.object_uid,
                reason="drift_exceeded",
            )
        return CheckerResult(name="retain_challenge", passed=True, object_uid=attempt.object_uid)
    return CheckerResult(name="retain_challenge", passed=False, reason="no_lift")


def first_impact_impulse(context: JudgeContext, attempt: Attempt) -> float | None:
    """球落进目标盒后首次接触事件的法向总冲量。没有接触事件返回 None。"""

    if "release_in" not in attempt.milestones:
        return None
    rules = context.spec.rules
    merge_gap = context.spec.steps(rules.number("contact.event_merge_gap_s"))
    window_steps = context.spec.steps(rules.number("contact.impact_window_s"))
    release_steps = context.spec.steps(rules.number("checkers.release_in.hold_s"))
    start = max(0, attempt.milestones["release_in"] - release_steps)

    record = context.record
    object_actor = record.object_actor(attempt.object_uid)
    floor_actors = context.target_box.floor_actor_ids or context.target_box.actor_ids
    if not floor_actors:
        return None
    impulse = record.contacts.impulse_by_step((object_actor,), floor_actors)
    active = impulse > 0.0
    n = context.n_steps

    # 落盒冲量要找的是**接触事件的上升沿**。缓慢松手时球早就压在盒底，release 之后
    # 读到的是静置支撑力，不是冲击；那种路径的冲量就是 0，不该被算成一次撞击。
    index = None
    for k in range(max(start, 1), n):
        if active[k] and not active[k - 1]:
            index = k
            break
    if index is None:
        return 0.0 if bool(active[min(start, n - 1) :].any()) else None

    total = 0.0
    gap = 0
    end = min(n, index + window_steps + 1)
    for k in range(index, end):
        if active[k]:
            total += float(impulse[k])
            gap = 0
        else:
            gap += 1
            if gap > merge_gap:
                break
    return total


def check_all_done(context: JudgeContext, outcome: AttemptOutcome) -> CheckerResult:
    """终局判据：交付数够、球仍在盒里、两手退出接触并保持，且验证窗内仍在执行动作。"""

    spec = context.spec
    required = spec.task.required_objects
    committed = sorted({a.object_uid for a in outcome.attempts if a.committed})
    if len(committed) < required:
        return CheckerResult(name="all_done", passed=False, reason="incomplete_delivery")

    retreat_steps = spec.steps(spec.rules.number("checkers.all_done.retreat_hold_s"))
    n = context.n_steps
    if n <= retreat_steps:
        return CheckerResult(name="all_done", passed=False, reason="insufficient_horizon")

    window = slice(n - retreat_steps - 1, n)
    residual = spec.rules.number("checkers.release_in.residual_force_n")
    for object_uid in committed:
        series = context.objects[object_uid]
        if not bool(series.inside_target[window].all()):
            return CheckerResult(
                name="all_done", passed=False, object_uid=object_uid, reason="left_target_box"
            )
        if bool((series.robot_force_total[window] >= residual).any()):
            return CheckerResult(
                name="all_done", passed=False, object_uid=object_uid, reason="no_retreat"
            )
        if bool(
            (series.speed[window] > spec.rules.number("checkers.settled_in.max_speed_mps")).any()
        ) or bool(
            (
                series.angular_speed[window]
                > spec.rules.number("checkers.settled_in.max_angular_speed_radps")
            ).any()
        ):
            return CheckerResult(
                name="all_done",
                passed=False,
                object_uid=object_uid,
                reason="unsettled_at_verification",
            )

    applied = context.record.arrays["act_applied_tick"]
    if applied.size == 0 or int(applied[-1]) < context.record.truth["tick"][window.start]:
        # 验证窗里必须仍然在下发动作：停止发指令等于提前退出，不算完成。
        return CheckerResult(
            name="all_done", passed=False, reason="policy_stopped_before_verification"
        )

    return CheckerResult(name="all_done", passed=True)


def run_task_checkers(context: JudgeContext, outcome: AttemptOutcome) -> list[CheckerResult]:
    """按任务 YAML 列出的 checker 逐条执行。没列的不跑，跑了的一定进 report。"""

    listed = set(context.spec.task.checkers)
    results: list[CheckerResult] = []
    if "reach_inside" in listed:
        results.append(check_reach_inside(context))
    if "exact_count" in listed:
        results.append(check_exact_count(context, outcome))
    if "hand_sequence" in listed:
        results.append(check_hand_sequence(context, outcome))
    if "force_budget" in listed:
        results.append(check_force_budget(context, outcome))
    if "gentle_release" in listed:
        results.append(check_gentle_release(context, outcome))
    if "retain_challenge" in listed:
        results.append(check_retain_challenge(context, outcome))
    if "all_done" in listed:
        results.append(check_all_done(context, outcome))
    return results


def milestone_vector(outcome: AttemptOutcome, object_uid: str) -> dict[str, bool]:
    """某个球在终止时刻的有效里程碑前缀。"""

    attempts = [a for a in outcome.per_object.get(object_uid, []) if a.active]
    achieved = {name: False for name in MILESTONES}
    for attempt in attempts:
        for name in MILESTONES:
            if attempt.achieved(name):
                achieved[name] = True
    return achieved
