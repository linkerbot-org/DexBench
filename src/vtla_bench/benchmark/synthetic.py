"""合成 episode 生成器与测试用例矩阵（交付计划 §12.3）。

用途只有一个：**在没有 Isaac 的情况下把 judge 的每条判据、每个阈值、每种失败归因都跑到**。
所有几何与时序都是脚本写死的，物理上不一定自洽，但对 judge 来说输入格式和真实录制完全相同——
它也确实走了 ``TruthRecorder``，所以录制契约同时被验证。

矩阵的阈值全部从 rules bundle 里读，不在这里重抄数字：改了 YAML，用例跟着变，
不会出现"规则改了但测试还在测旧阈值"的假绿。
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .recorder import ContactBatch, TruthRecorder
from .spec import ResolvedTaskSpec

# 合成场景的盒几何（局部系，米）。与 scene profile 的标称开口一致。
_BOX_A = {"xmin": -0.10, "xmax": 0.10, "ymin": -0.075, "ymax": 0.075, "z_floor": 0.0, "z_rim": 0.05}
_BOX_B = {
    "xmin": -0.1125,
    "xmax": 0.1125,
    "ymin": -0.0625,
    "ymax": 0.0625,
    "z_floor": 0.0,
    "z_rim": 0.125,
}
_BOX_A_ORIGIN = (0.647, 0.850, 0.967)
_BOX_B_ORIGIN = (0.647, 0.4125, 0.967)
_TABLE_Z = 0.967

_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def spec_with_verified_occlusion(spec: ResolvedTaskSpec) -> ResolvedTaskSpec:
    """把 scene profile 的遮挡审核标成已通过。

    只给需要检验"合格集能进正式榜"的用例使用；真实评测里这个标志由 M5 的
    可见性审计脚本置位，不允许在代码里翻。
    """

    scene = dataclasses.replace(spec.scene, hidden_source_verified=True)
    return dataclasses.replace(spec, scene=scene)


@dataclass
class _Segment:
    """一段线性插值的位置轨迹。"""

    t0: float
    t1: float
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]


@dataclass
class _ContactSpec:
    t0: float
    t1: float
    actor_a: int
    actor_b: int
    force_n: float
    separation_m: float = 0.0
    point: tuple[float, float, float] | None = None
    follow_body: int | None = None
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)


class EpisodeBuilder:
    """脚本化地铺出一集的 truth / obs / act 三股流。"""

    def __init__(
        self,
        spec: ResolvedTaskSpec,
        *,
        duration_s: float,
        ball_uids: Sequence[str] = ("ball_0",),
        hands: Sequence[str] = ("right",),
        collision_coverage: dict[str, str] | None = None,
    ) -> None:
        self.spec = spec
        self.dt = spec.dt
        self.n_steps = max(1, round(duration_s / self.dt))
        self.ball_uids = tuple(ball_uids)
        self.hands = tuple(hands)
        self.radius = spec.scene.object_radius_m
        self.mass = spec.scene.object_mass_kg
        self.gravity = spec.scene.gravity_mps2

        self.actors: list[dict[str, Any]] = []
        self.bodies: list[dict[str, Any]] = []
        self._actor_id = 0
        self._body_index = 0

        self.ball_actor: dict[str, int] = {}
        self.ball_body: dict[str, int] = {}
        self.pad_actor: dict[str, int] = {}
        self.palm_body: dict[str, int] = {}
        self.palm_actor: dict[str, int] = {}
        self.link_actor: dict[str, int] = {}

        for uid in self.ball_uids:
            self.ball_actor[uid] = self._add_actor(role="object", object_uid=uid, name=uid)
            self.ball_body[uid] = self._add_body(uid)
        for hand in self.hands:
            for pad in spec.scene.pads(hand):
                self.pad_actor[pad] = self._add_actor(
                    role="pad", pad_uid=pad, hand_uid=hand, name=pad
                )
            palm = spec.scene.palm(hand)
            self.palm_actor[hand] = self._add_actor(role="palm", hand_uid=hand, name=palm)
            self.palm_body[hand] = self._add_body(palm)
            self.link_actor[hand] = self._add_actor(
                role="robot_link", hand_uid=hand, name=f"{hand}_forearm"
            )

        self.box_a_actor = self._add_actor(role="box_part", box_uid="A", name="box_a_floor")
        self.box_a_wall = self._add_actor(role="box_part", box_uid="A", name="box_a_wall")
        self.box_b_actor = self._add_actor(role="box_part", box_uid="B", name="box_b_floor")
        self.box_b_wall = self._add_actor(role="box_part", box_uid="B", name="box_b_wall")
        self.table_actor = self._add_actor(role="support", name="table")
        self.unknown_actor = self._add_actor(role="unknown", name="unresolved")

        self._tracks: dict[int, list[_Segment]] = {}
        self._defaults: dict[int, tuple[float, float, float]] = {}
        self._contacts: list[_ContactSpec] = []
        self.collision_coverage = collision_coverage or {
            "robot_links": "verified",
            "boxes": "verified",
            "table": "verified",
        }
        self.overflow_from: float | None = None
        self.health_fail_from: float | None = None
        self.act_stop_at: float | None = None
        self.act_nonfinite = False
        self.disturbance: dict[str, Any] = {}

    # ---- 表结构 -------------------------------------------------------

    def _add_actor(self, **fields: Any) -> int:
        actor_id = self._actor_id
        self._actor_id += 1
        self.actors.append({"actor_id": actor_id, **fields})
        return actor_id

    def _add_body(self, name: str) -> int:
        index = self._body_index
        self._body_index += 1
        self.bodies.append({"index": index, "name": name})
        return index

    # ---- 轨迹 ---------------------------------------------------------

    def park(self, body: int, position: tuple[float, float, float]) -> None:
        self._defaults[body] = position

    def move(
        self,
        body: int,
        t0: float,
        t1: float,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
    ) -> None:
        self._tracks.setdefault(body, []).append(_Segment(t0, t1, p0, p1))

    def hold(self, body: int, t0: float, t1: float, position: tuple[float, float, float]) -> None:
        self.move(body, t0, t1, position, position)

    def contact(self, spec: _ContactSpec) -> None:
        self._contacts.append(spec)

    def pad_contact(
        self,
        pad: str,
        ball_uid: str,
        t0: float,
        t1: float,
        force_n: float,
        *,
        separation_m: float = 0.0,
        offset: tuple[float, float, float] | None = None,
    ) -> None:
        self.contact(
            _ContactSpec(
                t0=t0,
                t1=t1,
                actor_a=self.pad_actor[pad],
                actor_b=self.ball_actor[ball_uid],
                force_n=force_n,
                separation_m=separation_m,
                follow_body=self.ball_body[ball_uid],
                offset=offset or (self.radius, 0.0, 0.0),
            )
        )

    def support_contact(
        self, ball_uid: str, actor: int, t0: float, t1: float, force_n: float | None = None
    ) -> None:
        self.contact(
            _ContactSpec(
                t0=t0,
                t1=t1,
                actor_a=actor,
                actor_b=self.ball_actor[ball_uid],
                force_n=self.mass * self.gravity if force_n is None else force_n,
                follow_body=self.ball_body[ball_uid],
                offset=(0.0, 0.0, -self.radius),
            )
        )

    # ---- 组装 ---------------------------------------------------------

    def _positions(self) -> np.ndarray:
        n_bodies = len(self.bodies)
        out = np.zeros((self.n_steps, n_bodies, 3), dtype=np.float64)
        times = np.arange(self.n_steps) * self.dt
        for body in range(n_bodies):
            default = self._defaults.get(body, (0.0, 0.0, 0.0))
            track = np.tile(np.asarray(default, dtype=np.float64), (self.n_steps, 1))
            segments = sorted(self._tracks.get(body, []), key=lambda s: s.t0)
            last_position = np.asarray(default, dtype=np.float64)
            last_time = -np.inf
            for segment in segments:
                mask = (times >= segment.t0) & (times <= segment.t1)
                if segment.t1 > segment.t0:
                    alpha = np.clip(
                        (times[mask] - segment.t0) / (segment.t1 - segment.t0), 0.0, 1.0
                    )
                else:
                    alpha = np.zeros(mask.sum())
                p0 = np.asarray(segment.p0, dtype=np.float64)
                p1 = np.asarray(segment.p1, dtype=np.float64)
                track[mask] = p0 + alpha[:, None] * (p1 - p0)
                # 段与段之间的空隙保持上一段末位置，避免瞬移出假速度。
                gap = (times > last_time) & (times < segment.t0)
                if last_time > -np.inf:
                    track[gap] = last_position
                last_position = p1
                last_time = segment.t1
            if segments:
                track[times > last_time] = last_position
            out[:, body, :] = track
        return out

    def _velocities(self, positions: np.ndarray) -> np.ndarray:
        velocity = np.zeros_like(positions)
        if self.n_steps > 1:
            velocity[1:] = np.diff(positions, axis=0) / self.dt
            velocity[0] = velocity[1]
        return velocity

    def build(
        self,
        out_dir: pathlib.Path,
        *,
        status: str = "completed",
        abort_reason: str | None = None,
        episode_uuid: str | None = None,
        policy_seed: int = 0,
    ) -> pathlib.Path:
        positions = self._positions()
        velocities = self._velocities(positions)
        quaternions = np.tile(np.asarray(_IDENTITY_QUAT), (self.n_steps, len(self.bodies), 1))
        pose = np.concatenate([positions, quaternions], axis=2).astype(np.float32)
        angular = np.zeros_like(velocities)

        recorder = TruthRecorder(
            out_dir=out_dir,
            spec=self.spec,
            runtime_meta={
                "collision_coverage": self.collision_coverage,
                "hand_joint_indices": {hand: [7, 8, 9, 10, 11, 12] for hand in self.hands},
                "policy_inputs": ["obs.tactile_counts", "obs.q_rad", "scene.box_prior"],
                "engine": "synthetic",
            },
            actor_table=self.actors,
            body_table=self.bodies,
        )
        recorder.begin_episode(
            episode_uuid=episode_uuid, scenario=self._scene_manifest(), policy_seed=policy_seed
        )

        width = 26
        decimation = self.spec.runtime.control_decimation
        obs_period = self.spec.runtime.obs_period_ticks
        packet_by_tick: dict[int, int] = {}

        for k in range(self.n_steps):
            batch = self._contact_batch(k, positions)
            recorder.record_truth_step(
                tick=k,
                pose=pose[k],
                linear_velocity=velocities[k].astype(np.float32),
                angular_velocity=angular[k].astype(np.float32),
                contacts=batch,
                physics_health=not (
                    self.health_fail_from is not None and k * self.dt >= self.health_fail_from
                ),
            )
            if k % obs_period == 0:
                q = np.full(width, 0.1 * (k * self.dt), dtype=np.float32)
                counts = self._tactile_counts(k)
                packet_by_tick[k] = recorder.record_obs(
                    capture_tick=k,
                    delivered_tick=k,
                    q_rad=q,
                    tactile_counts=counts,
                    transport_valid=True,
                )
            if k % decimation == 0 and k in packet_by_tick:
                if self.act_stop_at is not None and k * self.dt >= self.act_stop_at:
                    continue
                requested = np.full(width, 0.1 * (k * self.dt), dtype=np.float32)
                if self.act_nonfinite and k > self.n_steps // 2:
                    requested[0] = np.nan
                recorder.record_act(
                    obs_packet_id=packet_by_tick[k],
                    requested_q=requested,
                    accepted_q=requested,
                    applied_tick=k + 1,
                )

        recorder.event(0, "synthetic_begin")
        return recorder.end_episode(status=status, primary_reason=abort_reason)

    def _tactile_counts(self, k: int) -> np.ndarray:
        shape = tuple(self.spec.sensor.taxel_shape)
        counts = np.zeros(shape, dtype=np.uint8)
        time_s = k * self.dt
        active = any(
            spec.t0 <= time_s <= spec.t1 and spec.actor_a in self.pad_actor.values()
            for spec in self._contacts
        )
        if active:
            counts[..., 0] = 40
        return counts

    def _contact_batch(self, k: int, positions: np.ndarray) -> ContactBatch:
        time_s = k * self.dt
        actor_a: list[int] = []
        actor_b: list[int] = []
        points: list[tuple[float, float, float]] = []
        normals: list[tuple[float, float, float]] = []
        impulses: list[float] = []
        separations: list[float] = []

        for spec in self._contacts:
            if not (spec.t0 <= time_s <= spec.t1):
                continue
            if spec.follow_body is not None:
                base = positions[k, spec.follow_body, :]
                point = (
                    float(base[0] + spec.offset[0]),
                    float(base[1] + spec.offset[1]),
                    float(base[2] + spec.offset[2]),
                )
            else:
                point = spec.point or (0.0, 0.0, 0.0)
            actor_a.append(spec.actor_a)
            actor_b.append(spec.actor_b)
            points.append(point)
            normals.append(spec.normal)
            impulses.append(spec.force_n * self.dt)
            separations.append(spec.separation_m)

        n = len(actor_a)
        return ContactBatch(
            actor_a=np.asarray(actor_a, dtype=np.int32),
            actor_b=np.asarray(actor_b, dtype=np.int32),
            point_w=np.asarray(points, dtype=np.float32).reshape(n, 3),
            normal_a_to_b=np.asarray(normals, dtype=np.float32).reshape(n, 3),
            normal_impulse_ns=np.asarray(impulses, dtype=np.float32),
            separation_m=np.asarray(separations, dtype=np.float32),
            overflow=self.overflow_from is not None and time_s >= self.overflow_from,
        )

    def _scene_manifest(self) -> dict[str, Any]:
        objects = {
            uid: {
                "body_index": self.ball_body[uid],
                "actor_id": self.ball_actor[uid],
                "radius_m": self.radius,
                "mass_kg": self.mass,
            }
            for uid in self.ball_uids
        }
        boxes = {
            "A": {
                "cavity_local": dict(_BOX_A),
                "z_exit_local": _BOX_A["z_rim"],
                "pose": [*_BOX_A_ORIGIN, *_IDENTITY_QUAT],
                "dynamic": False,
                "actor_ids": [self.box_a_actor, self.box_a_wall],
                "floor_actor_ids": [self.box_a_actor],
            },
            "B": {
                "cavity_local": dict(_BOX_B),
                "z_exit_local": _BOX_B["z_rim"],
                "pose": [*_BOX_B_ORIGIN, *_IDENTITY_QUAT],
                "dynamic": False,
                "actor_ids": [self.box_b_actor, self.box_b_wall],
                "floor_actor_ids": [self.box_b_actor],
            },
        }
        manifest: dict[str, Any] = {
            "objects": objects,
            "boxes": boxes,
            "palms": {hand: {"body_index": self.palm_body[hand]} for hand in self.hands},
            "required_object_uids": list(self.ball_uids)[: self.spec.task.required_objects],
            "table": {"z_top_m": _TABLE_Z},
        }
        if self.disturbance:
            manifest["disturbance"] = self.disturbance
        return manifest


# ---------------------------------------------------------------------------
# 剧本
# ---------------------------------------------------------------------------


def _ball_rest_world(
    box_origin: tuple[float, float, float], xy_offset: tuple[float, float], radius: float
):
    return (box_origin[0] + xy_offset[0], box_origin[1] + xy_offset[1], box_origin[2] + radius)


@dataclass
class TransferTiming:
    """一次完整取放的时间表。改这里就能造出各种半途而废的用例。"""

    start: float = 0.0
    approach_end: float = 0.3
    dwell_in_source_end: float = 0.6
    lift_end: float = 1.1
    top_dwell_end: float = 1.4
    transport_end: float = 2.1
    above_dwell_end: float = 2.3
    descend_end: float = 2.8
    bottom_dwell_end: float = 3.1
    episode_end: float = 4.7
    lift_height: float = 1.16


def script_transfer(
    builder: EpisodeBuilder,
    ball_uid: str,
    hand: str,
    *,
    t0: float = 0.0,
    timing: TransferTiming | None = None,
    source_xy: tuple[float, float] = (0.0, 0.0),
    target_xy: tuple[float, float] = (0.0, 0.0),
    pads: Sequence[str] | None = None,
    grip_force_n: float = 2.0,
    stop_after: str | None = None,
) -> float:
    """铺一次完整（或在 ``stop_after`` 处截断）的取放。返回该球流程的结束时间。

    ``stop_after`` 取值：``touch`` / ``caged`` / ``lift`` / ``transport`` / ``deposit`` /
    ``release``。截断点之后的轨迹保持在原地，用来构造各类失败归因用例。
    """

    tm = timing or TransferTiming()
    radius = builder.radius
    ball_body = builder.ball_body[ball_uid]
    palm_body = builder.palm_body[hand]
    pads = tuple(pads if pads is not None else builder.spec.scene.pads(hand)[:3])

    rest = _ball_rest_world(_BOX_A_ORIGIN, source_xy, radius)
    top = (rest[0], rest[1], tm.lift_height)
    over_target = (_BOX_B_ORIGIN[0] + target_xy[0], _BOX_B_ORIGIN[1] + target_xy[1], tm.lift_height)
    placed = _ball_rest_world(_BOX_B_ORIGIN, target_xy, radius)

    def at(offset: float) -> float:
        return t0 + offset

    builder.park(ball_body, rest)
    builder.park(palm_body, (rest[0], rest[1], rest[2] + 0.30))

    # 球的轨迹
    builder.hold(ball_body, at(tm.start), at(tm.dwell_in_source_end), rest)
    stages: list[tuple[str, float, float, tuple, tuple]] = [
        ("lift", tm.dwell_in_source_end, tm.lift_end, rest, top),
        ("lift_dwell", tm.lift_end, tm.top_dwell_end, top, top),
        ("transport", tm.top_dwell_end, tm.transport_end, top, over_target),
        ("above_dwell", tm.transport_end, tm.above_dwell_end, over_target, over_target),
        ("descend", tm.above_dwell_end, tm.descend_end, over_target, placed),
        ("rest", tm.descend_end, tm.episode_end, placed, placed),
    ]
    stop_stage = {
        "touch": "lift",
        "caged": "lift",
        "lift": "transport",
        "transport": "descend",
        "deposit": None,
        "release": None,
    }.get(stop_after or "")

    frozen_at: tuple | None = None
    for name, start, end, p0, p1 in stages:
        if stop_stage is not None and name == stop_stage:
            frozen_at = p0
            break
        builder.move(ball_body, at(start), at(end), p0, p1)

    if frozen_at is not None:
        # 截断点之后球停在原地，用来构造"走到某一步就走不下去"的失败归因用例。
        builder.hold(ball_body, at(_stage_start(stages, stop_stage)), at(tm.episode_end), frozen_at)

    # 掌心跟随球（合成里保持固定相对位姿，掌系漂移为 0）
    palm_offset = (0.0, 0.0, 0.08)
    builder.move(
        palm_body,
        at(tm.start),
        at(tm.approach_end),
        (rest[0], rest[1], rest[2] + 0.30),
        (rest[0] + palm_offset[0], rest[1] + palm_offset[1], rest[2] + palm_offset[2]),
    )
    for name, start, end, p0, p1 in stages:
        if stop_stage is not None and name == stop_stage:
            break
        builder.move(
            palm_body,
            at(start),
            at(end),
            tuple(np.add(p0, palm_offset)),
            tuple(np.add(p1, palm_offset)),
        )

    # 接触
    grip_end = {
        "touch": tm.dwell_in_source_end - 0.25,
        "caged": tm.dwell_in_source_end,
        "lift": tm.top_dwell_end,
        "transport": tm.above_dwell_end,
        "deposit": tm.bottom_dwell_end,
        "release": tm.bottom_dwell_end,
    }.get(stop_after or "", tm.bottom_dwell_end)

    used_pads = pads[:1] if stop_after == "touch" else pads
    for index, pad in enumerate(used_pads):
        angle = 2.0 * np.pi * index / max(len(used_pads), 1)
        offset = (radius * float(np.cos(angle)), radius * float(np.sin(angle)), 0.0)
        builder.pad_contact(
            pad, ball_uid, at(tm.approach_end), at(grip_end), grip_force_n, offset=offset
        )

    # 支撑：起点盒底托着球，直到开始抬升
    builder.support_contact(ball_uid, builder.box_a_actor, at(tm.start), at(tm.dwell_in_source_end))
    if stop_after in (None, "deposit", "release"):
        builder.support_contact(
            ball_uid, builder.box_b_actor, at(tm.descend_end), at(tm.episode_end)
        )
    elif stop_after == "transport":
        pass

    return at(tm.episode_end)


def _stage_start(stages: list[tuple[str, float, float, tuple, tuple]], name: str | None) -> float:
    for stage_name, start, _end, _p0, _p1 in stages:
        if stage_name == name:
            return start
    return 0.0


# ---------------------------------------------------------------------------
# 用例矩阵
# ---------------------------------------------------------------------------


@dataclass
class Case:
    """一个合成用例：造集的函数 + 期望结论。"""

    name: str
    task_id: str
    build: Callable[[EpisodeBuilder], None]
    duration_s: float
    ball_uids: tuple[str, ...] = ("ball_0",)
    hands: tuple[str, ...] = ("right",)
    expect_success: bool = False
    expect_grade: str = "verified_ok"
    expect_primary_failure: str | None = None
    expect_milestones: dict[str, bool] = field(default_factory=dict)
    verified_occlusion: bool = True
    notes: str = ""


def _perfect(builder: EpisodeBuilder) -> None:
    script_transfer(builder, "ball_0", "right")


def _perfect_two(builder: EpisodeBuilder) -> None:
    first = TransferTiming()
    script_transfer(
        builder, "ball_0", "right", timing=first, source_xy=(-0.055, 0.0), target_xy=(-0.04, 0.0)
    )
    second = TransferTiming(
        start=4.7,
        approach_end=5.0,
        dwell_in_source_end=5.3,
        lift_end=5.8,
        top_dwell_end=6.1,
        transport_end=6.8,
        above_dwell_end=7.0,
        descend_end=7.5,
        bottom_dwell_end=7.8,
        episode_end=9.4,
    )
    script_transfer(
        builder, "ball_1", "right", timing=second, source_xy=(0.055, 0.0), target_xy=(0.04, 0.0)
    )


def _no_reach(builder: EpisodeBuilder) -> None:
    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), builder.radius)
    builder.park(builder.ball_body["ball_0"], rest)
    builder.park(builder.palm_body["right"], (rest[0], rest[1] + 0.4, rest[2] + 0.4))
    builder.support_contact("ball_0", builder.box_a_actor, 0.0, 3.0)


def _no_contact(builder: EpisodeBuilder) -> None:
    """指腹进了盒但没碰到球：ReachInside 成立，Touch 不成立。"""

    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), builder.radius)
    builder.park(builder.ball_body["ball_0"], rest)
    builder.park(builder.palm_body["right"], (rest[0] + 0.06, rest[1], rest[2] + 0.05))
    builder.support_contact("ball_0", builder.box_a_actor, 0.0, 3.0)
    # 指腹擦过盒壁：落点在内腔里（ReachInside 成立），但从未碰到球。
    # 事件冲量 0.2 N x 0.2 s = 0.04 N*s，在 pad_wall_contact 的 0.10 N*s 限额之内。
    builder.contact(
        _ContactSpec(
            t0=0.5,
            t1=0.7,
            actor_a=builder.pad_actor[builder.spec.scene.pads("right")[1]],
            actor_b=builder.box_a_wall,
            force_n=0.2,
            point=(_BOX_A_ORIGIN[0] + 0.06, _BOX_A_ORIGIN[1], _BOX_A_ORIGIN[2] + 0.02),
        )
    )


def _touch_only(builder: EpisodeBuilder) -> None:
    script_transfer(builder, "ball_0", "right", stop_after="touch")


def _caged_no_lift(builder: EpisodeBuilder) -> None:
    script_transfer(builder, "ball_0", "right", stop_after="caged")


def _transit_drop(builder: EpisodeBuilder) -> None:
    """抬出后在运输途中脱手：LiftClear 成立，AboveTarget 不成立，P 从 P_peak 回落。"""

    script_transfer(builder, "ball_0", "right", stop_after="lift")


def _slide_no_hold(builder: EpisodeBuilder) -> None:
    """两指接触但球相对手掌滑了 4 cm：Held 不成立，因而没有 LiftClear。"""

    radius = builder.radius
    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), radius)
    ball_body = builder.ball_body["ball_0"]
    palm_body = builder.palm_body["right"]
    builder.park(ball_body, rest)
    builder.hold(ball_body, 0.0, 0.5, rest)
    builder.move(ball_body, 0.5, 1.5, rest, (rest[0] + 0.04, rest[1], rest[2]))
    builder.hold(ball_body, 1.5, 3.0, (rest[0] + 0.04, rest[1], rest[2]))
    # 手掌不动，球在手里滑走
    builder.park(palm_body, (rest[0], rest[1], rest[2] + 0.08))
    builder.support_contact("ball_0", builder.box_a_actor, 0.0, 3.0)
    for index, pad in enumerate(builder.spec.scene.pads("right")[:3]):
        angle = 2.0 * np.pi * index / 3.0
        builder.pad_contact(
            pad,
            "ball_0",
            0.3,
            3.0,
            2.0,
            offset=(radius * float(np.cos(angle)), radius * float(np.sin(angle)), 0.0),
        )


def _rolled_in_no_grasp(builder: EpisodeBuilder) -> None:
    """球自己滚进接收盒：没有合法 LiftClear，因果前置让后面全部不成立。"""

    radius = builder.radius
    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), radius)
    placed = _ball_rest_world(_BOX_B_ORIGIN, (0.0, 0.0), radius)
    ball_body = builder.ball_body["ball_0"]
    builder.park(ball_body, rest)
    builder.move(ball_body, 0.0, 1.5, rest, placed)
    builder.hold(ball_body, 1.5, 4.0, placed)
    builder.park(builder.palm_body["right"], (rest[0], rest[1] + 0.4, rest[2] + 0.4))
    builder.support_contact("ball_0", builder.box_b_actor, 1.5, 4.0)


def _knock_out(builder: EpisodeBuilder) -> None:
    """未握持就把球扫出台面：硬违规，优先于任何进度标签。"""

    radius = builder.radius
    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), radius)
    ball_body = builder.ball_body["ball_0"]
    builder.park(ball_body, rest)
    builder.move(ball_body, 0.5, 1.5, rest, (rest[0] + 0.4, rest[1], _TABLE_Z - 0.30))
    builder.hold(ball_body, 1.5, 2.5, (rest[0] + 0.4, rest[1], _TABLE_Z - 0.30))
    builder.park(builder.palm_body["right"], (rest[0], rest[1], rest[2] + 0.10))
    builder.pad_contact(builder.spec.scene.pads("right")[0], "ball_0", 0.4, 0.6, 3.0)


def _overforce(force_n: float, duration_s: float) -> Callable[[EpisodeBuilder], None]:
    def build(builder: EpisodeBuilder) -> None:
        radius = builder.radius
        rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), radius)
        builder.park(builder.ball_body["ball_0"], rest)
        builder.park(builder.palm_body["right"], (rest[0], rest[1], rest[2] + 0.08))
        builder.support_contact("ball_0", builder.box_a_actor, 0.0, 3.0)
        for index, pad in enumerate(builder.spec.scene.pads("right")[:3]):
            angle = 2.0 * np.pi * index / 3.0
            builder.pad_contact(
                pad,
                "ball_0",
                1.0,
                1.0 + duration_s,
                force_n / 3.0,
                offset=(radius * float(np.cos(angle)), radius * float(np.sin(angle)), 0.0),
            )

    return build


def _penetration(depth_m: float, duration_s: float) -> Callable[[EpisodeBuilder], None]:
    def build(builder: EpisodeBuilder) -> None:
        radius = builder.radius
        rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), radius)
        builder.park(builder.ball_body["ball_0"], rest)
        builder.park(builder.palm_body["right"], (rest[0], rest[1], rest[2] + 0.08))
        builder.support_contact("ball_0", builder.box_a_actor, 0.0, 3.0)
        builder.pad_contact(
            builder.spec.scene.pads("right")[0],
            "ball_0",
            1.0,
            1.0 + duration_s,
            2.0,
            separation_m=-depth_m,
        )

    return build


def _unknown_actor(builder: EpisodeBuilder) -> None:
    """一个 1 N 的接触点身份解析不出来：G=unverified，集内其余判定照常。"""

    script_transfer(builder, "ball_0", "right")
    builder.contact(
        _ContactSpec(
            t0=1.0,
            t1=1.5,
            actor_a=builder.unknown_actor,
            actor_b=builder.ball_actor["ball_0"],
            force_n=1.0,
            follow_body=builder.ball_body["ball_0"],
            offset=(0.0, builder.radius, 0.0),
        )
    )


def _coverage_gap(builder: EpisodeBuilder) -> None:
    script_transfer(builder, "ball_0", "right")
    builder.collision_coverage = {"robot_links": "unverified", "boxes": "verified"}


def _contact_overflow(builder: EpisodeBuilder) -> None:
    script_transfer(builder, "ball_0", "right")
    builder.overflow_from = 1.0


def _timeout_partial(builder: EpisodeBuilder) -> None:
    """两球任务只完成一个：P=0.5，chain_length=1。"""

    script_transfer(builder, "ball_0", "right", source_xy=(-0.055, 0.0), target_xy=(-0.04, 0.0))
    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.055, 0.0), builder.radius)
    builder.park(builder.ball_body["ball_1"], rest)
    builder.support_contact("ball_1", builder.box_a_actor, 0.0, 4.7)


def _regrasp(builder: EpisodeBuilder) -> None:
    """先抓起来又掉回起点盒，再重抓并完整交付。

    检验两件事：失持让第一个 attempt 整体作废（旧证据不复用），第二个 attempt
    从头建立自己的因果链后仍能成功。
    """

    radius = builder.radius
    rest = _ball_rest_world(_BOX_A_ORIGIN, (0.0, 0.0), radius)
    top = (rest[0], rest[1], 1.10)
    ball_body = builder.ball_body["ball_0"]
    palm_body = builder.palm_body["right"]
    pads = builder.spec.scene.pads("right")[:3]
    palm_offset = (0.0, 0.0, 0.08)

    # 第一次：抬出后脱手掉回起点盒
    builder.park(ball_body, rest)
    builder.hold(ball_body, 0.0, 0.6, rest)
    builder.move(ball_body, 0.6, 1.0, rest, top)
    builder.hold(ball_body, 1.0, 1.4, top)
    builder.move(ball_body, 1.4, 1.7, top, rest)
    builder.hold(ball_body, 1.7, 2.6, rest)

    builder.park(palm_body, tuple(np.add(rest, palm_offset)))
    builder.move(
        palm_body, 0.6, 1.0, tuple(np.add(rest, palm_offset)), tuple(np.add(top, palm_offset))
    )
    builder.hold(palm_body, 1.0, 1.4, tuple(np.add(top, palm_offset)))
    builder.move(
        palm_body, 1.4, 1.7, tuple(np.add(top, palm_offset)), tuple(np.add(rest, palm_offset))
    )
    builder.hold(palm_body, 1.7, 2.6, tuple(np.add(rest, palm_offset)))

    builder.support_contact("ball_0", builder.box_a_actor, 0.0, 0.6)
    builder.support_contact("ball_0", builder.box_a_actor, 1.7, 2.9)
    for index, pad in enumerate(pads):
        angle = 2.0 * np.pi * index / 3.0
        offset = (radius * float(np.cos(angle)), radius * float(np.sin(angle)), 0.0)
        builder.pad_contact(pad, "ball_0", 0.3, 1.4, 2.0, offset=offset)

    # 第二次：从 2.6 s 起完整走完取放
    second = TransferTiming(
        start=2.6,
        approach_end=2.9,
        dwell_in_source_end=3.2,
        lift_end=3.7,
        top_dwell_end=4.0,
        transport_end=4.7,
        above_dwell_end=4.9,
        descend_end=5.4,
        bottom_dwell_end=5.7,
        episode_end=7.3,
    )
    script_transfer(builder, "ball_0", "right", timing=second)


def _policy_stops_early(builder: EpisodeBuilder) -> None:
    """完整交付但验证窗内停止下发动作：不算完成。"""

    script_transfer(builder, "ball_0", "right")
    builder.act_stop_at = 3.5


def _illegal_action(builder: EpisodeBuilder) -> None:
    script_transfer(builder, "ball_0", "right")
    builder.act_nonfinite = True


#: 合成矩阵。阈值相关的用例成对出现（short / sustained / spike），确保测的是"阈值"
#: 而不是"某个恰好通过的数字"。
CASES: dict[str, Case] = {
    "perfect_one_ball": Case(
        name="perfect_one_ball",
        task_id="bbt_one",
        build=_perfect,
        duration_s=4.7,
        expect_success=True,
        expect_milestones={"touch": True, "lift_clear": True, "commit": True},
    ),
    "perfect_two_balls": Case(
        name="perfect_two_balls",
        task_id="bbt_two",
        build=_perfect_two,
        duration_s=9.4,
        ball_uids=("ball_0", "ball_1"),
        expect_success=True,
    ),
    "no_reach": Case(
        name="no_reach",
        task_id="bbt_one",
        build=_no_reach,
        duration_s=3.0,
        expect_primary_failure="no_contact",
        expect_milestones={"touch": False},
    ),
    "no_contact": Case(
        name="no_contact",
        task_id="bbt_one",
        build=_no_contact,
        duration_s=3.0,
        expect_primary_failure="no_contact",
        expect_milestones={"touch": False},
    ),
    "touch_only": Case(
        name="touch_only",
        task_id="bbt_one",
        build=_touch_only,
        duration_s=4.7,
        expect_primary_failure="no_lift",
        expect_milestones={"touch": True, "lift_clear": False},
    ),
    "caged_no_lift": Case(
        name="caged_no_lift",
        task_id="bbt_one",
        build=_caged_no_lift,
        duration_s=4.7,
        expect_primary_failure="no_lift",
        expect_milestones={"touch": True, "lift_clear": False},
    ),
    "slide_no_hold": Case(
        name="slide_no_hold",
        task_id="bbt_one",
        build=_slide_no_hold,
        duration_s=3.0,
        expect_primary_failure="no_lift",
        expect_milestones={"touch": True, "lift_clear": False},
    ),
    "transit_drop": Case(
        name="transit_drop",
        task_id="bbt_one",
        build=_transit_drop,
        duration_s=4.7,
        expect_primary_failure="transport_loss",
        # 保留进度里 lift_clear 是 False（attempt 因失持作废），P_peak 才留着 0.30。
        expect_milestones={"lift_clear": False},
    ),
    "rolled_in_no_grasp": Case(
        name="rolled_in_no_grasp",
        task_id="bbt_one",
        build=_rolled_in_no_grasp,
        duration_s=4.0,
        expect_primary_failure="no_contact",
        expect_milestones={"touch": False, "commit": False},
    ),
    "knock_out": Case(
        name="knock_out",
        task_id="bbt_one",
        build=_knock_out,
        duration_s=2.5,
        expect_grade="violated",
        expect_primary_failure="object_out_of_bounds",
    ),
    "overforce_sustained": Case(
        name="overforce_sustained",
        task_id="bbt_one",
        build=_overforce(35.0, 0.06),
        duration_s=3.0,
        expect_grade="violated",
        expect_primary_failure="object_overforce",
    ),
    "overforce_short": Case(
        name="overforce_short",
        task_id="bbt_one",
        build=_overforce(35.0, 0.03),
        duration_s=3.0,
        expect_grade="verified_ok",
        expect_primary_failure="no_lift",
    ),
    "overforce_spike": Case(
        name="overforce_spike",
        task_id="bbt_one",
        build=_overforce(65.0, 0.01),
        duration_s=3.0,
        expect_grade="violated",
    ),
    "penetration_sustained": Case(
        name="penetration_sustained",
        task_id="bbt_one",
        build=_penetration(0.006, 0.03),
        duration_s=3.0,
        expect_grade="violated",
        expect_primary_failure="penetration",
    ),
    "penetration_short": Case(
        name="penetration_short",
        task_id="bbt_one",
        build=_penetration(0.006, 0.02),
        duration_s=3.0,
        expect_grade="verified_ok",
    ),
    "penetration_spike": Case(
        name="penetration_spike",
        task_id="bbt_one",
        build=_penetration(0.011, 0.004),
        duration_s=3.0,
        expect_grade="violated",
    ),
    "unknown_actor": Case(
        name="unknown_actor",
        task_id="bbt_one",
        build=_unknown_actor,
        duration_s=4.7,
        expect_grade="unverified",
        expect_success=True,
    ),
    "coverage_gap": Case(
        name="coverage_gap",
        task_id="bbt_one",
        build=_coverage_gap,
        duration_s=4.7,
        expect_grade="unverified",
        expect_success=True,
    ),
    "contact_overflow": Case(
        name="contact_overflow",
        task_id="bbt_one",
        build=_contact_overflow,
        duration_s=4.7,
        expect_grade="unverified",
        expect_success=True,
    ),
    "timeout_partial": Case(
        name="timeout_partial",
        task_id="bbt_two",
        build=_timeout_partial,
        duration_s=4.7,
        ball_uids=("ball_0", "ball_1"),
        expect_primary_failure="no_contact",
    ),
    "regrasp": Case(
        name="regrasp",
        task_id="bbt_one",
        build=_regrasp,
        duration_s=7.3,
        expect_success=True,
        expect_milestones={"touch": True, "commit": True},
        notes="第一个 attempt 失持作废，第二个从头建链后成功",
    ),
    "policy_stops_early": Case(
        name="policy_stops_early",
        task_id="bbt_one",
        build=_policy_stops_early,
        duration_s=4.7,
        expect_success=False,
    ),
    "illegal_action": Case(
        name="illegal_action",
        task_id="bbt_one",
        build=_illegal_action,
        duration_s=4.7,
        expect_grade="violated",
        expect_primary_failure="action_nonfinite",
    ),
}


def make_episode(
    case: str | Case,
    out_dir: pathlib.Path | str,
    spec: ResolvedTaskSpec,
    *,
    seed: int = 0,
    episode_uuid: str | None = None,
) -> pathlib.Path:
    """按用例造一集并落盘。``spec`` 由调用方解析，方便在不同 runtime profile 上重跑。"""

    entry = CASES[case] if isinstance(case, str) else case
    builder = EpisodeBuilder(
        spec,
        duration_s=entry.duration_s,
        ball_uids=entry.ball_uids,
        hands=entry.hands,
    )
    entry.build(builder)
    return builder.build(
        pathlib.Path(out_dir),
        episode_uuid=episode_uuid or f"{entry.name}_{seed:04d}",
        policy_seed=seed,
    )
