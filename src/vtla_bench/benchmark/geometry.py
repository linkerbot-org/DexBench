"""几何与接触状态的纯函数层。

三件事：容器判据（在随盒移动的局部系里算）、接触滞回（把噪声抖动挡在状态机之外）、
持物判定（只看掌系相对位移，不写死抓型）。

judge 不依赖 pxr：盒的内腔边界与出口平面由录制端算好写进 ``scene_manifest.json``，
这里只做坐标变换和比较。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """wxyz 四元数 -> 旋转矩阵。输入 ``[N,4]``，输出 ``[N,3,3]``。"""

    q = np.asarray(quat, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    w, x, y, z = (q / norm).T
    out = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[:, 0, 1] = 2.0 * (x * y - w * z)
    out[:, 0, 2] = 2.0 * (x * z + w * y)
    out[:, 1, 0] = 2.0 * (x * y + w * z)
    out[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[:, 1, 2] = 2.0 * (y * z - w * x)
    out[:, 2, 0] = 2.0 * (x * z - w * y)
    out[:, 2, 1] = 2.0 * (y * z + w * x)
    out[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def world_to_local(points: np.ndarray, origin: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """世界系点 -> 以 ``origin``/``quat`` 定义的局部系。全部按逐帧位姿算。"""

    rotation = quat_to_matrix(quat)
    delta = np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return np.einsum("nji,nj->ni", rotation, delta)


def tilt_deg(quat: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """局部 +z 相对参考姿态 +z 的夹角，度。盒翻倒判据用它。"""

    rotation = quat_to_matrix(quat)
    axis = rotation[:, :, 2]
    if reference is None:
        ref = np.array([0.0, 0.0, 1.0])
    else:
        ref = quat_to_matrix(reference)[0, :, 2]
    cosine = np.clip(axis @ ref, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def sustained(mask: np.ndarray, steps: int) -> np.ndarray:
    """持续谓词 ``D_tau``：最近 ``steps`` 个完整区间都成立才算数。

    ``steps=0`` 退化成"当步成立"。窗口没填满的开头一律 False——证据不足不是成立。
    """

    mask = np.asarray(mask, dtype=bool)
    if steps <= 0:
        return mask.copy()
    n = mask.shape[0]
    out = np.zeros(n, dtype=bool)
    if n <= steps:
        return out
    cumulative = np.concatenate(([0], np.cumsum(mask.astype(np.int64))))
    width = steps + 1
    index = np.arange(steps, n)
    out[index] = (cumulative[index + 1] - cumulative[index + 1 - width]) == width
    return out


def contact_state(
    force_n: np.ndarray,
    *,
    on_force_n: float,
    off_force_n: float,
    on_steps: int,
    off_steps: int,
) -> np.ndarray:
    """接触滞回：力先连续超过上阈才激活，再连续低于下阈才失活。

    没有滞回的话，抓持边缘的一次数值抖动就能让 Held 断一帧，attempt 被误判失持。
    """

    force = np.asarray(force_n, dtype=np.float64)
    turn_on = sustained(force >= on_force_n, on_steps)
    turn_off = sustained(force < off_force_n, off_steps)
    n = force.shape[0]
    marks = np.zeros(n, dtype=np.int8)
    marks[turn_off] = -1
    marks[turn_on] = 1  # 上下阈不重叠，同一步不可能既激活又失活
    index = np.where(marks != 0, np.arange(n), -1)
    index = np.maximum.accumulate(index)
    return np.where(index >= 0, marks[np.maximum(index, 0)] > 0, False)


def rolling_max_pairwise_distance(points: np.ndarray, window_steps: int) -> np.ndarray:
    """滑窗内任意两点的最大距离。窗口未填满的位置返回 ``inf``。

    这是 Held 的漂移判据。窗口很短（0.2 s），分块暴力算即可，得到的是精确值而不是
    AABB 对角线那样的上界——上界会让稳定抓持被误判成滑动。
    """

    values = np.asarray(points, dtype=np.float64)
    n = values.shape[0]
    width = int(window_steps) + 1
    out = np.full(n, np.inf, dtype=np.float64)
    if n < width:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(
        values, width, axis=0
    )  # [n-width+1, 3, width]
    chunk = max(1, int(2_000_000 // max(width * width * 3, 1)))
    starts = np.arange(0, windows.shape[0], chunk)
    for start in starts:
        block = windows[start : start + chunk]
        diff = block[:, :, :, None] - block[:, :, None, :]
        distance = np.sqrt((diff * diff).sum(axis=1))
        out[start + width - 1 : start + width - 1 + block.shape[0]] = distance.reshape(
            block.shape[0], -1
        ).max(axis=1)
    return out


@dataclass(frozen=True)
class BoxGeometry:
    """一个容器的内腔与出口，全部在盒局部系里表达。

    盒可能被撞动（``dynamic=True``），所以每一步都用当步位姿把球换算到局部系；
    静态盒退化成常量位姿，判据代码完全一样。
    """

    box_uid: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    z_floor: float
    z_rim: float
    z_exit: float
    dynamic: bool
    body_index: int | None
    static_pose: np.ndarray | None
    actor_ids: tuple[int, ...]
    floor_actor_ids: tuple[int, ...]

    @classmethod
    def from_manifest(cls, box_uid: str, entry: dict[str, Any]) -> BoxGeometry:
        cavity = entry.get("cavity_local")
        if not isinstance(cavity, dict):
            raise ValueError(f"benchmark_box_cavity_missing:{box_uid}")  # noqa: TRY004
        for key in ("xmin", "xmax", "ymin", "ymax", "z_floor", "z_rim"):
            if key not in cavity:
                raise ValueError(f"benchmark_box_cavity_incomplete:{box_uid}:{key}")
        if cavity["xmin"] >= cavity["xmax"] or cavity["ymin"] >= cavity["ymax"]:
            raise ValueError(f"benchmark_box_cavity_degenerate:{box_uid}")
        if cavity["z_floor"] >= cavity["z_rim"]:
            raise ValueError(f"benchmark_box_cavity_flat:{box_uid}")
        pose = entry.get("pose")
        return cls(
            box_uid=box_uid,
            xmin=float(cavity["xmin"]),
            xmax=float(cavity["xmax"]),
            ymin=float(cavity["ymin"]),
            ymax=float(cavity["ymax"]),
            z_floor=float(cavity["z_floor"]),
            z_rim=float(cavity["z_rim"]),
            z_exit=float(entry.get("z_exit_local", cavity["z_rim"])),
            dynamic=bool(entry.get("dynamic", False)),
            body_index=None if entry.get("body_index") is None else int(entry["body_index"]),
            static_pose=None if pose is None else np.asarray(pose, dtype=np.float64),
            actor_ids=tuple(int(a) for a in entry.get("actor_ids", ())),
            floor_actor_ids=tuple(int(a) for a in entry.get("floor_actor_ids", ())),
        )

    # ---- 位姿 ----------------------------------------------------------

    def pose(self, record: Any) -> tuple[np.ndarray, np.ndarray]:
        n = record.n_steps
        if self.body_index is not None:
            return record.body_position(self.body_index), record.body_quaternion(self.body_index)
        if self.static_pose is None:
            raise ValueError(f"benchmark_box_pose_unavailable:{self.box_uid}")
        origin = np.broadcast_to(self.static_pose[0:3], (n, 3)).astype(np.float64)
        quat = np.broadcast_to(self.static_pose[3:7], (n, 4)).astype(np.float64)
        return origin, quat

    def to_local(self, record: Any, points_w: np.ndarray) -> np.ndarray:
        origin, quat = self.pose(record)
        return world_to_local(points_w, origin, quat)

    # ---- 判据 ----------------------------------------------------------

    def inside_ball(self, local: np.ndarray, radius: float, epsilon: float) -> np.ndarray:
        """整个球在内腔里，不只是球心。齐口沿的球不算"在盒内"。"""

        x, y, z = local[:, 0], local[:, 1], local[:, 2]
        r = float(radius)
        e = float(epsilon)
        return (
            (x >= self.xmin + r + e)
            & (x <= self.xmax - r - e)
            & (y >= self.ymin + r + e)
            & (y <= self.ymax - r - e)
            & (z >= self.z_floor + r - e)
            & (z <= self.z_rim - r - e)
        )

    def on_floor_inset(
        self, local: np.ndarray, radius: float, epsilon: float, floor_gap: float
    ) -> np.ndarray:
        """Shallow receiver: complete XY footprint and ball bottom near its floor."""
        bottom = local[:, 2] - float(radius)
        return (
            self.footprint_inset_contains_xy(local, radius, epsilon)
            & (bottom >= self.z_floor - float(epsilon))
            & (bottom <= self.z_floor + float(floor_gap))
        )

    def at_source(self, local: np.ndarray, radius: float, epsilon: float) -> np.ndarray:
        """球还留在起点盒里（尚未被取出）。

        起点盒壁高只有 5 cm，装 6.5 cm 的球时球顶高出口沿，``inside_ball`` 的全体包含
        判据在真实场景里**永远不成立**，用它当 Touch 的前置会让 ``bbt_one`` 根本判不出
        接触。所以起点侧用"投影仍在内腔、球底仍低于出口平面"来表达"还没拿出来"，
        目标侧继续用全体包含（接收盒 12.5 cm 深，装得下整个球）。
        """

        x, y, z = local[:, 0], local[:, 1], local[:, 2]
        r = float(radius)
        e = float(epsilon)
        return (
            (x >= self.xmin - e)
            & (x <= self.xmax + e)
            & (y >= self.ymin - e)
            & (y <= self.ymax + e)
            & (z - r <= self.z_exit + e)
        )

    def footprint_inset_contains_xy(
        self, local: np.ndarray, radius: float, inset: float
    ) -> np.ndarray:
        """球的完整 xy 投影落在内腔内缩区域里。防止借盒壁运输或压边释放。"""

        x, y = local[:, 0], local[:, 1]
        r = float(radius) + float(inset)
        return (
            (x >= self.xmin + r)
            & (x <= self.xmax - r)
            & (y >= self.ymin + r)
            & (y <= self.ymax - r)
        )

    def height_above_rim(self, local: np.ndarray, radius: float) -> np.ndarray:
        """球底相对口沿的高度，正值表示球底已经高过口沿。"""

        return local[:, 2] - float(radius) - self.z_rim

    def height_above_exit(self, local: np.ndarray, radius: float) -> np.ndarray:
        return local[:, 2] - float(radius) - self.z_exit

    def height_above_floor(self, local: np.ndarray, radius: float) -> np.ndarray:
        return local[:, 2] - float(radius) - self.z_floor


def pad_contact_states(
    record: Any,
    spec: Any,
    object_uid: str,
    hand: str,
) -> dict[str, np.ndarray]:
    """某只手每个指腹对某个球的接触激活序列（已滞回）。"""

    rules = spec.rules
    dt = record.dt
    on_force = rules.number("contact.activate_force_n")
    off_force = rules.number("contact.deactivate_force_n")
    on_steps = spec.steps(rules.number("contact.activate_hold_s"))
    off_steps = spec.steps(rules.number("contact.deactivate_hold_s"))
    object_actor = record.object_actor(object_uid)

    states: dict[str, np.ndarray] = {}
    pad_actors = record.actor_ids_by_pad()
    for pad_uid in spec.scene.pads(hand):
        actor = pad_actors.get(pad_uid)
        if actor is None:
            states[pad_uid] = np.zeros(record.n_steps, dtype=bool)
            continue
        force = record.contacts.force_by_step(dt, (actor,), (object_actor,))
        states[pad_uid] = contact_state(
            force,
            on_force_n=on_force,
            off_force_n=off_force,
            on_steps=on_steps,
            off_steps=off_steps,
        )
    return states


def palm_frame_offset(record: Any, spec: Any, object_uid: str, hand: str) -> np.ndarray:
    """掌系下的球心 ``u = R_h^T (p_o - p_h)``。"""

    entry = record.object_entry(object_uid)
    ball = record.body_position(int(entry["body_index"]))
    palm_name = spec.scene.palm(hand)
    palm_entry = record.manifest.get("palms", {}).get(hand)
    if palm_entry is None:
        palm_index = record.body_index(palm_name)
    else:
        palm_index = int(palm_entry["body_index"])
    return world_to_local(
        ball, record.body_position(palm_index), record.body_quaternion(palm_index)
    )


def held_mask(record: Any, spec: Any, object_uid: str, hand: str) -> np.ndarray:
    """实时持物状态：≥2 个不同指腹接触，且掌系球心在窗口内基本不动。

    不锁存、不写死抓型。三指对置还是二指捏取都算，只要球相对手掌没有滑动。
    """

    rules = spec.rules
    min_pads = rules.integer("checkers.held.min_pads")
    window_steps = spec.steps(rules.number("checkers.held.window_s"))
    max_drift = rules.number("checkers.held.max_palm_drift_m")

    states = pad_contact_states(record, spec, object_uid, hand)
    if not states:
        return np.zeros(record.n_steps, dtype=bool)
    active = np.sum(np.stack(list(states.values()), axis=0), axis=0)
    enough_pads = active >= min_pads

    drift = rolling_max_pairwise_distance(
        palm_frame_offset(record, spec, object_uid, hand), window_steps
    )
    return enough_pads & (drift <= max_drift)


def hand_object_force(record: Any, object_uid: str, hand: str | None = None) -> np.ndarray:
    """``F_hand,o``：手上所有部位对该球的法向标量和。不是净合力。

    净合力会让对置的两指互相抵消，正好抹掉抓持力——安全判定与力预算都必须用标量和。
    """

    actors = record.robot_actors(hand)
    return record.contacts.force_by_step(record.dt, actors, (record.object_actor(object_uid),))


def support_force(record: Any, object_uid: str) -> np.ndarray:
    """球与所有非机器人支撑物（盒底、盒壁、台面、罩体）的接触力标量和。"""

    return record.contacts.force_by_step(
        record.dt, record.support_actors(), (record.object_actor(object_uid),)
    )


def opposition_angle_deg(record: Any, spec: Any, object_uid: str, hand: str) -> np.ndarray:
    """两个受力最大的指腹的接触法向夹角，度。仅诊断，不进任何判据。"""

    dt = record.dt
    object_actor = record.object_actor(object_uid)
    pad_actors = record.actor_ids_by_pad()
    contacts = record.contacts
    n = record.n_steps
    out = np.full(n, np.nan, dtype=np.float64)

    pads = [pad_actors[p] for p in spec.scene.pads(hand) if p in pad_actors]
    if len(pads) < 2:
        return out

    force = contacts.normal_force_n(dt)
    for k in range(n):
        window = contacts.step(k)
        if window.stop <= window.start:
            continue
        idx = np.arange(window.start, window.stop)
        sel = idx[
            (
                (np.isin(contacts.actor_a[idx], pads) & (contacts.actor_b[idx] == object_actor))
                | (np.isin(contacts.actor_b[idx], pads) & (contacts.actor_a[idx] == object_actor))
            )
        ]
        if sel.size < 2:
            continue
        order = np.argsort(force[sel])[::-1][:2]
        normals = contacts.normal_a_to_b[sel[order]].astype(np.float64)
        norms = np.linalg.norm(normals, axis=1)
        if np.any(norms < 1e-9):
            continue
        cosine = float(np.clip((normals[0] / norms[0]) @ (normals[1] / norms[1]), -1.0, 1.0))
        out[k] = float(np.degrees(np.arccos(cosine)))
    return out
