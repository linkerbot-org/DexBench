"""真机 mcap → benchmark episode 的转换主流程（方案 R1）。

三条口径，实现时必须守住：

- ``obs``：只放真机确实测到的字节。关节按下面的**显式映射表**重排到 26 维
  benchmark 关节序，触觉按 sensor profile 的 ``hand_order`` / ``finger_order``
  填 ``[2,5,10,4]``；缺失的那只手填零并在 meta 里点名，不做静默补零。
- ``act``：``requested`` 来自真机实际下发的 ``/wbc_teleop/joint_command`` 与
  ``/{hand}_hand_controller/commands``。真机没有独立的执行回执，所以
  ``accepted == requested``，并在 meta 标 ``accepted_is_requested: true``——
  这是"我们不知道"，不是"完全被接受"。
- ``truth``：**真机没有引擎真值**。接触是空 CSR，位姿只写实测得到的末端位姿，
  ``meta.runtime.truth_source = real_robot_no_engine_truth``。这类集判
  ``G=unverified`` 只进诊断板，这是正确行为。

节拍见 ``config/profiles/runtime_real_replay_48.yaml``：真机各话题频率不一致，
统一重采样到 48 Hz 网格（触觉原生频率），``lockstep: false``。
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..recorder import ContactBatch, TruthRecorder, build_actor_table
from ..spec import ResolvedTaskSpec, load_resolved_task
from .mcap_reader import (
    IngestError,
    TopicSeries,
    find_bag,
    first_index_at_or_after,
    grid_ticks,
    is_capture_dir,
    read_topics,
    zoh_index,
)

#: 记录网格频率，与 runtime profile 严格一致（转换端会对账）。
GRID_HZ = 48.0
REAL_RUNTIME_PROFILE_ID = "real_replay_48"

#: 掌心触觉的 sidecar 文件名。仿真侧没有掌心 taxel，所以它不进 obs，
#: 但真机确实测到了，落一份原始数据供将来标定/对照使用。
PALM_SIDECAR_FILE = "real_palm_force.npz"

_TACTILE_HAND_TOPIC = {"left": "/cb_left_hand_force", "right": "/cb_right_hand_force"}
_HAND_COMMAND_TOPIC = {
    "left": "/left_hand_controller/commands",
    "right": "/right_hand_controller/commands",
}
_GESTURE_TOPIC = {"left": "/left_hand/gesture_status", "right": "/right_hand/gesture_status"}

_JOINT_STATES_TOPIC = "/joint_states"
_ARM_COMMAND_TOPIC = "/wbc_teleop/joint_command"
_EE_STATE_TOPIC = "/joint_ee_state"

#: HandForce.finger_force 的 dims，逐维必须对上，否则触觉的物理含义就变了。
_FINGER_DIMS = (5, 10, 4)


@dataclass(frozen=True)
class JointMapEntry:
    """一条关节映射。``index`` 是 26 维 benchmark 关节序里的位置。"""

    index: int
    group: str
    sim_joint: str
    ros_joint: str


#: 26 维 benchmark 关节序 ← 真机 ``/joint_states`` 关节名的**显式**映射表。
#:
#: 顺序权威是 dexgen 的落盘顺序 ``ARM + ARM_L + HAND_ACT + HAND_ACT(left)``
#: （pick_place_workstation/dexgen/dexgen/rollout/rollout_box_env.py，
#: 与 ``runtime_meta.hand_joint_indices = {right: 14..19, left: 20..25}`` 自洽），
#: 臂/手关节名的权威是 pick_place_workstation/dexgen/configs/robot/o6_ar508_right.yaml，
#: 手指顺序另与 sensor profile 的 ``finger_order`` 对账。
#:
#: **不允许靠名字排序推**：真机名是 ``r_hand_*`` / ``r_joint_*``，仿真名是
#: ``rh_*`` / ``arm_right_AR5_...``，两边字典序完全不同，排序出来的对应是错的。
BENCH_JOINT_MAP: tuple[JointMapEntry, ...] = (
    # 0..6 右臂
    JointMapEntry(0, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_1", "r_joint_1"),
    JointMapEntry(1, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_2", "r_joint_2"),
    JointMapEntry(2, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_3", "r_joint_3"),
    JointMapEntry(3, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_4", "r_joint_4"),
    JointMapEntry(4, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_5", "r_joint_5"),
    JointMapEntry(5, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_6", "r_joint_6"),
    JointMapEntry(6, "arm_right", "arm_right_AR5_5_08R_W4C4A6_joint_7", "r_joint_7"),
    # 7..13 左臂
    JointMapEntry(7, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_1", "l_joint_1"),
    JointMapEntry(8, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_2", "l_joint_2"),
    JointMapEntry(9, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_3", "l_joint_3"),
    JointMapEntry(10, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_4", "l_joint_4"),
    JointMapEntry(11, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_5", "l_joint_5"),
    JointMapEntry(12, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_6", "l_joint_6"),
    JointMapEntry(13, "arm_left", "arm_left_AR5_5_08L_W4C4A6_joint_7", "l_joint_7"),
    # 14..19 右手（SDK 逻辑序，与 /right_hand_controller/commands 的下标同序）
    JointMapEntry(14, "hand_right", "rh_thumb_cmc_pitch", "r_hand_thumb_cmc_pitch"),
    JointMapEntry(15, "hand_right", "rh_thumb_cmc_yaw", "r_hand_thumb_cmc_yaw"),
    JointMapEntry(16, "hand_right", "rh_index_mcp_pitch", "r_hand_index_mcp_pitch"),
    JointMapEntry(17, "hand_right", "rh_middle_mcp_pitch", "r_hand_middle_mcp_pitch"),
    JointMapEntry(18, "hand_right", "rh_ring_mcp_pitch", "r_hand_ring_mcp_pitch"),
    JointMapEntry(19, "hand_right", "rh_pinky_mcp_pitch", "r_hand_pinky_mcp_pitch"),
    # 20..25 左手
    JointMapEntry(20, "hand_left", "lh_thumb_cmc_pitch", "l_hand_thumb_cmc_pitch"),
    JointMapEntry(21, "hand_left", "lh_thumb_cmc_yaw", "l_hand_thumb_cmc_yaw"),
    JointMapEntry(22, "hand_left", "lh_index_mcp_pitch", "l_hand_index_mcp_pitch"),
    JointMapEntry(23, "hand_left", "lh_middle_mcp_pitch", "l_hand_middle_mcp_pitch"),
    JointMapEntry(24, "hand_left", "lh_ring_mcp_pitch", "l_hand_ring_mcp_pitch"),
    JointMapEntry(25, "hand_left", "lh_pinky_mcp_pitch", "l_hand_pinky_mcp_pitch"),
)

JOINT_DIM = len(BENCH_JOINT_MAP)

#: 手指名对齐：HandForce.finger_names 用 ``Little``，sensor profile 用 ``little``。
#: 两边逐位对上才允许把 finger 维直接搬过去。
_FINGER_ALIAS = {"little": "little", "pinky": "little"}

_HAND_INDICES = {
    "right": [entry.index for entry in BENCH_JOINT_MAP if entry.group == "hand_right"],
    "left": [entry.index for entry in BENCH_JOINT_MAP if entry.group == "hand_left"],
}
_ARM_INDEX_BY_ROS = {
    entry.ros_joint: entry.index for entry in BENCH_JOINT_MAP if entry.group.startswith("arm_")
}


@dataclass
class ConversionResult:
    """一集的转换结果摘要，CLI 与测试都读它。"""

    source_name: str
    episode_dir: pathlib.Path
    n_ticks: int
    duration_s: float
    close_tick: int | None
    open_tick: int | None
    tactile_nonzero_ratio: float
    tactile_peak_counts: int
    tactile_hands_zero_filled: tuple[str, ...]
    act_missing_channels: tuple[str, ...]
    topic_rates_hz: dict[str, float] = field(default_factory=dict)


# ---- 观测 -------------------------------------------------------------


def _joint_name_index(series: TopicSeries) -> dict[str, int]:
    """从 ``/joint_states`` 建立 名字 → 下标 的映射，并校验全程不变。

    关节名顺序中途变化意味着不同帧的同一列不是同一个关节；这在真机上是真实存在的
    故障模式（多个 publisher 合流），必须当场失败。
    """

    first = tuple(series.messages[0].name)
    for message in series.messages:
        if tuple(message.name) != first:
            raise IngestError("ingest_joint_names_changed")
    return {str(name): index for index, name in enumerate(first)}


def _joint_gather(name_index: dict[str, int]) -> np.ndarray:
    """26 维 benchmark 关节序在真机消息里的取值下标。"""

    columns = np.empty(JOINT_DIM, dtype=np.int64)
    for entry in BENCH_JOINT_MAP:
        if entry.ros_joint not in name_index:
            raise IngestError(f"ingest_joint_name_unmapped:{entry.ros_joint}")
        columns[entry.index] = name_index[entry.ros_joint]
    return columns


def _stack_joint_field(series: TopicSeries, field_name: str, width: int) -> np.ndarray | None:
    """把 ``JointState`` 的某个字段堆成 ``[N, width]``；字段没填就返回 ``None``。"""

    rows: list[list[float]] = []
    for message in series.messages:
        values = list(getattr(message, field_name, ()) or ())
        if len(values) != width:
            return None
        rows.append(values)
    return np.asarray(rows, dtype=np.float64)


def _finger_order_columns(spec: ResolvedTaskSpec, finger_names: Sequence[str]) -> np.ndarray:
    """真机 ``finger_names`` → sensor profile ``finger_order`` 的列重排。"""

    wanted = [str(name).lower() for name in spec.sensor.data.get("finger_order", ())]
    if not wanted:
        raise IngestError("ingest_sensor_finger_order_missing")
    available = {
        _FINGER_ALIAS.get(str(name).lower(), str(name).lower()): i
        for i, name in enumerate(finger_names)
    }
    columns: list[int] = []
    for name in wanted:
        key = _FINGER_ALIAS.get(name, name)
        if key not in available:
            raise IngestError(f"ingest_tactile_finger_order_mismatch:{name}")
        columns.append(available[key])
    return np.asarray(columns, dtype=np.int64)


def _tactile_stack(spec: ResolvedTaskSpec, series: TopicSeries) -> tuple[np.ndarray, np.ndarray]:
    """把一只手的 ``HandForce`` 堆成 ``([N,5,10,4] 指面, [N,P] 掌心原值)``。"""

    finger_rows: list[np.ndarray] = []
    palm_rows: list[np.ndarray] = []
    columns: np.ndarray | None = None
    palm_width: int | None = None
    for message in series.messages:
        dims = tuple(int(d.size) for d in message.finger_force.layout.dim)
        if dims != _FINGER_DIMS:
            raise IngestError(f"ingest_tactile_dims_mismatch:{series.topic}:{dims}")
        data = np.asarray(message.finger_force.data, dtype=np.float64)
        if data.size != int(np.prod(_FINGER_DIMS)):
            raise IngestError(f"ingest_tactile_length_mismatch:{series.topic}:{data.size}")
        if columns is None:
            columns = _finger_order_columns(spec, list(message.finger_names))
        finger_rows.append(data.reshape(_FINGER_DIMS)[columns])

        palm = np.asarray(message.palm_force.data, dtype=np.float32)
        if palm_width is None:
            palm_width = int(palm.size)
        if int(palm.size) != palm_width:
            raise IngestError(f"ingest_palm_length_changed:{series.topic}:{palm.size}:{palm_width}")
        palm_rows.append(palm)

    return np.stack(finger_rows), np.stack(palm_rows)


def _palm_declared_dims(series: TopicSeries) -> list[int]:
    return [int(d.size) for d in series.messages[0].palm_force.layout.dim]


# ---- 手势切分点 --------------------------------------------------------


def _named_pose(payload: str) -> str | None:
    """从 ``named_pose:base_ball_close|mode=primitive|...`` 里取出手型名。"""

    head = payload.split("|", 1)[0].strip()
    if not head.startswith("named_pose:"):
        return None
    return head.split(":", 1)[1].strip() or None


def _gesture_marks(
    series: TopicSeries | None, grid_ns: np.ndarray
) -> tuple[list[dict[str, Any]], int | None, int | None]:
    """把 ``gesture_status`` 的手型切换折成事件，并给出 close / open 两个切分点。

    遥操作的手势原语免费提供了 object-centric 分段所需的切分点（方案 §1.3），
    R2 的分段直接读 ``meta.runtime.subtask_marks``。
    """

    marks: list[dict[str, Any]] = []
    if series is None:
        return marks, None, None
    previous: str | None = None
    for time_ns, message in zip(series.times_ns.tolist(), series.messages):
        pose = _named_pose(str(message.data))
        if pose is None or pose == previous:
            continue
        previous = pose
        tick = first_index_at_or_after(grid_ns, int(time_ns))
        if tick is None:
            continue
        marks.append({"tick": int(tick), "named_pose": pose, "wall_time_ns": int(time_ns)})

    close_tick = next((m["tick"] for m in marks if m["named_pose"].endswith("_close")), None)
    open_tick = next(
        (
            m["tick"]
            for m in marks
            if m["named_pose"].endswith("_open") and (close_tick is None or m["tick"] >= close_tick)
        ),
        None,
    )
    return marks, close_tick, open_tick


# ---- 场景 / actor 表 ---------------------------------------------------


def _tables(
    spec: ResolvedTaskSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """actor 表、body 表与 scene manifest。

    真机既没有物体也没有盒子（这批数据是开放桌面取放）。任务规格仍然要求 manifest
    里有物体与两个盒子，所以这里把它们**显式标成 observed: false**，
    ``body_index`` 留空——判据代码取到 None 会当场失败，好过读到一串伪造的零。
    """

    actors: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []

    object_uids = [f"ball_{i}" for i in range(spec.task.required_objects)]
    object_actor: dict[str, int] = {}
    for uid in object_uids:
        object_actor[uid] = len(actors)
        actors.append(
            {
                "actor_id": len(actors),
                "role": "object",
                "object_uid": uid,
                "name": uid,
                "observed": False,
            }
        )

    # 末端位姿是真机唯一能落进 truth 的位姿，给它们 body index。
    ee_body = {}
    for hand in ("right", "left"):
        ee_body[hand] = len(bodies)
        bodies.append({"index": len(bodies), "name": f"{hand}_ee"})

    for hand in sorted(spec.scene.hands):
        for pad in spec.scene.pads(hand):
            actors.append(
                {
                    "actor_id": len(actors),
                    "role": "pad",
                    "pad_uid": pad,
                    "hand_uid": hand,
                    "name": pad,
                }
            )
        actors.append(
            {
                "actor_id": len(actors),
                "role": "palm",
                "hand_uid": hand,
                "name": spec.scene.palm(hand),
                "body_index": ee_body.get(hand, None),
            }
        )

    box_actor: dict[str, int] = {}
    for box_uid in dict.fromkeys((spec.task.source_box, spec.task.target_box)):
        box_actor[box_uid] = len(actors)
        actors.append(
            {
                "actor_id": len(actors),
                "role": "box_part",
                "box_uid": box_uid,
                "name": f"box_{box_uid.lower()}",
                "observed": False,
            }
        )

    manifest = {
        "objects": {
            uid: {
                "body_index": None,
                "actor_id": object_actor[uid],
                "radius_m": spec.scene.object_radius_m,
                "mass_kg": spec.scene.object_mass_kg,
                "observed": False,
                "note": "real_capture_has_no_object_pose",
            }
            for uid in object_uids
        },
        "boxes": {
            uid: {
                "cavity_local": None,
                "z_exit_local": None,
                "pose": None,
                "dynamic": False,
                "actor_ids": [box_actor[uid]],
                "floor_actor_ids": [],
                "observed": False,
                "note": "real_capture_has_no_box",
            }
            for uid in box_actor
        },
        "required_object_uids": object_uids,
        "table": None,
        "capture_source": "real_robot_teleop",
    }
    return build_actor_table(actors), bodies, manifest


def _pose_rows(series: TopicSeries, index: np.ndarray) -> np.ndarray:
    """把 ``/joint_ee_state`` 的左右末端位姿堆成 ``[N,2,7]``（xyz + wxyz）。"""

    n = int(index.shape[0])
    out = np.zeros((n, 2, 7), dtype=np.float32)
    for row, source in enumerate(index.tolist()):
        state = series.messages[source].arm_ee_state
        for body, pose in enumerate((state.right_ee_pose, state.left_ee_pose)):
            out[row, body, 0] = pose.position.x
            out[row, body, 1] = pose.position.y
            out[row, body, 2] = pose.position.z
            out[row, body, 3] = pose.orientation.w
            out[row, body, 4] = pose.orientation.x
            out[row, body, 5] = pose.orientation.y
            out[row, body, 6] = pose.orientation.z
    return out


def _empty_contacts() -> ContactBatch:
    """真机没有引擎接触。空 CSR 是如实记录，不是"这一步没碰到"。"""

    return ContactBatch(
        actor_a=np.zeros(0, dtype=np.int32),
        actor_b=np.zeros(0, dtype=np.int32),
        point_w=np.zeros((0, 3), dtype=np.float32),
        normal_a_to_b=np.zeros((0, 3), dtype=np.float32),
        normal_impulse_ns=np.zeros(0, dtype=np.float32),
        separation_m=np.zeros(0, dtype=np.float32),
        overflow=False,
    )


# ---- 主流程 -----------------------------------------------------------


def convert_bag(
    source: pathlib.Path | str,
    out_dir: pathlib.Path | str,
    spec: ResolvedTaskSpec,
    *,
    hand: str = "right",
    episode_uuid: str | None = None,
    reader: Any = None,
) -> ConversionResult:
    """把一个真机采集目录（或单个 ``.mcap``）转换成一集 benchmark episode。

    ``reader`` 只给测试用：传入一个与 ``read_topics`` 同签名的可调用对象，就能在
    不依赖 mcap 与真实数据的前提下驱动整条转换语义。
    """

    if hand not in _TACTILE_HAND_TOPIC:
        raise IngestError(f"ingest_hand_unknown:{hand}")
    if spec.runtime.profile_id != REAL_RUNTIME_PROFILE_ID:
        raise IngestError(
            f"ingest_runtime_profile_mismatch:{spec.runtime.profile_id}:{REAL_RUNTIME_PROFILE_ID}"
        )
    if float(spec.runtime.physics_hz) != GRID_HZ:
        raise IngestError(f"ingest_grid_hz_mismatch:{spec.runtime.physics_hz}:{GRID_HZ}")

    source = pathlib.Path(source)
    bag_path = find_bag(source)
    source_name = source.name if source.is_dir() else bag_path.stem

    topics = [
        _JOINT_STATES_TOPIC,
        _ARM_COMMAND_TOPIC,
        _EE_STATE_TOPIC,
        *_TACTILE_HAND_TOPIC.values(),
        *_HAND_COMMAND_TOPIC.values(),
        *_GESTURE_TOPIC.values(),
    ]
    read = reader or read_topics
    series = read(
        bag_path,
        topics,
        required=(_JOINT_STATES_TOPIC, _EE_STATE_TOPIC, _TACTILE_HAND_TOPIC[hand]),
    )

    # 网格窗口取三条必需通道的公共区间：任何一条还没开播的时间段都不该有观测。
    anchors = [
        series[name] for name in (_JOINT_STATES_TOPIC, _EE_STATE_TOPIC, _TACTILE_HAND_TOPIC[hand])
    ]
    start_ns = max(int(item.times_ns[0]) for item in anchors)
    end_ns = min(int(item.times_ns[-1]) for item in anchors)
    grid_ns = grid_ticks(start_ns, end_ns, GRID_HZ)
    n_ticks = int(grid_ns.shape[0])

    # --- obs：关节 ---
    joint_series = series[_JOINT_STATES_TOPIC]
    name_index = _joint_name_index(joint_series)
    columns = _joint_gather(name_index)
    joint_index, joint_leading = zoh_index(joint_series.times_ns, grid_ns)

    positions = _stack_joint_field(joint_series, "position", len(name_index))
    if positions is None:
        raise IngestError("ingest_joint_position_missing")
    obs_q = positions[joint_index][:, columns].astype(np.float32)

    velocities = _stack_joint_field(joint_series, "velocity", len(name_index))
    if velocities is None:
        obs_qd = np.zeros_like(obs_q)
        qd_source = "unobserved_zero"
    else:
        obs_qd = velocities[joint_index][:, columns].astype(np.float32)
        qd_source = "joint_states_velocity"

    # --- obs：触觉 ---
    hand_order = [str(name) for name in spec.sensor.data.get("hand_order", ())]
    if not hand_order:
        raise IngestError("ingest_sensor_hand_order_missing")
    taxel_shape = tuple(spec.sensor.taxel_shape)
    if taxel_shape != (len(hand_order), *_FINGER_DIMS):
        raise IngestError(f"ingest_taxel_shape_unsupported:{taxel_shape}")

    tactile = np.zeros((n_ticks, *taxel_shape), dtype=np.uint8)
    palm_raw: dict[str, np.ndarray] = {}
    palm_dims: dict[str, list[int]] = {}
    zero_filled: list[str] = []
    peak = 0
    for slot, hand_uid in enumerate(hand_order):
        topic = _TACTILE_HAND_TOPIC.get(hand_uid)
        hand_series = series.get(topic) if topic else None
        if hand_series is None:
            zero_filled.append(hand_uid)
            continue
        fingers, palm = _tactile_stack(spec, hand_series)
        index, _ = zoh_index(hand_series.times_ns, grid_ns)
        counts = fingers[index]
        peak = max(peak, int(np.max(counts)) if counts.size else 0)
        tactile[:, slot] = np.clip(np.rint(counts), 0.0, 255.0).astype(np.uint8)
        palm_raw[hand_uid] = palm[index].astype(np.float32)
        palm_dims[hand_uid] = _palm_declared_dims(hand_series)

    nonzero_ratio = (
        float(np.mean(np.any(tactile.reshape(n_ticks, -1) > 0, axis=1))) if n_ticks else 0.0
    )

    # --- act：真机实际下发的指令 ---
    act_requested = np.zeros((n_ticks, JOINT_DIM), dtype=np.float32)
    missing_channels: list[str] = []

    arm_series = series.get(_ARM_COMMAND_TOPIC)
    if arm_series is None:
        missing_channels.append(_ARM_COMMAND_TOPIC)
    else:
        arm_names = tuple(arm_series.messages[0].name)
        arm_targets = [_ARM_INDEX_BY_ROS.get(str(name)) for name in arm_names]
        unmapped = [str(name) for name, target in zip(arm_names, arm_targets) if target is None]
        if unmapped:
            raise IngestError(f"ingest_joint_name_unmapped:{','.join(sorted(unmapped))}")
        arm_values = _stack_joint_field(arm_series, "position", len(arm_names))
        if arm_values is None:
            raise IngestError("ingest_arm_command_position_missing")
        index, _ = zoh_index(arm_series.times_ns, grid_ns)
        act_requested[:, [int(t) for t in arm_targets]] = arm_values[index].astype(np.float32)

    for hand_uid, indices in _HAND_INDICES.items():
        topic = _HAND_COMMAND_TOPIC[hand_uid]
        cmd_series = series.get(topic)
        if cmd_series is None:
            missing_channels.append(topic)
            continue
        rows = np.asarray([list(m.data) for m in cmd_series.messages], dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != len(indices):
            raise IngestError(f"ingest_hand_command_width:{topic}:{rows.shape}")
        index, _ = zoh_index(cmd_series.times_ns, grid_ns)
        act_requested[:, indices] = rows[index].astype(np.float32)

    # --- truth：只有末端位姿，没有接触 ---
    ee_series = series[_EE_STATE_TOPIC]
    ee_index, _ = zoh_index(ee_series.times_ns, grid_ns)
    pose = _pose_rows(ee_series, ee_index)
    linear = np.zeros_like(pose[:, :, 0:3])
    if n_ticks > 1:
        linear[1:] = np.diff(pose[:, :, 0:3], axis=0) * float(GRID_HZ)
        linear[0] = linear[1]
    angular = np.zeros_like(linear)

    marks, close_tick, open_tick = _gesture_marks(series.get(_GESTURE_TOPIC[hand]), grid_ns)

    actors, bodies, manifest = _tables(spec)
    rates = {topic: round(item.rate_hz, 3) for topic, item in sorted(series.items())}

    runtime_meta: dict[str, Any] = {
        "engine": "real_robot_replay",
        # 真机没有引擎真值：接触为空、位姿只有末端。该集判 G=unverified，只进诊断板。
        "truth_source": "real_robot_no_engine_truth",
        # 真机没有独立执行回执，accepted 只能等于 requested。这是"不知道"，不是"全被接受"。
        "accepted_is_requested": True,
        "hand_joint_indices": dict(_HAND_INDICES),
        "policy_inputs": ["obs.q_rad", "obs.tactile_counts"],
        "subtask_marks": {"close_tick": close_tick, "open_tick": open_tick},
        "real_capture": {
            "source_name": source_name,
            "bag_file": bag_path.name,
            "primary_hand": hand,
            "grid_hz": GRID_HZ,
            "grid_start_ns": int(grid_ns[0]),
            "grid_end_ns": int(grid_ns[-1]),
            "topic_rates_hz": rates,
            "joint_map": [
                {
                    "index": e.index,
                    "group": e.group,
                    "sim_joint": e.sim_joint,
                    "ros_joint": e.ros_joint,
                }
                for e in BENCH_JOINT_MAP
            ],
            "obs_q_source": _JOINT_STATES_TOPIC,
            "obs_q_leading_extrapolated_ticks": joint_leading,
            "obs_qd_source": qd_source,
            "tactile_hands_present": [h for h in hand_order if h not in zero_filled],
            "tactile_hands_zero_filled": zero_filled,
            "tactile_counts_calibration": "raw_hand_force_counts_uncalibrated",
            "act_sources": {"arm": _ARM_COMMAND_TOPIC, "hand": _HAND_COMMAND_TOPIC},
            "act_resampling": "zero_order_hold_from_lower_rate_commands",
            "act_missing_channels": missing_channels,
            "truth_body_pose_source": _EE_STATE_TOPIC,
            "truth_linear_velocity_source": "finite_difference_of_measured_ee_pose",
            "truth_angular_velocity_source": "unobserved_zero",
            "truth_contacts": "empty_real_capture_has_no_engine_contacts",
            "objects_observed": False,
            "boxes_observed": False,
            # 采集内容经采集方确认为**盒内遮挡盲抓**，与 benchmark 的 bbt 任务同构；
            # 早前标成开放桌面取放是误判（2026-09-10 更正）。轨迹侧的旁证：手从盒口
            # 上方垂直下探约 30 cm，在球心高度的 105 x 130 mm 窄区停留约 10 s 搜索，
            # 触觉触发后才合拢——这段路径正好装进 119 x 219 mm 内腔。
            "real_task": "in_box_blind_ball_pick_place",
            "task_id_is_placeholder": True,
            "images": "not_ingested_head_camera_only_ffmpeg",
            "gesture_marks": marks,
            "palm_force": {
                "file": PALM_SIDECAR_FILE if palm_raw else None,
                "declared_dims": palm_dims,
                "width": {h: int(v.shape[1]) for h, v in palm_raw.items()},
                "note": "sim_has_no_palm_taxels_so_palm_force_stays_out_of_obs",
            },
        },
    }

    recorder = TruthRecorder(
        out_dir=pathlib.Path(out_dir),
        spec=spec,
        runtime_meta=runtime_meta,
        actor_table=actors,
        body_table=bodies,
    )
    directory = recorder.begin_episode(episode_uuid=episode_uuid, scenario=manifest, policy_seed=0)

    empty = _empty_contacts()
    for tick in range(n_ticks):
        recorder.record_truth_step(
            tick=tick,
            pose=pose[tick],
            linear_velocity=linear[tick],
            angular_velocity=angular[tick],
            contacts=empty,
            physics_health=True,
        )
        packet = recorder.record_obs(
            capture_tick=tick,
            delivered_tick=tick,
            q_rad=obs_q[tick],
            tactile_counts=tactile[tick],
            qd_rad=obs_qd[tick],
            transport_valid=True,
        )
        if tick < n_ticks - 1:
            recorder.record_act(
                obs_packet_id=packet,
                requested_q=act_requested[tick],
                accepted_q=act_requested[tick],
                applied_tick=tick + 1,
            )

    recorder.event(0, "real_capture_begin", source_name=source_name, bag_file=bag_path.name)
    for mark in marks:
        recorder.event(
            mark["tick"], "gesture_named_pose", **{k: v for k, v in mark.items() if k != "tick"}
        )
    if close_tick is not None:
        recorder.event(close_tick, "subtask_grasp_close")
    if open_tick is not None:
        recorder.event(open_tick, "subtask_release_open")
    directory = recorder.end_episode(status="completed")

    if palm_raw:
        np.savez_compressed(
            directory / PALM_SIDECAR_FILE,
            **{f"palm_force_{h}": v for h, v in sorted(palm_raw.items())},
            palm_dims=np.asarray(json.dumps(palm_dims), dtype="U"),
        )

    return ConversionResult(
        source_name=source_name,
        episode_dir=directory,
        n_ticks=n_ticks,
        duration_s=n_ticks / GRID_HZ,
        close_tick=close_tick,
        open_tick=open_tick,
        tactile_nonzero_ratio=nonzero_ratio,
        tactile_peak_counts=peak,
        tactile_hands_zero_filled=tuple(zero_filled),
        act_missing_channels=tuple(missing_channels),
        topic_rates_hz=rates,
    )


def discover_bags(root: pathlib.Path | str) -> list[pathlib.Path]:
    """一个采集目录返回它自己，一个采集根目录返回下面所有采集目录。"""

    root = pathlib.Path(root)
    if root.is_file() or is_capture_dir(root):
        return [root]
    found = sorted(child for child in root.iterdir() if is_capture_dir(child))
    if not found:
        raise IngestError(f"ingest_no_capture_dirs:{root}")
    return found


def convert_tree(
    root: pathlib.Path | str,
    out_dir: pathlib.Path | str,
    *,
    task_id: str = "bbt_two",
    hand: str = "right",
    spec: ResolvedTaskSpec | None = None,
    reader: Any = None,
) -> list[ConversionResult]:
    """批量转换：``0901`` 根目录一次转完十集。"""

    resolved = spec or load_resolved_task(task_id, runtime_override=REAL_RUNTIME_PROFILE_ID)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        convert_bag(path, out_dir, resolved, hand=hand, reader=reader)
        for path in discover_bags(root)
    ]
