"""真机 mcap → episode 转换器（方案 R1）。

用 mock 读取层驱动整条转换语义：真实数据在 ``~/data`` 下，不在版本库里，
把它写进单测等于让 CI 依赖一台机器上的私有目录。文件末尾另有一个数据存在时
才跑的 integration 测试。

这里守的是四件事：关节重排映射对得上、触觉形状与 dtype 对得上、
三分纪律不串味（真机没有引擎真值，truth 必须是空接触而不是伪造的零接触点）、
以及缺失通道被显式标注而不是静默补零。
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from vtla_bench.benchmark import episode as ep
from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark.ingest import mcap_reader as mr
from vtla_bench.benchmark.ingest import real_episode as ri

REAL_DATA_ROOT = pathlib.Path.home() / "data" / "evolabs-assets" / "0901"


# ---- 合成的假 ROS 消息 ------------------------------------------------


@dataclass
class _JointState:
    name: list[str]
    position: list[float]
    velocity: list[float]


@dataclass
class _Dim:
    label: str
    size: int
    stride: int


@dataclass
class _Layout:
    dim: list[_Dim]


@dataclass
class _MultiArray:
    layout: _Layout
    data: list[float]


@dataclass
class _HandForce:
    finger_force: _MultiArray
    palm_force: _MultiArray
    finger_names: list[str]


@dataclass
class _Point:
    x: float
    y: float
    z: float


@dataclass
class _Quaternion:
    w: float
    x: float
    y: float
    z: float


@dataclass
class _Pose:
    position: _Point
    orientation: _Quaternion


@dataclass
class _ArmEeState:
    left_ee_pose: _Pose
    right_ee_pose: _Pose


@dataclass
class _RobotState:
    arm_ee_state: _ArmEeState


@dataclass
class _String:
    data: str


#: 真机 ``/joint_states`` 的实际关节名与顺序（2026-09-01 采集包实测）。
#: 故意与 benchmark 26 维序**不同**，这样重排出错测试会红。
ROS_JOINT_NAMES = [
    "l_hand_thumb_cmc_pitch",
    "l_hand_thumb_cmc_yaw",
    "l_hand_index_mcp_pitch",
    "l_hand_middle_mcp_pitch",
    "l_hand_ring_mcp_pitch",
    "l_hand_pinky_mcp_pitch",
    "r_hand_thumb_cmc_pitch",
    "r_hand_thumb_cmc_yaw",
    "r_hand_index_mcp_pitch",
    "r_hand_middle_mcp_pitch",
    "r_hand_ring_mcp_pitch",
    "r_hand_pinky_mcp_pitch",
    *[f"l_joint_{i}" for i in range(1, 8)],
    *[f"r_joint_{i}" for i in range(1, 8)],
]
ARM_COMMAND_NAMES = [f"l_joint_{i}" for i in range(1, 8)] + [f"r_joint_{i}" for i in range(1, 8)]

_HZ = ri.GRID_HZ
_SECOND = 1_000_000_000
_T0 = 1_700_000_000 * _SECOND


def _finger_force(scale: float) -> _MultiArray:
    values = (np.arange(200, dtype=np.float64) % 7) * scale
    return _MultiArray(
        layout=_Layout([_Dim("finger", 5, 200), _Dim("row", 10, 40), _Dim("col", 4, 4)]),
        data=list(values),
    )


def _palm_force() -> _MultiArray:
    return _MultiArray(layout=_Layout([_Dim("row", 14, 70), _Dim("col", 5, 5)]), data=[1.0] * 74)


def _series(topic: str, times_ns: Sequence[int], messages: Sequence[Any]) -> mr.TopicSeries:
    return mr.TopicSeries(
        topic=topic, times_ns=np.asarray(times_ns, dtype=np.int64), messages=tuple(messages)
    )


def _times(hz: float, seconds: float) -> list[int]:
    n = int(seconds * hz)
    return [int(_T0 + round(i * _SECOND / hz)) for i in range(n)]


def make_fake_bag(
    *,
    seconds: float = 2.0,
    hands: Sequence[str] = ("left", "right"),
    with_hand_commands: bool = True,
    close_at_s: float = 0.5,
    open_at_s: float = 1.5,
) -> dict[str, mr.TopicSeries]:
    """造一份话题频率与真机同构的假包。"""

    out: dict[str, mr.TopicSeries] = {}

    js_times = _times(97.0, seconds)
    js_messages = [
        _JointState(
            name=list(ROS_JOINT_NAMES),
            position=[float(index) + 0.001 * step for index in range(len(ROS_JOINT_NAMES))],
            velocity=[0.01 * float(index) for index in range(len(ROS_JOINT_NAMES))],
        )
        for step in range(len(js_times))
    ]
    out["/joint_states"] = _series("/joint_states", js_times, js_messages)

    ee_times = _times(97.0, seconds)
    ee_messages = [
        _RobotState(
            _ArmEeState(
                left_ee_pose=_Pose(_Point(0.1, 0.2, 0.3), _Quaternion(1.0, 0.0, 0.0, 0.0)),
                right_ee_pose=_Pose(
                    _Point(0.4 + 0.001 * i, -0.2, -0.3), _Quaternion(0.0, 1.0, 0.0, 0.0)
                ),
            )
        )
        for i in range(len(ee_times))
    ]
    out["/joint_ee_state"] = _series("/joint_ee_state", ee_times, ee_messages)

    force_times = _times(48.0, seconds)
    for hand in hands:
        scale = 20.0 if hand == "right" else 3.0
        messages = [
            _HandForce(
                _finger_force(scale), _palm_force(), ["Thumb", "Index", "Middle", "Ring", "Little"]
            )
            for _ in force_times
        ]
        out[f"/cb_{hand}_hand_force"] = _series(f"/cb_{hand}_hand_force", force_times, messages)

    cmd_times = _times(29.0, seconds)
    cmd_messages = [
        _JointState(
            name=list(ARM_COMMAND_NAMES),
            position=[100.0 + float(index) for index in range(len(ARM_COMMAND_NAMES))],
            velocity=[],
        )
        for _ in cmd_times
    ]
    out["/wbc_teleop/joint_command"] = _series("/wbc_teleop/joint_command", cmd_times, cmd_messages)

    if with_hand_commands:
        hand_times = _times(9.7, seconds)
        for hand in ("left", "right"):
            base = 200.0 if hand == "right" else 300.0
            messages = [
                _MultiArray(_Layout([]), [base + float(i) for i in range(6)]) for _ in hand_times
            ]
            out[f"/{hand}_hand_controller/commands"] = _series(
                f"/{hand}_hand_controller/commands", hand_times, messages
            )

    gesture_times = [
        int(_T0 + 0.1 * _SECOND),
        int(_T0 + close_at_s * _SECOND),
        int(_T0 + (close_at_s + 0.2) * _SECOND),
        int(_T0 + open_at_s * _SECOND),
    ]
    gesture_messages = [
        _String("hold|mode=primitive"),
        _String("named_pose:base_ball_close|mode=primitive|drive=auto|progress=0.742"),
        _String("hold|mode=primitive"),
        _String("named_pose:base_ball_open|mode=primitive|drive=auto|progress=0.493"),
    ]
    out["/right_hand/gesture_status"] = _series(
        "/right_hand/gesture_status", gesture_times, gesture_messages
    )
    return out


def fake_reader(bag: dict[str, mr.TopicSeries]):
    """驱动 ``convert_bag`` 的 mock 读取层，签名与 ``read_topics`` 一致。"""

    def _read(bag_path, topics, *, required=()):
        series = {topic: bag[topic] for topic in topics if topic in bag}
        for topic in required:
            if topic not in series:
                raise mr.IngestError(f"ingest_topic_missing:{topic}")
        return series

    return _read


@pytest.fixture()
def real_spec() -> sp.ResolvedTaskSpec:
    return sp.load_resolved_task("bbt_two", runtime_override=ri.REAL_RUNTIME_PROFILE_ID)


def _convert(
    tmp_path: pathlib.Path, spec: sp.ResolvedTaskSpec, **kwargs: Any
) -> ri.ConversionResult:
    bag = kwargs.pop("bag", None) or make_fake_bag()
    source = tmp_path / "capture"
    (source / "mcap").mkdir(parents=True, exist_ok=True)
    (source / "mcap" / "fake.mcap").write_bytes(b"")
    return ri.convert_bag(source, tmp_path / "run", spec, reader=fake_reader(bag), **kwargs)


# ---- 映射表本身 -------------------------------------------------------


def test_joint_map_covers_26_dofs_without_duplicates() -> None:
    assert len(ri.BENCH_JOINT_MAP) == 26
    assert [entry.index for entry in ri.BENCH_JOINT_MAP] == list(range(26))
    assert len({entry.ros_joint for entry in ri.BENCH_JOINT_MAP}) == 26
    assert len({entry.sim_joint for entry in ri.BENCH_JOINT_MAP}) == 26


def test_hand_joint_indices_match_the_dexgen_layout() -> None:
    """手关节位置必须与 dexgen 落盘的 ``hand_joint_indices`` 一致，否则手臂两块会互串。"""

    groups = {entry.index: entry.group for entry in ri.BENCH_JOINT_MAP}
    assert [i for i in range(26) if groups[i] == "arm_right"] == list(range(7))
    assert [i for i in range(26) if groups[i] == "arm_left"] == list(range(7, 14))
    assert [i for i in range(26) if groups[i] == "hand_right"] == list(range(14, 20))
    assert [i for i in range(26) if groups[i] == "hand_left"] == list(range(20, 26))


def test_the_map_is_not_recoverable_by_sorting_names() -> None:
    """如果哪天有人把映射改成"按名字排序"，这条会红。"""

    ros_order = [entry.ros_joint for entry in ri.BENCH_JOINT_MAP]
    assert ros_order != sorted(ros_order)


# ---- 关节重排 ---------------------------------------------------------


def test_joint_reordering_puts_each_ros_joint_in_its_benchmark_slot(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    q = record.arrays["obs_q_rad"]
    assert q.shape[1] == 26

    # 假包里第 index 个关节的位置约等于 index，重排后每个 benchmark 槽位应当拿到
    # 它对应的真机关节的下标值。
    source_index = {name: i for i, name in enumerate(ROS_JOINT_NAMES)}
    for entry in ri.BENCH_JOINT_MAP:
        assert q[0, entry.index] == pytest.approx(float(source_index[entry.ros_joint]), abs=0.01)


def test_arm_and_hand_commands_land_in_their_own_blocks(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    act = record.arrays["act_requested_q"]

    arm_index = {name: i for i, name in enumerate(ARM_COMMAND_NAMES)}
    for entry in ri.BENCH_JOINT_MAP:
        if entry.group.startswith("arm_"):
            assert act[-1, entry.index] == pytest.approx(100.0 + arm_index[entry.ros_joint])
    assert list(act[-1, 14:20]) == pytest.approx([200.0, 201.0, 202.0, 203.0, 204.0, 205.0])
    assert list(act[-1, 20:26]) == pytest.approx([300.0, 301.0, 302.0, 303.0, 304.0, 305.0])


def test_accepted_equals_requested_and_says_so_in_meta(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    assert np.array_equal(record.arrays["act_requested_q"], record.arrays["act_accepted_q"])
    assert record.meta["runtime"]["accepted_is_requested"] is True


# ---- 触觉 -------------------------------------------------------------


def test_tactile_shape_and_dtype_follow_the_sensor_profile(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    counts = record.arrays["obs_tactile_counts"]
    assert counts.dtype == np.uint8
    assert counts.shape[1:] == (2, 5, 10, 4)
    assert counts.shape[0] == result.n_ticks
    assert result.tactile_nonzero_ratio > 0.0


def test_each_hand_lands_in_its_own_slot(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    """hand_order 是 [left, right]；假包里右手比左手用了更大的量程。"""

    result = _convert(tmp_path, real_spec)
    counts = ep.load_episode(result.episode_dir).arrays["obs_tactile_counts"]
    assert int(counts[:, 1].max()) > int(counts[:, 0].max())


def test_a_missing_hand_is_zero_filled_and_named_in_meta(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    bag = make_fake_bag(hands=("right",))
    result = _convert(tmp_path, real_spec, bag=bag)
    record = ep.load_episode(result.episode_dir)
    counts = record.arrays["obs_tactile_counts"]
    assert int(counts[:, 0].max()) == 0
    assert int(counts[:, 1].max()) > 0

    capture = record.meta["runtime"]["real_capture"]
    assert capture["tactile_hands_zero_filled"] == ["left"]
    assert capture["tactile_hands_present"] == ["right"]
    assert result.tactile_hands_zero_filled == ("left",)


def test_a_wrong_finger_grid_is_rejected(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    bag = make_fake_bag()
    broken = bag["/cb_right_hand_force"]
    message = broken.messages[0]
    message.finger_force.layout.dim[1] = _Dim("row", 8, 32)
    with pytest.raises(mr.IngestError, match="ingest_tactile_dims_mismatch"):
        _convert(tmp_path, real_spec, bag=bag)


def test_palm_force_stays_out_of_obs_but_is_kept_on_disk(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    assert not any("palm" in key for key in record.arrays)

    sidecar = result.episode_dir / ri.PALM_SIDECAR_FILE
    assert sidecar.is_file()
    with np.load(sidecar, allow_pickle=False) as handle:
        assert handle["palm_force_right"].shape == (result.n_ticks, 74)
    palm_meta = record.meta["runtime"]["real_capture"]["palm_force"]
    assert palm_meta["file"] == ri.PALM_SIDECAR_FILE
    # 真机声明 14x5=70，实际发 74 个值——如实记录，不替它改口径。
    assert palm_meta["declared_dims"]["right"] == [14, 5]
    assert palm_meta["width"]["right"] == 74


# ---- 三分纪律与真值口径 -----------------------------------------------


def test_truth_carries_no_fabricated_contacts(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    assert record.contacts.n_points == 0
    assert int(record.truth["contact_offsets"][-1]) == 0
    assert not bool(record.truth["contact_overflow"].any())
    assert record.meta["runtime"]["truth_source"] == "real_robot_no_engine_truth"
    assert record.manifest["objects"]["ball_0"]["observed"] is False
    assert record.manifest["objects"]["ball_0"]["body_index"] is None


def test_obs_and_truth_key_sets_do_not_leak(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    assert set(record.truth) & set(record.arrays) == set()
    for key in record.arrays:
        assert key.removeprefix("obs_") not in ep.FORBIDDEN_OBS_KEYS


def test_lockstep_is_reported_as_false(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    """真机上锁步语义不成立，profile 必须如实标，这类集只进诊断板。"""

    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    assert record.meta["runtime"]["lockstep"] is False
    assert record.meta["runtime"]["runtime_profile_id"] == ri.REAL_RUNTIME_PROFILE_ID


def test_validate_episode_reports_no_errors(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)
    assert ep.validate_episode(record, real_spec) == []


# ---- 切分点 -----------------------------------------------------------


def test_gesture_marks_become_events_and_subtask_marks(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    result = _convert(tmp_path, real_spec)
    record = ep.load_episode(result.episode_dir)

    assert result.close_tick == pytest.approx(int(0.5 * _HZ), abs=1)
    assert result.open_tick == pytest.approx(int(1.5 * _HZ), abs=1)
    assert result.close_tick < result.open_tick

    names = [row["name"] for row in record.events]
    assert "subtask_grasp_close" in names
    assert "subtask_release_open" in names
    close_event = next(row for row in record.events if row["name"] == "subtask_grasp_close")
    assert close_event["tick"] == result.close_tick

    marks = record.meta["runtime"]["subtask_marks"]
    assert marks == {"close_tick": result.close_tick, "open_tick": result.open_tick}


def test_named_pose_parsing_ignores_hold_lines() -> None:
    assert ri._named_pose("hold|mode=primitive") is None
    assert ri._named_pose("named_pose:base_ball_close|mode=primitive") == "base_ball_close"


# ---- 缺失通道与错误码 -------------------------------------------------


def test_missing_hand_command_channel_is_named_not_silently_zeroed(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    bag = make_fake_bag(with_hand_commands=False)
    result = _convert(tmp_path, real_spec, bag=bag)
    assert set(result.act_missing_channels) == {
        "/left_hand_controller/commands",
        "/right_hand_controller/commands",
    }
    capture = ep.load_episode(result.episode_dir).meta["runtime"]["real_capture"]
    assert sorted(capture["act_missing_channels"]) == sorted(result.act_missing_channels)


def test_a_missing_required_topic_fails_loudly(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    bag = make_fake_bag()
    del bag["/cb_right_hand_force"]
    with pytest.raises(mr.IngestError, match="ingest_topic_missing"):
        _convert(tmp_path, real_spec, bag=bag)


def test_an_unmapped_joint_name_fails_loudly(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    bag = make_fake_bag()
    for message in bag["/joint_states"].messages:
        message.name[0] = "l_hand_thumb_UNKNOWN"
    with pytest.raises(mr.IngestError, match="ingest_joint_name_unmapped"):
        _convert(tmp_path, real_spec, bag=bag)


def test_joint_names_changing_mid_bag_fails_loudly(
    tmp_path: pathlib.Path, real_spec: sp.ResolvedTaskSpec
) -> None:
    bag = make_fake_bag()
    bag["/joint_states"].messages[10].name = list(reversed(ROS_JOINT_NAMES))
    with pytest.raises(mr.IngestError, match="ingest_joint_names_changed"):
        _convert(tmp_path, real_spec, bag=bag)


def test_the_wrong_runtime_profile_is_rejected(tmp_path: pathlib.Path) -> None:
    spec = sp.load_resolved_task("bbt_two")
    with pytest.raises(mr.IngestError, match="ingest_runtime_profile_mismatch"):
        _convert(tmp_path, spec)


# ---- 对齐工具 ---------------------------------------------------------


def test_zoh_index_never_looks_into_the_future() -> None:
    times = np.asarray([0, 10, 20, 30], dtype=np.int64)
    grid = np.asarray([-5, 0, 9, 10, 25, 40], dtype=np.int64)
    index, leading = mr.zoh_index(times, grid)
    assert list(index) == [0, 0, 0, 1, 2, 3]
    assert leading == 1


def test_grid_ticks_are_contiguous_and_cover_the_window() -> None:
    grid = mr.grid_ticks(0, _SECOND, 48.0)
    assert grid.shape[0] == 49
    assert grid[0] == 0
    assert grid[-1] <= _SECOND


def test_find_bag_requires_the_raw_mcap_directory(tmp_path: pathlib.Path) -> None:
    with pytest.raises(mr.IngestError, match="ingest_bag_dir_missing"):
        mr.find_bag(tmp_path)
    (tmp_path / "mcap").mkdir()
    with pytest.raises(mr.IngestError, match="ingest_bag_not_found"):
        mr.find_bag(tmp_path)


def test_benchmark_top_level_import_does_not_pull_in_mcap() -> None:
    """``vtla_bench.benchmark`` 顶层不得因为 ingest 变重。"""

    import subprocess
    import sys

    code = (
        "import sys; import vtla_bench.benchmark; "
        "assert not [m for m in sys.modules if m.startswith('mcap')], sorted(sys.modules)[:5]"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# ---- integration：只有真实数据在本机时才跑 -----------------------------


@pytest.mark.skipif(not REAL_DATA_ROOT.is_dir(), reason="real capture data is not on this machine")
def test_real_capture_converts_and_validates(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("mcap_ros2")
    spec = sp.load_resolved_task("bbt_two", runtime_override=ri.REAL_RUNTIME_PROFILE_ID)
    source = ri.discover_bags(REAL_DATA_ROOT)[0]
    result = ri.convert_bag(source, tmp_path / "run", spec)

    record = ep.load_episode(result.episode_dir)
    assert ep.validate_episode(record, spec) == []
    assert result.close_tick is not None and result.open_tick is not None
    assert result.close_tick < result.open_tick
    assert record.arrays["obs_q_rad"].shape[1] == 26
    assert record.arrays["obs_tactile_counts"].shape[1:] == (2, 5, 10, 4)
    assert json.loads(json.dumps(record.meta))["runtime"]["truth_source"] == (
        "real_robot_no_engine_truth"
    )
