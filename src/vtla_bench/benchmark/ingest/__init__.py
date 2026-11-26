"""真机 rosbag2/mcap → benchmark episode 的离线转换层（方案 R1）。

这一层**只做格式搬运，不造真值**。真机没有引擎真值：没有物体位姿、没有逐点接触、
没有穿透深度，所以 ``truth.npz`` 里的接触是空 CSR，位姿只写实际测到的末端位姿，
并在 ``meta.runtime.truth_source`` 标 ``real_robot_no_engine_truth``。
这样的集判 ``G=unverified``、只进诊断板，是**正确行为**，不要想办法让它 verified。

``mcap`` / ``mcap_ros2`` 是惰性 import 的测试期依赖：``vtla_bench.benchmark`` 顶层
不 import 本子包，本子包的 ``real_episode`` 也只在真正读包时才碰 mcap。
"""

from __future__ import annotations

from .mcap_reader import (
    IngestError,
    TopicSeries,
    find_bag,
    grid_ticks,
    read_topics,
    zoh_index,
)
from .real_episode import (
    BENCH_JOINT_MAP,
    GRID_HZ,
    REAL_RUNTIME_PROFILE_ID,
    ConversionResult,
    convert_bag,
    convert_tree,
    discover_bags,
)

__all__ = [
    "BENCH_JOINT_MAP",
    "GRID_HZ",
    "REAL_RUNTIME_PROFILE_ID",
    "ConversionResult",
    "IngestError",
    "TopicSeries",
    "convert_bag",
    "convert_tree",
    "discover_bags",
    "find_bag",
    "grid_ticks",
    "read_topics",
    "zoh_index",
]
