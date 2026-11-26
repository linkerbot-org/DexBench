"""mcap 话题读取与时间对齐。

只做两件事：把选定话题读成按时间排好的序列，把这些频率互不相同的序列对齐到一个
固定节拍的网格上。转换语义（关节重排、触觉填充、三分纪律）在 ``real_episode``。

**必须读 ``<episode>/mcap/*.mcap`` 这份原始包**：同目录下的 ``mcap_view/`` 把自定义
消息的 schema 剥成了 0 字节，``hand_force_msg/msg/HandForce`` 在那里解不出来，
触觉会全部丢失。``find_bag`` 因此只认 ``mcap/`` 子目录。

mcap 依赖惰性 import：只有真正读包时才 import ``mcap_ros2``，缺依赖时抛
``ingest_mcap_dependency_missing`` 而不是在 import 期炸掉整个 benchmark 包。
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: ``mcap_view/`` 是 schema 被剥空的副本，读它等于静默丢掉触觉。
_VIEW_DIR_NAME = "mcap_view"


class IngestError(RuntimeError):
    """真机包结构或内容不符合转换前提。错误码是稳定的 snake_case token。"""


@dataclass(frozen=True)
class TopicSeries:
    """一个话题的全部消息，按 log_time 升序。

    ``times_ns`` 与 ``messages`` 等长；``messages`` 是解码后的 ROS 消息对象，
    本层不解释它的字段。
    """

    topic: str
    times_ns: np.ndarray
    messages: tuple[Any, ...]

    def __len__(self) -> int:
        return int(self.times_ns.shape[0])

    @property
    def duration_s(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(self.times_ns[-1] - self.times_ns[0]) / 1e9

    @property
    def rate_hz(self) -> float:
        """平均频率。真机各话题频率不一致，转换端靠它决定网格是否合理。"""

        return 0.0 if self.duration_s <= 0.0 else (len(self) - 1) / self.duration_s


def find_bag(directory: pathlib.Path | str) -> pathlib.Path:
    """定位一个采集目录下的原始包。目录里必须恰好有一个 ``mcap/*.mcap``。"""

    directory = pathlib.Path(directory)
    if directory.is_file():
        return directory
    mcap_dir = directory / "mcap"
    if not mcap_dir.is_dir():
        raise IngestError(f"ingest_bag_dir_missing:{directory}")
    candidates = sorted(mcap_dir.glob("*.mcap"))
    if not candidates:
        raise IngestError(f"ingest_bag_not_found:{mcap_dir}")
    if len(candidates) > 1:
        raise IngestError(f"ingest_bag_ambiguous:{mcap_dir}:{len(candidates)}")
    return candidates[0]


def is_capture_dir(directory: pathlib.Path) -> bool:
    """判断一个目录是不是采集目录（有 ``mcap/`` 且里面有包）。"""

    if not directory.is_dir() or directory.name == _VIEW_DIR_NAME:
        return False
    mcap_dir = directory / "mcap"
    return mcap_dir.is_dir() and any(mcap_dir.glob("*.mcap"))


def read_topics(
    bag_path: pathlib.Path | str,
    topics: Sequence[str],
    *,
    required: Iterable[str] = (),
) -> dict[str, TopicSeries]:
    """读若干话题。返回只包含**实际出现过**的话题。

    ``required`` 里的话题缺失即报错——真机包缺关节或缺触觉时，静默补零会让下游
    以为传感器一直读零，那是比失败更糟的结果。
    """

    try:
        from mcap_ros2.reader import read_ros2_messages
    except ImportError as error:  # pragma: no cover - 依赖缺失路径
        raise IngestError(f"ingest_mcap_dependency_missing:{error}") from error

    bag_path = pathlib.Path(bag_path)
    if not bag_path.is_file():
        raise IngestError(f"ingest_bag_not_found:{bag_path}")

    buckets: dict[str, tuple[list[int], list[Any]]] = {topic: ([], []) for topic in topics}
    for message in read_ros2_messages(str(bag_path), topics=list(topics)):
        topic = message.channel.topic
        bucket = buckets.get(topic)
        if bucket is None:
            continue
        bucket[0].append(int(message.log_time_ns))
        bucket[1].append(message.ros_msg)

    series: dict[str, TopicSeries] = {}
    for topic, (times, messages) in buckets.items():
        if not times:
            continue
        order = np.argsort(np.asarray(times, dtype=np.int64), kind="stable")
        series[topic] = TopicSeries(
            topic=topic,
            times_ns=np.asarray(times, dtype=np.int64)[order],
            messages=tuple(messages[int(i)] for i in order),
        )

    for topic in required:
        if topic not in series:
            raise IngestError(f"ingest_topic_missing:{topic}")
    return series


def grid_ticks(start_ns: int, end_ns: int, hz: float) -> np.ndarray:
    """在 ``[start_ns, end_ns]`` 上铺一条 ``hz`` 的等间隔时间网格。

    返回逐 tick 的纳秒时间戳；tick 序号就是数组下标，因此天然连续
    （``validate_episode`` 要求 truth 的 tick 不能跳步）。
    """

    if hz <= 0.0:
        raise IngestError(f"ingest_grid_rate_invalid:{hz}")
    if end_ns <= start_ns:
        raise IngestError(f"ingest_grid_window_empty:{start_ns}:{end_ns}")
    step_ns = 1e9 / float(hz)
    n = int(np.floor((end_ns - start_ns) / step_ns)) + 1
    if n < 2:
        raise IngestError(f"ingest_grid_too_short:{n}")
    return (start_ns + np.round(np.arange(n) * step_ns)).astype(np.int64)


def zoh_index(times_ns: np.ndarray, grid_ns: np.ndarray) -> tuple[np.ndarray, int]:
    """零阶保持对齐：每个网格点取**不晚于它**的最后一个样本。

    返回 ``(索引数组, 前置外推的网格点数)``。网格起点早于该话题第一条消息时只能
    用第一条外推，这类点会被计数并写进 meta，不做静默处理。
    """

    if times_ns.shape[0] == 0:
        raise IngestError("ingest_series_empty")
    index = np.searchsorted(times_ns, grid_ns, side="right") - 1
    leading = int(np.count_nonzero(index < 0))
    return np.clip(index, 0, times_ns.shape[0] - 1).astype(np.int64), leading


def first_index_at_or_after(times_ns: np.ndarray, when_ns: int) -> int | None:
    """网格上第一个不早于 ``when_ns`` 的下标；越界返回 ``None``。"""

    position = int(np.searchsorted(times_ns, when_ns, side="left"))
    return None if position >= times_ns.shape[0] else position
