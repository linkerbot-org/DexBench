"""SimService 录制产物的兼容性验收。

两仓不互相 import 源码，只在 ``evolabs.vtla_bench.episode.v0`` 这份落盘格式上对接。
``tests/data/recording_contract_sample/`` 是 SimService 侧录制端产出的一整集（同一份拷贝
在 SimService 的 ``tests/data/recording_contract_sample/`` 有逐字节 golden 测试守着）。
这里负责另一半：评测层必须读得懂、校验零错误、判得出结果。

这条红了说明录制端与判定端的格式口径分叉了——要么样例该随格式变更一起更新，要么录制端
写出了判不了的日志。两种都不能靠改这里的断言绕过去。
"""

from __future__ import annotations

import pathlib

import pytest

from vtla_bench.benchmark import judge, load_episode, load_resolved_task, validate_episode
from vtla_bench.benchmark.episode import EPISODE_SCHEMA

SAMPLE = pathlib.Path(__file__).resolve().parents[1] / "data" / "recording_contract_sample"


@pytest.fixture(scope="module")
def record():
    if not (SAMPLE / "meta.json").is_file():
        pytest.fail(f"recording_contract_sample_missing:{SAMPLE}")
    return load_episode(SAMPLE)


def test_sample_is_readable_and_self_describing(record):
    assert record.meta["episode_schema"] == EPISODE_SCHEMA
    assert record.status == "completed"
    # 节拍由仿真如实自报，不是从规格抄回去的；判定据此才有意义。
    runtime = record.meta["runtime"]
    assert runtime["runtime_profile_id"] == "lab_240_30"
    assert runtime["physics_hz"] == 240
    assert runtime["control_decimation"] == runtime["obs_period_ticks"] == 8
    assert record.dt == pytest.approx(1.0 / 240.0)


def test_sample_validates_against_its_task_spec(record):
    spec = load_resolved_task(record.meta["task_id"], runtime_override="lab_240_30")
    # 录制端自报的节拍/任务与规格对得上——解耦之后这道交叉校验才不是空转。
    assert validate_episode(record, spec) == []


def test_sample_is_judgeable(record):
    spec = load_resolved_task(record.meta["task_id"], runtime_override="lab_240_30")
    result = judge(record, spec)
    assert result.task_id == record.meta["task_id"]
    assert result.grade in {"verified_ok", "unverified", "violated"}
    assert isinstance(result.score, float)
    # 判据链真的跑起来了：抓到、抬出盒口都留下了进度。
    assert result.progress > 0.0
    # 规则包身份由判分给出，不由录制声明。
    assert result.rule_version == spec.rules.version
    assert record.meta["rule_version"] is None
