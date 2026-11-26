"""触觉扰动响应的金标向量回归（评测侧）。

扰动参数生成在本仓，效果实现在仿真侧。在线逐帧施加与本仓的实现必须逐位一致；两仓不互相
import 源码，所以这条一致性由 ``tests/data/tactile_response_golden/`` 守着，两边各自断言
自己的实现重现同一份输出。

这条红了说明响应链口径变了——那要两仓同时更新金标，不能单边改断言。
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from vtla_bench.benchmark import perturb as pb

GOLDEN = pathlib.Path(__file__).resolve().parents[1] / "data" / "tactile_response_golden"


@pytest.fixture(scope="module")
def golden():
    conditions = json.loads((GOLDEN / "conditions.json").read_text(encoding="utf-8"))
    with np.load(GOLDEN / "vectors.npz") as data:
        vectors = {key: data[key] for key in data.files}
    return conditions, vectors


def test_streaming_runner_reproduces_golden_vectors(golden):
    conditions, vectors = golden
    shape = tuple(conditions["taxel_shape"])
    period = int(conditions["ticks_per_frame"])

    assert conditions["factors"], "golden vector set is empty"
    for key in conditions["factors"]:
        runner = pb.TactileConditionRunner.from_manifest(
            conditions["instances"][key], ticks_per_frame=period, shape=shape
        )
        rng = np.random.default_rng(int(conditions["input_seed"]))
        for frame in range(int(conditions["n_frames"])):
            counts = rng.integers(0, 256, size=shape, dtype=np.uint8)
            result = runner.step(counts, capture_tick=frame * period)
            assert np.array_equal(result.counts, vectors[f"{key}/out"][frame]), f"{key}:{frame}"
            assert result.arrival_tick == int(vectors[f"{key}/arrival"][frame]), f"{key}:{frame}"
            assert result.transport_valid == bool(vectors[f"{key}/valid"][frame]), f"{key}:{frame}"


def test_golden_conditions_match_this_repo_generator(golden):
    """金标里的条件块必须是本仓 perturb 现在还会生成的那一份。"""

    conditions, _ = golden
    secret = str(conditions["split_secret"])
    for key, instance in conditions["instances"].items():
        regenerated = pb.tactile_condition_manifest(
            str(instance["task_id"]), str(instance["factor"]), str(instance["level"]),
            int(instance["instance_index"]), split_secret=secret,
        )
        assert regenerated["condition"] == instance["condition"], key
        assert int(regenerated["env_seed"]) == int(instance["env_seed"]), key
