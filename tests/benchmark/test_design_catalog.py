import json

from vtla_bench.benchmark.__main__ import main
from vtla_bench.benchmark.design_catalog import benchmark_catalog
from vtla_bench.benchmark.scenes import available_scene_tasks
from vtla_bench.benchmark.seed_suites import load_seed_suite


def test_catalog_lists_yellow_ball_and_every_scene_task_with_tactile_design(capsys):
    assert main(["catalog", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document == json.loads(json.dumps(benchmark_catalog()))
    ids = [task["task_id"] for task in document["tasks"]]
    assert ids == ["yellow_ball_asset_random_v2", *available_scene_tasks()]
    for task in document["tasks"]:
        assert task["tactile"]["why"] and task["tactile"]["shortcut_blockers"]
        assert any(metric["tactile"] for metric in task["metrics"].values())
        assert abs(sum(task["stage_weights"].values()) - 1) < 1e-9


def test_catalog_tactile_conditions_and_frozen_seed_suite():
    document = benchmark_catalog()
    conditions = {row["id"]: row for row in document["conditions"]["tactile"]}
    assert {"intact", "masked"} <= set(conditions)
    assert (conditions["noise_l2"]["factor"], conditions["noise_l2"]["level"]) == ("noise", "L2")
    assert {"layout", "lighting", "mass_friction"} <= {row["id"] for row in document["conditions"]["ood_factors"]}
    (suite,) = [row for row in document["seed_suites"] if row["id"] == "yellow_ball_ballrand_y_v1"]
    quick, formal, release = (suite["tiers"][name] for name in ("quick", "formal", "release"))
    assert (len(quick), len(formal), len(release)) == (10, 30, 50)
    assert set(quick) <= set(formal) <= set(release)
    raw = load_seed_suite("yellow_ball_ballrand_y_v1")
    strata = [raw["seeds"][seed]["stratum"] for seed in formal]
    assert {name: strata.count(name) for name in set(strata)} == {"near": 10, "mid": 10, "far": 10}
