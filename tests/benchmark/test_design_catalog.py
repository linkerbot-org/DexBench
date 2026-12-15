import json

from vtla_bench.benchmark.__main__ import main
from vtla_bench.benchmark.design_catalog import (
    SCENE_KEY_TO_BENCH_TASK,
    benchmark_catalog,
    build_generalization_catalog,
)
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


def test_catalog_exports_single_source_generalization_across_w4_and_all_seven_scenes():
    assert set(SCENE_KEY_TO_BENCH_TASK.values()) == {
        "yellow_ball_asset_random_v2",
        *available_scene_tasks(),
    }
    gen_doc, _, impl_tasks = build_generalization_catalog([])
    assert impl_tasks == {
        "yellow_ball_asset_random_v2",
        "yellow_ball_asset_random_v2_rc1",
        "yellow_ball_ballrand_y_v1_visible_gen",
    }
    assert gen_doc["version"] == "0.2.0-draft"

    document = benchmark_catalog()
    gen = document["generalization"]
    assert gen["schema"] == "evolabs.vtla_bench.generalization.v0"
    assert gen["suite"] == "VTLA-Generalization-v1"
    assert abs(sum(d["weight"] for d in gen["dimensions"]) - 1.0) < 1e-9
    assert [s["short_title"] for s in gen["funnel_stages"]] == ["入盒", "触球", "稳持", "抬出", "放稳"]

    w4_meta = gen["tasks"]["yellow_ball_asset_random_v2"]
    assert w4_meta["status"] == "implemented"
    assert len(w4_meta["core_conditions"]) == 10
    assert len(w4_meta["variant_conditions"]) == 3
    assert set(w4_meta["probe_conditions"]) == {
        "ood.source_tilt",
        "ood.yellow_sixty",
        "ood.ball_offset_x",
    }

    # S1–S7 全部七场景均在泛化目录中有定义，且在门禁冻结前保持 planned（不混入 FC 主分母）
    for scene_task_id in available_scene_tasks():
        t_meta = gen["tasks"][scene_task_id]
        assert t_meta["status"] == "planned"
        assert t_meta["core_conditions"] == []
        assert len(t_meta["planned_conditions"]) >= 4
        for factor in t_meta["factors"]:
            assert factor["evaluation_role"] == "planned"
            assert factor["core_suite"] is False
            assert factor["title"]

    tasks_by_id = {t["task_id"]: t for t in document["tasks"]}
    assert "generalization" in tasks_by_id["yellow_ball_asset_random_v2"]["dimensions"]
    assert "generalization" not in tasks_by_id["yellow_ball_asset_random_v2"]["planned_dimensions"]
    for scene_id in available_scene_tasks():
        assert "generalization" not in tasks_by_id[scene_id]["dimensions"]
        assert "generalization" in tasks_by_id[scene_id]["planned_dimensions"]

    # 顶层 conditions.ood_factors 中处于激活分母/core_suite 的因子不得挂载 planned 场景任务（如 S1）
    ood_by_id = {row["id"]: row for row in document["conditions"]["ood_factors"]}
    assert set(ood_by_id["tactile_perturb"]["tasks"]) == {
        "yellow_ball_asset_random_v2",
        "yellow_ball_asset_random_v2_rc1",
        "yellow_ball_ballrand_y_v1_visible_gen",
    }
    for row in ood_by_id.values():
        if row.get("evaluation_role") == "benchmark_denominator":
            assert set(row.get("tasks", ())).isdisjoint(set(available_scene_tasks()))
