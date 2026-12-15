"""5-dimension OOD generalization scoring, subtask funnels, and CLI tests."""

from __future__ import annotations

import json
import math
import pathlib

import pytest
from scene_fixtures import fixture as scene_fixture

from vtla_bench.benchmark import __main__ as cli
from vtla_bench.benchmark.design_catalog import benchmark_catalog
from vtla_bench.benchmark.generalization import (
    CANONICAL_DIMENSIONS,
    FUNNEL_STAGES,
    GeneralizationError,
    aggregate_subtask_funnel,
    generalization_markdown,
    load_generalization_profile,
    retention_ratio,
    subtask_funnel_from_report,
    summarize_gate_report,
    summarize_generalization_runs,
)
from vtla_bench.benchmark.scenes.judge import judge_scene


def _bbt_report(
    *,
    success: bool = False,
    passed_checkers: tuple[str, ...] = (),
    progress: float = 0.0,
    outcome: str | None = None,
    episode_uuid: str | None = None,
    attempt_index: int = 0,
    task_id: str | None = None,
) -> dict:
    row = {
        "S": 1 if success else 0,
        "success": success,
        "P": 1.0 if success else progress,
        "P_peak": 1.0 if success else progress,
        "checker_evidence": [{"name": name, "passed": True} for name in passed_checkers],
        "attempt_index": attempt_index,
        "retry_count": attempt_index,
    }
    if outcome is not None:
        row["outcome"] = outcome
    if episode_uuid is not None:
        row["episode_uuid"] = episode_uuid
    if task_id is not None:
        row["task_id"] = task_id
    return row


def test_profile_and_catalog_expose_all_five_dimensions_and_seven_scenes() -> None:
    prof = load_generalization_profile()
    assert set(prof["dimensions"]) == set(CANONICAL_DIMENSIONS)
    assert math.isclose(sum(d["weight"] for d in prof["dimensions"].values()), 1.0, abs_tol=1e-9)

    cat = benchmark_catalog()
    gen = cat["generalization"]
    for task_id in (
        "yellow_ball_asset_random_v2",
        "s1_grasp_slip_recovery",
        "s2_inhand_reorient",
        "s3_blind_insertion",
        "s4_bimanual_screw",
        "s5_tactile_handover",
        "s6_vbd_cup_stack",
        "s7_vbd_blind_ball_grasp",
    ):
        assert task_id in gen["tasks"]


def test_retention_ratio_and_nonfinite_guard() -> None:
    assert retention_ratio(0.6, 0.8) == pytest.approx(0.75)
    assert retention_ratio(1.0, 0.5) == pytest.approx(1.0)
    assert retention_ratio(0.5, 0.0) is None
    assert retention_ratio(0.5, None) is None
    assert retention_ratio(0.5, float("nan")) is None
    assert retention_ratio(float("inf"), 0.5) is None


def test_subtask_funnel_monotonic_for_bbt_and_all_seven_scenes(tmp_path: pathlib.Path) -> None:
    bbt_flags = subtask_funnel_from_report(_bbt_report(passed_checkers=("lift_clear",)))
    assert bbt_flags == {
        "L1_approach": True,
        "L2a_touch": True,
        "L2_grasp": True,
        "L3_lift": True,
        "L4_place": False,
    }

    for task_id in (
        "s1_grasp_slip_recovery",
        "s2_inhand_reorient",
        "s3_blind_insertion",
        "s4_bimanual_screw",
        "s5_tactile_handover",
    ):
        payload = judge_scene(scene_fixture(task_id, tmp_path / task_id)).as_dict()
        flags = subtask_funnel_from_report(payload)
        assert all(flags[stage] for stage in FUNNEL_STAGES), task_id

    for task_id, stages in (
        ("s6_vbd_cup_stack", {"grasp": {"passed": True}, "nest": {"passed": True}, "release": {"passed": True}}),
        ("s7_vbd_blind_ball_grasp", {"reach_inside": {"passed": True}, "touch": {"passed": True}, "settle": {"passed": True}}),
    ):
        flags = subtask_funnel_from_report(
            {"report_schema": "evolabs.vtla_bench.scene_report.v1", "task_id": task_id, "outcome": "passed", "stages": stages}
        )
        assert all(flags[stage] for stage in FUNNEL_STAGES), task_id

    partial_s7 = {
        "report_schema": "evolabs.vtla_bench.scene_report.v1",
        "task_id": "s7_vbd_blind_ball_grasp",
        "outcome": "failed",
        "success": False,
        "stages": {
            "reach_inside": {"passed": True},
            "touch": {"passed": True},
            "grasp": {"passed": False},
        },
    }
    assert subtask_funnel_from_report(partial_s7) == {
        "L1_approach": True,
        "L2a_touch": True,
        "L2_grasp": False,
        "L3_lift": False,
        "L4_place": False,
    }

    agg = aggregate_subtask_funnel([partial_s7, _bbt_report(success=True)])
    assert agg["counts"]["L2a_touch"] == 2
    assert agg["counts"]["L4_place"] == 1
    assert agg["primary_stage_bottleneck"] == "L2_grasp"


def test_summarize_runs_factor_dedup_fail_closed_and_retry_accounting() -> None:
    runs = {
        "id": [
            _bbt_report(success=True, episode_uuid="ep-1", attempt_index=1),
            _bbt_report(outcome="platform_fault", episode_uuid="ep-1", attempt_index=0),
            _bbt_report(success=True, episode_uuid="ep-2"),
            _bbt_report(outcome="policy_fault", episode_uuid="ep-3"),
            _bbt_report(outcome="platform_fault", episode_uuid="ep-4"),
        ],
        "ood.target_rot": [_bbt_report(success=True), _bbt_report(success=False)],
        "ood.target_tilt": [_bbt_report(success=False), _bbt_report(success=False)],
        "ood.source_tilt": [_bbt_report(success=True)],
    }
    summary = summarize_generalization_runs(runs)
    # ID has 3 scored episodes (ep-1 pass, ep-2 pass, ep-3 policy_fault); ep-4 platform_fault excluded.
    assert summary["scenarios"]["id"]["n_episodes"] == 3
    assert summary["scenarios"]["id"]["success_rate"] == pytest.approx(2 / 3)
    assert summary["closed_loop_probe_score"] == pytest.approx(1.0)
    assert summary["denominator_coverage"] < 1.0
    assert summary["fail_closed_denominator_score"] < summary["generalization_denominator_score"]
    json.dumps(summary, allow_nan=False)
    assert "GeneralizationDenominatorScore" in generalization_markdown(summary)

    with pytest.raises(GeneralizationError, match="generalization_missing_denominator_conditions"):
        summarize_generalization_runs(runs, strict_coverage=True)


def test_planned_scene_gate_report_isolated_from_w4_denominator(tmp_path: pathlib.Path) -> None:
    gate = {
        "task": "s1_grasp_slip_recovery",
        "distributions": {
            "id": {"episodes": 2, "successes": 2},
            "ood.tactile_perturb": {"episodes": 2, "successes": 2},
        },
    }
    summary = summarize_gate_report(gate)
    assert summary["present_denominator_conditions"] == []
    assert summary["scenarios"]["ood.tactile_perturb"]["evaluation_role"] == "planned"

    gate_file = tmp_path / "gate.json"
    out_json = tmp_path / "gen.json"
    out_md = tmp_path / "gen.md"
    gate_file.write_text(
        json.dumps(
            {
                "distributions": {
                    "id": {"episodes": 4, "successes": 4},
                    "ood.target_rot": {"episodes": 4, "successes": 2},
                }
            }
        ),
        encoding="utf-8",
    )
    rc = cli.main(
        ["generalization", "--gate-report", str(gate_file), "--out-json", str(out_json), "--out-md", str(out_md)]
    )
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["scenarios"]["ood.target_rot"]["retention_vs_id"] == pytest.approx(0.5)
    assert out_md.is_file()
