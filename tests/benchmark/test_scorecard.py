import copy

import pytest

from vtla_bench.benchmark.judge import judge


@pytest.mark.parametrize("scenario", ["perfect_one_ball", "regrasp", "transit_drop", "no_reach"])
def test_scorecard_components_follow_existing_score_without_recovering_lost_progress(
    benchmark_episodes, scenario
):
    record, spec = benchmark_episodes(scenario)
    result = judge(record, spec)
    card = result.scorecard
    assert sum(c["value"] for c in card["subtasks"]) == pytest.approx(100 * result.progress)
    assert sum(c["maximum"] for c in card["subtasks"]) == 100
    assert card["unpenalized_value"] == pytest.approx(
        sum(c["value"] or 0 for c in card["components"])
    )
    assert 0 <= card["value"] <= 100
    assert card["value"] == result.score


def test_unverified_safety_has_provisional_score_but_no_official_score(benchmark_episodes):
    record, spec = benchmark_episodes("perfect_one_ball")
    record = copy.deepcopy(record)
    record.meta["runtime"]["penetration_verified"] = False
    result = judge(record, spec)
    assert result.score is None
    assert result.scorecard["status"] == "provisional"
    assert result.scorecard["value"] >= 90
    assert not result.scorecard["leaderboard_eligible"]


def test_hard_violation_zeroes_display_score_not_stage_evidence(benchmark_episodes):
    record, spec = benchmark_episodes("perfect_one_ball")
    from vtla_bench.benchmark import checkers as ck
    from vtla_bench.benchmark import scoring as sc

    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    progress = sc.retained_progress(context, outcome)
    card = sc.scorecard(
        context,
        outcome,
        progress,
        sc.QualityBreakdown(None),
        success=False,
        grade=sc.G_VIOLATED,
        eligible=False,
    )
    assert card["value"] == 0 and card["status"] == "violated"
    assert card["progress_score"] == 100
    assert card["unpenalized_value"] == 30


def test_missing_success_quality_is_a_lower_bound_not_a_renormalized_full_score(benchmark_episodes):
    from vtla_bench.benchmark import checkers as ck
    from vtla_bench.benchmark import scoring as sc

    record, spec = benchmark_episodes("perfect_one_ball")
    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    card = sc.scorecard(
        context,
        outcome,
        sc.retained_progress(context, outcome),
        sc.QualityBreakdown(None, missing_reason="no_quality_evidence"),
        success=True,
        grade=sc.G_UNVERIFIED,
        eligible=False,
    )
    assert card["value"] == 90 and card["upper_bound"] == 100
    assert card["status"] == "provisional" and card["quality_incomplete"]
    assert card["components"][2]["value"] is None
