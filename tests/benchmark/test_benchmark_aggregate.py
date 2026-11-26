"""统计与汇总：区间估计、按物理实例聚类、缺板不掩盖。

固定样本设计，不做非预注册序贯检验；这里只检验区间估计本身可复现、口径正确。
"""

from __future__ import annotations

import math

import pytest

from vtla_bench.benchmark import aggregate as ag

# ---------------------------------------------------------------------------
# 区间估计
# ---------------------------------------------------------------------------


def test_wilson_ci_matches_published_values() -> None:
    """已知向量：n=100, k=50 的 Wilson 95% 区间约 [0.404, 0.596]（半宽 9.6 pp）。"""

    lo, hi = ag.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)
    assert (hi - lo) / 2 == pytest.approx(0.096, abs=2e-3)


def test_wilson_ci_stays_inside_zero_one_at_the_extremes() -> None:
    """极端比例下正态近似会越界，Wilson 不会——这正是选它的理由。"""

    lo, hi = ag.wilson_ci(0, 30)
    assert lo == 0.0 and 0.0 < hi < 0.2
    lo, hi = ag.wilson_ci(30, 30)
    assert hi == pytest.approx(1.0) and 0.8 < lo < 1.0


def test_wilson_interval_narrows_with_more_samples() -> None:
    narrow = ag.wilson_ci(500, 1000)
    wide = ag.wilson_ci(25, 50)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_normal_quantile_matches_known_values() -> None:
    assert ag._normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert ag._normal_quantile(0.5) == pytest.approx(0.0, abs=1e-9)
    assert ag._normal_quantile(0.995) == pytest.approx(2.575829, abs=1e-4)


# ---------------------------------------------------------------------------
# 聚类 bootstrap
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_is_reproducible() -> None:
    """分析 seed 固定：同一批 report 反复聚合必须得到同一个区间。"""

    values = [0.1 * i for i in range(20)]
    clusters = [i // 2 for i in range(20)]
    first = ag.cluster_bootstrap_ci(values, clusters, n_boot=500)
    second = ag.cluster_bootstrap_ci(values, clusters, n_boot=500)
    assert first == second


def test_clustering_widens_the_interval_versus_treating_rows_as_independent() -> None:
    """同一物理实例的多条指令不是独立样本；按行抽会把区间做窄。"""

    values = [0.0] * 10 + [1.0] * 10
    clustered = [i // 10 for i in range(20)]  # 只有 2 个实例
    independent = list(range(20))  # 假装 20 个实例
    _, lo_c, hi_c = ag.cluster_bootstrap_ci(values, clustered, n_boot=2000)
    _, lo_i, hi_i = ag.cluster_bootstrap_ci(values, independent, n_boot=2000)
    assert (hi_c - lo_c) > (hi_i - lo_i)


def test_bootstrap_mean_is_the_sample_mean() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    mean, _, _ = ag.cluster_bootstrap_ci(values, [0, 0, 1, 1], n_boot=200)
    assert mean == pytest.approx(2.5)


def test_single_cluster_gives_no_bootstrap_interval() -> None:
    mean, lo, hi = ag.cluster_bootstrap_ci([1.0, 2.0], [0, 0], n_boot=100)
    assert mean == pytest.approx(1.5)
    assert math.isnan(lo) and math.isnan(hi)  # NaN：一个实例没法重抽出分布


# ---------------------------------------------------------------------------
# Hoeffding 与配对差
# ---------------------------------------------------------------------------


def test_hoeffding_half_width_matches_the_documented_formula() -> None:
    import math

    n = 25
    lo, hi = ag.hoeffding_ci(0.0, n)
    expected = math.sqrt(2.0 * math.log(2.0 / 0.05) / n)
    assert (hi - lo) / 2 == pytest.approx(expected)


def test_hoeffding_is_more_conservative_than_bootstrap() -> None:
    values = [0.2] * 40
    clusters = [i // 4 for i in range(40)]
    _, lo_b, hi_b = ag.cluster_bootstrap_ci(values, clusters, n_boot=500)
    lo_h, hi_h = ag.hoeffding_ci(0.2, 10)
    assert (hi_h - lo_h) > (hi_b - lo_b)


def test_delta_paired_detects_a_real_difference() -> None:
    """触觉消融 Delta_mask 走这条路：配对逐 episode 对齐，只改被干预的那一项。"""

    treatment = [1.0] * 20
    control = [0.0] * 20
    clusters = [i // 2 for i in range(20)]
    result = ag.delta_paired(treatment, control, clusters, n_boot=500)
    assert result["delta"] == pytest.approx(1.0)
    assert result["excludes_zero"]
    assert result["method"] == "cluster_bootstrap"
    assert result["n_pairs"] == 20


def test_delta_paired_reports_no_effect_when_there_is_none() -> None:
    values = [0.4, 0.6] * 10
    clusters = [i // 2 for i in range(20)]
    result = ag.delta_paired(values, values, clusters, n_boot=500)
    assert result["delta"] == pytest.approx(0.0)
    assert not result["excludes_zero"]


def test_delta_paired_falls_back_to_hoeffding_with_one_cluster() -> None:
    result = ag.delta_paired([1.0, 1.0], [0.0, 0.0], [0, 0])
    assert result["method"] == "hoeffding"


def test_delta_paired_rejects_unaligned_pairs() -> None:
    with pytest.raises(ValueError, match="benchmark_delta_shape_mismatch"):
        ag.delta_paired([1.0, 2.0], [1.0], [0, 1])


def test_robust_score_is_the_retained_fraction() -> None:
    assert ag.robust_score(80.0, [72.0, 68.0]) == pytest.approx(0.875)
    assert ag.robust_score(0.0, [10.0]) is None
    assert ag.robust_score(80.0, []) is None


# ---------------------------------------------------------------------------
# 榜单汇总
# ---------------------------------------------------------------------------


def _report(task_id: str, success: int, score: float, uuid: str, **overrides) -> dict:
    row = {
        "episode_uuid": uuid,
        "task_id": task_id,
        "S": success,
        "P": 1.0 if success else 0.2,
        "Q": 0.8 if success else None,
        "G": "verified_ok",
        "score": score,
        "primary_failure": None if success else "no_lift",
        "leaderboard_eligible": True,
        "n_platform_faults": 0,
        "rule_version": "0.2.0-draft",
        "judge_hash": "deadbeef",
        "notes": [],
    }
    row.update(overrides)
    return row


def test_alpha_leaderboard_is_titled_a_only() -> None:
    """alpha 只有 A 板，标题必须写清楚，CoreScore 不发布。"""

    rows = [_report("bbt_one", 1, 95.0, "a"), _report("bbt_two", 0, 20.0, "b")]
    summary = ag.aggregate_run(rows, board_of_task={"bbt_one": "A", "bbt_two": "A"})
    assert summary.title == "O6-BBT / A only"
    assert summary.core_score is None
    assert summary.boards_missing == ("B", "C")
    assert summary.boards["A"] is not None


def test_core_score_appears_only_when_all_three_boards_have_data() -> None:
    rows = [
        _report("bbt_one", 1, 90.0, "a"),
        _report("bbt_gentle", 1, 60.0, "b"),
        _report("bbt_count", 1, 30.0, "c"),
    ]
    boards = {"bbt_one": "A", "bbt_gentle": "B", "bbt_count": "C"}
    summary = ag.aggregate_run(rows, board_of_task=boards)
    assert summary.core_score == pytest.approx(60.0)
    assert summary.title == "O6-BBT / full"


def test_ineligible_episodes_are_counted_as_diagnostic_not_dropped() -> None:
    rows = [
        _report("bbt_one", 1, 95.0, "a"),
        _report("bbt_one", 1, 95.0, "b", leaderboard_eligible=False, G="unverified"),
    ]
    summary = ag.aggregate_run(rows, board_of_task={"bbt_one": "A"})
    assert summary.n_episodes == 2
    assert summary.n_diagnostic == 1
    assert summary.tasks["bbt_one"].n == 1


def test_failure_distribution_is_reported_per_task() -> None:
    rows = [
        _report("bbt_one", 0, 6.0, "a", primary_failure="no_lift"),
        _report("bbt_one", 0, 6.0, "b", primary_failure="no_lift"),
        _report("bbt_one", 0, 6.0, "c", primary_failure="transport_loss"),
    ]
    summary = ag.aggregate_run(rows, board_of_task={"bbt_one": "A"})
    assert summary.tasks["bbt_one"].failure_distribution == {"no_lift": 2, "transport_loss": 1}
    assert summary.tasks["bbt_one"].success_rate == 0.0


def test_hard_violation_rate_is_reported() -> None:
    rows = [
        _report("bbt_one", 1, 95.0, "a"),
        _report("bbt_one", 0, 0.0, "b", G="violated", primary_failure="penetration"),
    ]
    summary = ag.aggregate_run(rows, board_of_task={"bbt_one": "A"})
    assert summary.tasks["bbt_one"].hard_violation_rate == pytest.approx(0.5)


def test_overlapping_intervals_form_one_statistical_group() -> None:
    """证据不足的相邻名次并列显示，不硬排名次。"""

    entries = [
        ("policy_a", 80.0, (70.0, 90.0)),
        ("policy_b", 78.0, (68.0, 88.0)),
        ("policy_c", 20.0, (15.0, 25.0)),
    ]
    groups = ag.statistical_groups(entries)
    assert groups == [["policy_a", "policy_b"], ["policy_c"]]


def test_aggregation_is_reproducible_across_runs() -> None:
    rows = [_report("bbt_one", i % 2, 90.0 * (i % 2), f"e{i}") for i in range(12)]
    boards = {"bbt_one": "A"}
    first = ag.aggregate_run(rows, board_of_task=boards, n_boot=500).as_dict()
    second = ag.aggregate_run(rows, board_of_task=boards, n_boot=500).as_dict()
    assert first == second


def test_judged_hard_failures_stay_in_denominator(benchmark_episodes) -> None:
    from vtla_bench.benchmark.judge import judge
    from vtla_bench.benchmark.synthetic import spec_with_verified_occlusion

    rows = []
    for case in ("perfect_one_ball", "overforce_spike"):
        record, spec = benchmark_episodes(case)
        rows.append(judge(record, spec_with_verified_occlusion(spec)).as_dict())
    task = ag.aggregate_run(rows, n_boot=100).tasks["bbt_one"]
    assert task.n == 2
    assert task.success_rate == 0.5
    assert task.score_mean == 50.0
    assert task.hard_violation_rate == 0.5
