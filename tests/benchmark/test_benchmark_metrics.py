"""指标目录：来源标注、空窗口语义与单调性。

最重要的一条：**空窗口返回 null 并给出原因，不把"没接触过"当成"接触得很好"**。
一个从未触球的策略不能在力柔和度上拿满分。
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark.judge import judge

TRUTH_ONLY = {
    "grasp_force_mean_n",
    "grasp_force_p95_n",
    "grasp_force_peak_n",
    "palm_frame_drift_max_m",
    "release_height_m",
    "first_impact_impulse_ns",
    "max_penetration_m",
    "contact_exposure_ratio",
}


def _metrics(benchmark_episodes, case: str) -> dict:
    record, spec = benchmark_episodes(case)
    return judge(record, spec).metrics


def test_every_metric_carries_its_envelope(benchmark_episodes) -> None:
    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    assert metrics
    for name, entry in metrics.items():
        assert set(entry) == {
            "value",
            "unit",
            "source",
            "window",
            "support_n",
            "missing_reason",
            "rule_version",
        }, name
        assert entry["source"] in ("truth", "obs", "act", "act+truth", "act+obs"), name
        assert entry["rule_version"] == "0.2.0-draft"


def test_truth_derived_metrics_are_labelled_truth(benchmark_episodes) -> None:
    """来源标注不是装饰：它决定了这个数能不能出现在策略观测里。"""

    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    for name in TRUTH_ONLY & set(metrics):
        assert metrics[name]["source"] == "truth", name


def test_empty_window_returns_null_with_a_reason(benchmark_episodes) -> None:
    """从未触球的一集，力指标必须是 null + never_held，不是 0 也不是满分。"""

    metrics = _metrics(benchmark_episodes, "no_reach")
    for name in ("grasp_force_mean_n", "grasp_force_p95_n", "palm_frame_drift_max_m"):
        assert metrics[name]["value"] is None, name
        assert metrics[name]["missing_reason"] == "never_held", name
        assert metrics[name]["support_n"] == 0, name


def test_time_to_first_contact_is_right_censored(benchmark_episodes) -> None:
    """没摸到就是右删失，不能拿"耗时 0 秒"去和真的摸到的策略比。"""

    metrics = _metrics(benchmark_episodes, "no_reach")
    entry = metrics["time_to_first_contact_s"]
    assert entry["value"] is None
    assert entry["missing_reason"] == "right_censored_no_contact"


def test_completion_time_is_missing_for_a_failure(benchmark_episodes) -> None:
    metrics = _metrics(benchmark_episodes, "touch_only")
    assert metrics["time_to_complete_s"]["value"] is None
    assert metrics["time_to_complete_s"]["missing_reason"] == "not_successful"


def test_successful_episode_reports_force_and_release_quality(benchmark_episodes) -> None:
    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    assert metrics["grasp_force_p95_n"]["value"] > 0.0
    assert metrics["grasp_force_p95_n"]["support_n"] > 0
    assert metrics["release_height_m"]["value"] is not None
    assert metrics["time_to_first_contact_s"]["value"] > 0.0
    assert metrics["contact_to_lift_s"]["value"] > 0.0


def test_contact_exposure_is_diagnostic_only(benchmark_episodes) -> None:
    """定时脚本也能刷高接触占比，所以它只能叫接触暴露率，不能叫触觉使用度。"""

    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    entry = metrics["contact_exposure_ratio"]
    assert 0.0 < entry["value"] < 1.0
    assert entry["source"] == "truth"


def test_closure_onset_needs_a_hand_joint_map(benchmark_episodes) -> None:
    """合手起点从 act 的屈曲通道推；没有通道映射就报缺失，不猜。"""

    import copy

    record, spec = benchmark_episodes("perfect_one_ball")
    entry = judge(record, spec).metrics["closure_onset_right_s"]
    assert entry["source"] == "act"
    assert entry["value"] is not None

    # fixture 的 record 是跨用例共享的，改动必须落在副本上。
    stripped = copy.copy(record)
    stripped.meta = dict(record.meta)
    stripped.meta["action"] = {"mode": "joint_position_abs", "hand_joint_indices": {}}
    without_map = judge(stripped, spec).metrics["closure_onset_right_s"]
    assert without_map["value"] is None
    assert without_map["missing_reason"] == "no_hand_joint_index_map"


def test_sensor_health_reports_capture_rate_and_saturation(benchmark_episodes) -> None:
    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    assert metrics["obs_capture_rate"]["value"] == pytest.approx(1.0, abs=0.01)
    assert metrics["obs_transport_valid_ratio"]["value"] == pytest.approx(1.0)
    assert metrics["tactile_saturation_ratio"]["value"] == pytest.approx(0.0)


def test_jerk_uses_the_observation_rate_without_filtering(benchmark_episodes) -> None:
    """滤波会把控制抖动抹掉，而那正是要看的东西。"""

    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    entry = metrics["joint_jerk_rms_rad_s3"]
    assert entry["source"] == "obs"
    assert entry["value"] is not None


def test_gentle_release_quality_is_monotone_in_release_height(tmp_path) -> None:
    """释放得越高，q_release 必须非增。这是指标单调性门（交付计划 §12.2）。"""

    from vtla_bench.benchmark import scoring as sc

    good = sp.load_resolved_task("bbt_one").rules.number("scoring.quality.release_height.good")
    bad = sp.load_resolved_task("bbt_one").rules.number("scoring.quality.release_height.bad")
    heights = np.linspace(good, bad, 8)
    values = [sc.q_curve(float(h), good, bad) for h in heights]
    assert all(a >= b for a, b in itertools.pairwise(values))


def test_force_quality_is_monotone_in_grip_force() -> None:
    from vtla_bench.benchmark import scoring as sc

    rules = sp.load_resolved_task("bbt_one").rules
    good = rules.number("scoring.quality.force_p95.good")
    bad = rules.number("scoring.quality.force_p95.bad")
    forces = np.linspace(good, bad * 1.5, 10)
    values = [sc.q_curve(float(f), good, bad) for f in forces]
    assert all(a >= b for a, b in itertools.pairwise(values))


def test_slip_and_regrasp_counts_track_the_attempt_machine(benchmark_episodes) -> None:
    dropped = _metrics(benchmark_episodes, "transit_drop")
    assert dropped["slip_count"]["value"] >= 1

    clean = _metrics(benchmark_episodes, "perfect_one_ball")
    assert clean["slip_count"]["value"] == 0
    assert clean["regrasp_count"]["value"] == 0

    again = _metrics(benchmark_episodes, "regrasp")
    assert again["regrasp_count"]["value"] >= 1


def test_wall_contact_impulse_is_reported_not_forbidden(benchmark_episodes) -> None:
    """指腹碰盒壁是允许的，但必须报出来。"""

    metrics = _metrics(benchmark_episodes, "no_contact")
    entry = metrics["wall_contact_impulse_ns"]
    assert entry["value"] > 0.0
    assert entry["source"] == "truth"


def test_full_manipulation_diagnostics_distinguish_contact_transport_and_settling(
    benchmark_episodes,
):
    metrics = _metrics(benchmark_episodes, "perfect_one_ball")
    for name in (
        "time_to_stable_grasp_s",
        "unsupported_hold_longest_s",
        "lift_to_target_s",
        "transport_object_path_m",
        "release_to_settle_s",
        "post_commit_stable_s",
    ):
        assert metrics[name]["value"] is not None, name
        assert metrics[name]["support_n"] > 0, name
    assert metrics["contact_pad_count_peak"]["value"] >= 2
    assert 0 < metrics["transport_path_directness"]["value"] <= 1
    assert 0 <= metrics["transport_held_ratio"]["value"] <= 1
    assert metrics["final_target_edge_margin_m"]["value"] > 0
    assert 0 < metrics["time_to_complete_s"]["value"] < metrics["episode_duration_s"]["value"]


def test_diagnostic_dimensions_preserve_peak_and_retained_evidence(benchmark_episodes):
    record, spec = benchmark_episodes("transit_drop")
    result = judge(record, spec)
    detail = result.as_dict()["diagnostics"]
    assert len(detail["dimensions"]) == 7
    entries = [metric for group in detail["dimensions"] for metric in group["metrics"]]
    assert len(entries) == len({entry["id"] for entry in entries}) == 60
    assert all(entry["value"] == result.metrics[entry["id"]]["value"] for entry in entries)
    lifted = next(stage for stage in detail["stages"] if stage["id"] == "lift_clear")
    assert lifted["ever_reached"] and not lifted["retained"]
    assert lifted["evidence"][0]["attempt_id"] is not None
    assert detail["protocol"]["checkers"] == spec.rules.data["checkers"]


def test_unreached_phases_do_not_receive_perfect_quality(benchmark_episodes):
    metrics = _metrics(benchmark_episodes, "no_reach")
    for name in (
        "time_to_stable_grasp_s",
        "unsupported_hold_longest_s",
        "contact_pad_count_mean",
        "lift_to_target_s",
        "transport_held_ratio",
        "release_to_settle_s",
        "post_commit_stable_s",
    ):
        assert metrics[name]["value"] is None, name
        assert metrics[name]["missing_reason"], name
    assert metrics["stable_grasp_duration_s"]["value"] == 0
    assert metrics["final_target_center_error_xy_m"]["value"] > 0


def test_regrasp_does_not_duplicate_force_samples(benchmark_episodes):
    from vtla_bench.benchmark import checkers as ck

    record, spec = benchmark_episodes("regrasp")
    context = ck.build_context(record, spec)
    expected = sum(
        int(np.logical_or.reduce(list(s.held.values())).sum()) for s in context.objects.values()
    )
    result = judge(record, spec)
    assert result.metrics["regrasp_count"]["value"] > 0
    assert result.metrics["grasp_force_p95_n"]["support_n"] == expected


def test_first_lift_duration_stays_with_its_own_attempt(benchmark_episodes):
    from vtla_bench.benchmark import checkers as ck
    from vtla_bench.benchmark import metrics as mx

    record, spec = benchmark_episodes("perfect_one_ball")
    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    first = ck.Attempt(1, next(iter(context.objects)), "right", 5, milestones={"touch": 5})
    second = ck.Attempt(
        2, first.object_uid, "right", 50, milestones={"touch": 50, "lift_clear": 100}
    )
    outcome.attempts = [first, second]
    metrics = mx._search_metrics(context, outcome, spec.rules.version)
    assert metrics["contact_to_lift_s"]["value"] == pytest.approx(50 * context.dt)
    assert metrics["time_to_first_contact_s"]["value"] == pytest.approx(5 * context.dt)


def test_unknown_penetration_and_unrecorded_wall_times_are_missing(benchmark_episodes):
    import copy

    record, spec = benchmark_episodes("perfect_one_ball")
    record = copy.deepcopy(record)
    record.meta["runtime"]["penetration_verified"] = False
    record.arrays["act_request_wall_time_s"][:] = 0
    record.arrays["act_response_wall_time_s"][:] = 0
    metrics = judge(record, spec).metrics
    for key, reason in (
        ("max_penetration_m", "penetration_not_verified"),
        ("policy_wall_latency_s", "wall_time_not_recorded"),
        ("policy_wall_latency_p95_s", "wall_time_not_recorded"),
    ):
        assert metrics[key]["value"] is None
        assert metrics[key]["missing_reason"] == reason


def test_closure_does_not_accept_an_unobserved_hold_window(benchmark_episodes):
    import copy

    from vtla_bench.benchmark import checkers as ck
    from vtla_bench.benchmark import metrics as mx

    record, spec = benchmark_episodes("perfect_one_ball")
    record = copy.deepcopy(record)
    record.arrays["act_requested_q"][:] = 0
    channels = record.meta["action"]["hand_joint_indices"]["right"]
    record.arrays["act_requested_q"][-1, channels] = 0.2
    assert mx.closure_onset(ck.build_context(record, spec), "right") is None
    missing = judge(record, spec).metrics["closure_onset_right_s"]
    assert missing["value"] is None
    assert missing["missing_reason"] == "closure_onset_not_observed"


def test_tracking_uses_post_action_observation_not_input_state():
    from types import SimpleNamespace

    from vtla_bench.benchmark import metrics as mx

    arrays = {
        "obs_capture_tick": np.array([0, 8, 16]),
        "obs_q_rad": np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]]),
        "act_applied_tick": np.array([1, 9, 17]),
        "act_accepted_q": np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]),
    }
    context = SimpleNamespace(record=SimpleNamespace(arrays=arrays))
    metrics = mx._execution_metrics(context, "test")
    assert metrics["next_observation_target_rmse_rad"]["value"] == 0
    assert metrics["post_action_observation_pairs"]["value"] == 2
    assert metrics["next_observation_target_rmse_rad"]["source"] == "act+obs"


def test_short_observation_path_and_irregular_jerk_are_not_conflated(benchmark_episodes):
    import copy

    from vtla_bench.benchmark import checkers as ck
    from vtla_bench.benchmark import metrics as mx

    record, spec = benchmark_episodes("perfect_one_ball")
    record = copy.deepcopy(record)
    record.arrays["obs_capture_tick"][2:] += 1
    metrics = mx._efficiency_metrics(ck.build_context(record, spec), spec.rules.version)
    assert metrics["joint_jerk_rms_rad_s3"]["value"] is None
    assert metrics["joint_jerk_rms_rad_s3"]["missing_reason"] == "irregular_observation_intervals"
    assert metrics["joint_path_length_rad"]["value"] is not None


def test_terminal_observation_is_in_capture_opportunity_denominator():
    from types import SimpleNamespace

    from vtla_bench.benchmark import metrics as mx

    spec = sp.load_resolved_task("bbt_one")
    period = spec.runtime.obs_period_ticks
    arrays = {
        "obs_capture_tick": np.array([0, period, 2 * period]),
        "obs_tactile_counts": np.zeros((3, 2, 5, 10, 4), dtype=np.uint8),
    }
    context = SimpleNamespace(
        record=SimpleNamespace(arrays=arrays), spec=spec, n_steps=2 * period + 1, dt=spec.dt
    )
    metrics = mx._sensor_health_metrics(context, spec.rules.version)
    assert metrics["obs_capture_rate"]["value"] == 1
