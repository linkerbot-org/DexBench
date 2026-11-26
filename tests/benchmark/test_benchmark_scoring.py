"""计分：保留进度、质量因子、硬门槛与 G 的三种取值。

守两条线：**完整合法成功永远高于"前几步漂亮"**，以及**证据不足不给分**。
阈值成对检验（short / sustained / spike），确保测的是阈值而不是某个恰好通过的数字。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtla_bench.benchmark import checkers as ck
from vtla_bench.benchmark import scoring as sc
from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark import synthetic as sy
from vtla_bench.benchmark.judge import judge


def _judged(benchmark_episodes, case: str):
    record, spec = benchmark_episodes(case)
    return judge(record, spec)


# ---------------------------------------------------------------------------
# 计分公式
# ---------------------------------------------------------------------------


def test_score_formula_matches_the_rule_bundle() -> None:
    spec = sp.load_resolved_task("bbt_one")
    w_s = spec.rules.number("scoring.weights.success")
    w_p = spec.rules.number("scoring.weights.progress")
    w_q = spec.rules.number("scoring.weights.quality")
    assert w_s + w_p + w_q == pytest.approx(1.0)

    full = sc.episode_score(True, 1.0, 1.0, sc.G_VERIFIED, spec)
    assert full == pytest.approx(100.0)


def test_arm_to_arm_contact_is_a_forbidden_collision(tmp_path) -> None:
    from vtla_bench.benchmark.episode import load_episode

    spec = sp.load_resolved_task("bbt_one")
    builder = sy.EpisodeBuilder(spec, duration_s=4, hands=("right", "left"))
    sy.CASES["no_reach"].build(builder)
    builder.contact(
        sy._ContactSpec(0.1, 1.0, builder.link_actor["right"], builder.link_actor["left"], 100.0)
    )
    path = builder.build(tmp_path, episode_uuid="arm_collision", policy_seed=0)
    result = judge(load_episode(path), spec)
    assert result.grade == sc.G_VIOLATED
    assert any(v["kind"] == "forbidden_collision" for v in result.violations)


def test_uncalibrated_separation_is_not_a_proven_penetration(benchmark_episodes) -> None:
    import copy

    record, spec = benchmark_episodes("penetration_spike")
    record = copy.copy(record)
    record.meta = copy.deepcopy(record.meta)
    record.meta["runtime"]["penetration_verified"] = False
    result = judge(record, spec)
    assert result.grade == sc.G_UNVERIFIED
    assert not any("penetration" in v["kind"] for v in result.violations)


def test_legal_free_release_does_not_become_a_slip(tmp_path) -> None:
    from vtla_bench.benchmark.episode import load_episode

    spec = sp.load_resolved_task("bbt_one")
    builder = sy.EpisodeBuilder(spec, duration_s=4.7)
    sy.script_transfer(builder, "ball_0", "right")
    pads = set(builder.pad_actor.values())
    for contact in builder._contacts:
        if contact.actor_a in pads or contact.actor_b in pads:
            contact.t1 = min(contact.t1, 2.6)
    path = builder.build(tmp_path, episode_uuid="free_release", policy_seed=0)
    result = judge(load_episode(path), spec)
    assert result.success
    assert not result.per_object["ball_0"]["attempts"][0]["invalid_reason"]


def test_a_complete_success_always_beats_a_pretty_prefix() -> None:
    """合法未成功最高只能到 30 分，成功最低也有 90 分——两段不重叠。"""

    spec = sp.load_resolved_task("bbt_one")
    best_failure = sc.episode_score(False, 1.0, None, sc.G_VERIFIED, spec)
    worst_success = sc.episode_score(True, 1.0, 0.0, sc.G_VERIFIED, spec)
    assert best_failure <= 30.0 + 1e-9
    assert worst_success >= 90.0 - 1e-9
    assert worst_success > best_failure


def test_quality_only_counts_on_success() -> None:
    """Q 不能代替任务完成：失败集给再高的柔和度也是 0 分那一档。"""

    spec = sp.load_resolved_task("bbt_one")
    assert sc.episode_score(False, 0.5, 1.0, sc.G_VERIFIED, spec) == pytest.approx(
        sc.episode_score(False, 0.5, None, sc.G_VERIFIED, spec)
    )


def test_hard_violation_zeroes_the_score() -> None:
    spec = sp.load_resolved_task("bbt_one")
    assert sc.episode_score(True, 1.0, 1.0, sc.G_VIOLATED, spec) == 0.0


def test_unverified_has_no_score_at_all() -> None:
    """证据不足时给一个数字反而会被当成成绩，所以返回 None。"""

    spec = sp.load_resolved_task("bbt_one")
    assert sc.episode_score(True, 1.0, 1.0, sc.G_UNVERIFIED, spec) is None


@pytest.mark.parametrize("case,deduction", [
    ("overforce_sustained", 10.0), ("overforce_short", 0.0), ("overforce_spike", 10.0),
])
def test_v3_overforce_thresholds_deduct_without_hard_gate(
    benchmark_episodes, benchmark_rules_v3, case, deduction
):
    record, old_spec = benchmark_episodes(case)
    result = judge(record, benchmark_rules_v3(old_spec))
    assert result.grade == sc.G_VERIFIED
    assert result.primary_failure not in {"object_overforce", "object_overforce_spike"}
    assert result.scorecard["safety_deduction"] == deduction
    assert result.score == pytest.approx(max(0, result.scorecard["unpenalized_value"] - deduction))
    assert result.scorecard["value"] == result.score
    assert all(v["category"] == "operation_limit" for v in result.violations)


def test_operation_penalties_deduplicate_categories_and_cap(benchmark_rules_v3):
    import copy
    from dataclasses import replace

    spec = benchmark_rules_v3(sp.load_resolved_task("bbt_one"))
    violations = [
        sc.Violation(kind, tick, category="operation_limit")
        for tick, kind in enumerate([
            "object_overforce", "object_overforce_spike", "object_overforce",
            "pad_wall_overforce", "pad_wall_impulse",
        ])
    ]
    penalties = sc.operation_penalties(violations, spec)
    assert penalties["deduction"] == 20.0
    assert [len(c["events"]) for c in penalties["categories"]] == [3, 2]
    data = copy.deepcopy(spec.rules.data)
    data["scoring"]["operation_limits"]["categories"].update({
        "extra_one": ["extra_one"], "extra_two": ["extra_two"],
    })
    spec = replace(spec, rules=replace(spec.rules, data=data))
    violations.extend(sc.Violation(k, 0, category="operation_limit") for k in ["extra_one", "extra_two"])
    assert sc.operation_penalties(violations, spec)["deduction"] == 30.0
    assert sc.episode_score(False, 0.05, None, sc.G_VERIFIED, spec, safety_deduction=10) == 0.0


@pytest.mark.parametrize("case", ["penetration_sustained", "penetration_spike", "knock_out", "illegal_action"])
def test_v3_keeps_real_hard_violations(benchmark_episodes, benchmark_rules_v3, case):
    record, spec = benchmark_episodes(case)
    result = judge(record, benchmark_rules_v3(spec))
    assert result.grade == sc.G_VIOLATED
    assert not result.success
    assert result.score == result.scorecard["value"] == 0.0


@pytest.mark.parametrize("verified", [True, False])
def test_v3_success_with_force_excess_keeps_safety_coverage(tmp_path, benchmark_rules_v3, verified):
    from vtla_bench.benchmark.episode import load_episode

    spec = sy.spec_with_verified_occlusion(benchmark_rules_v3(sp.load_resolved_task("bbt_one")))
    builder = sy.EpisodeBuilder(spec, duration_s=4.7)
    sy.script_transfer(builder, "ball_0", "right", grip_force_n=25.0)
    path = builder.build(tmp_path, episode_uuid="success_overforce", policy_seed=0)
    record = load_episode(path)
    record.meta["runtime"]["penetration_verified"] = verified
    result = judge(record, spec)
    assert result.success
    assert result.grade == (sc.G_VERIFIED if verified else sc.G_UNVERIFIED)
    assert result.primary_failure is None
    assert {v["kind"] for v in result.violations} == {"object_overforce", "object_overforce_spike"}
    assert result.scorecard["safety_deduction"] == 10.0
    assert result.scorecard["value"] == pytest.approx(result.scorecard["unpenalized_value"] - 10)
    if verified:
        assert result.score == result.scorecard["value"]
    else:
        assert result.score is None and not result.leaderboard_eligible
        assert result.scorecard["status"] == "provisional"


def test_v3_pad_wall_limits_deduct_without_hiding_events(tmp_path, benchmark_rules_v3):
    from vtla_bench.benchmark.episode import load_episode

    spec = benchmark_rules_v3(sp.load_resolved_task("bbt_one"))
    builder = sy.EpisodeBuilder(spec, duration_s=4.7)
    sy.script_transfer(builder, "ball_0", "right")
    builder.contact(sy._ContactSpec(0.8, 0.9, next(iter(builder.pad_actor.values())), builder.box_a_wall, 12.0))
    path = builder.build(tmp_path, episode_uuid="pad_wall_limits", policy_seed=0)
    result = judge(load_episode(path), spec)
    assert result.success and result.grade == sc.G_VERIFIED
    assert {v["kind"] for v in result.violations} == {"pad_wall_overforce", "pad_wall_impulse"}
    assert result.scorecard["safety_deduction"] == 10.0


@pytest.mark.parametrize("close_offset_s,status,deduction", [
    (0.2, "touch_then_motion", 0.0),
    (-0.2, "motion_before_touch", 10.0),
    (None, "no_motion_after_touch", 0.0),
])
def test_touch_before_close_only_deducts_motion_before_touch(
    benchmark_episodes, close_offset_s, status, deduction
):
    """手指指令相对首次触觉读数的先后：摸到后才动不扣分，摸到前就动扣一类。"""

    import copy
    from dataclasses import replace

    record, spec = benchmark_episodes("perfect_one_ball")
    rules = sp.load_rule_bundle("0.3.1-draft")
    spec = replace(
        spec, rules=rules,
        spec_sha256=sp.spec_sha256(spec.task, rules, spec.runtime, spec.sensor, spec.scene),
    )
    record = copy.copy(record)
    record.arrays = dict(record.arrays)
    touch = ck.touch_before_close(ck.build_context(record, spec), "right")["touch_tick"]
    requested = np.zeros_like(record.arrays["act_requested_q"])
    if close_offset_s is not None:
        closing = record.arrays["act_applied_tick"] * record.dt >= touch * record.dt + close_offset_s
        requested[closing] = 0.5
    record.arrays["act_requested_q"] = record.arrays["act_accepted_q"] = requested

    assert ck.touch_before_close(ck.build_context(record, spec), "right")["status"] == status
    result = judge(record, spec)
    assert result.grade == sc.G_VERIFIED
    assert result.scorecard["safety_deduction"] == deduction
    assert [p["id"] for p in result.scorecard["safety_penalties"]] == (
        ["touch_before_close"] if deduction else []
    )
    assert result.metrics["touch_to_hand_motion_right_s"]["missing_reason"] == (
        "" if status == "touch_then_motion" else status
    )


def test_q_curve_is_monotone_and_clipped() -> None:
    assert sc.q_curve(8.0, 8.0, 20.0) == pytest.approx(1.0)
    assert sc.q_curve(20.0, 8.0, 20.0) == pytest.approx(0.0)
    assert sc.q_curve(4.0, 8.0, 20.0) == pytest.approx(1.0), "好于参考也只封顶在 1"
    assert sc.q_curve(30.0, 8.0, 20.0) == pytest.approx(0.0)
    assert sc.q_curve(14.0, 8.0, 20.0) > sc.q_curve(16.0, 8.0, 20.0)
    assert sc.q_curve(None, 8.0, 20.0) is None


# ---------------------------------------------------------------------------
# 保留进度
# ---------------------------------------------------------------------------


def test_milestone_weights_sum_to_one() -> None:
    spec = sp.load_resolved_task("bbt_one")
    total = sum(spec.rules.number(f"scoring.milestone_weights.{name}") for name in sp.MILESTONES)
    assert total == pytest.approx(1.0)


def test_retained_progress_drops_when_a_lifted_ball_is_dropped(benchmark_episodes) -> None:
    """曾放好又打翻不得分。P 归零，P_peak 留下曾经到过的高度。"""

    result = _judged(benchmark_episodes, "transit_drop")
    assert result.progress == 0.0
    assert result.progress_peak == pytest.approx(0.30)


def test_progress_is_the_fraction_of_required_objects(benchmark_episodes) -> None:
    result = _judged(benchmark_episodes, "timeout_partial")
    assert result.progress == pytest.approx(0.5)


def test_exploration_gets_at_most_one_pending_touch(benchmark_episodes) -> None:
    """绑定名额前的探索只给一次 Touch 分，摸十个球也不能刷成十份进度。"""

    result = _judged(benchmark_episodes, "touch_only")
    weight = sp.load_resolved_task("bbt_one").rules.number("scoring.pending_touch_weight")
    assert result.progress == pytest.approx(weight)


def test_peak_progress_never_stitches_invalidated_results(benchmark_episodes) -> None:
    """P_peak 每个时刻完整重算一次，不把不同时刻的失效成果拼起来。"""

    record, spec = benchmark_episodes("regrasp")
    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    progress = sc.retained_progress(context, outcome)
    assert progress.progress_peak == pytest.approx(progress.progress)
    assert progress.progress == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 硬门槛：成对阈值
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("overforce_sustained", sc.G_VIOLATED),
        ("overforce_short", sc.G_VERIFIED),
        ("overforce_spike", sc.G_VIOLATED),
        ("penetration_sustained", sc.G_VIOLATED),
        ("penetration_short", sc.G_VERIFIED),
        ("penetration_spike", sc.G_VIOLATED),
    ],
)
def test_threshold_pairs(benchmark_episodes, case: str, expected: str) -> None:
    """同样的幅度、不同的持续时长，结论必须相反——否则测的不是阈值。"""

    assert _judged(benchmark_episodes, case).grade == expected


def test_knocking_the_ball_off_the_table_outranks_every_other_label(benchmark_episodes) -> None:
    result = _judged(benchmark_episodes, "knock_out")
    assert result.grade == sc.G_VIOLATED
    assert result.primary_failure == "object_out_of_bounds"
    assert result.score == 0.0


def test_nonfinite_action_is_an_illegal_action_not_a_retry(benchmark_episodes) -> None:
    """动作非法直接策略失败，不重采：否则策略可以靠发 NaN 退出难例。"""

    result = _judged(benchmark_episodes, "illegal_action")
    assert result.grade == sc.G_VIOLATED
    assert result.primary_failure == "action_nonfinite"
    assert any(v["category"] == "illegal_action" for v in result.violations)


def test_contact_impulse_budget_is_per_event_not_per_episode() -> None:
    """整集累加会让一次长时间轻贴攒出假违规；要拦的是撞击。"""

    import numpy as np

    steps = np.zeros(100)
    steps[10:60] = 0.002  # 一次 50 步的轻贴，总量 0.1
    peak, start = sc.max_event_impulse(steps, merge_gap_steps=3)
    assert peak == pytest.approx(0.1)
    assert start == 10

    steps[70:72] = 0.05  # 一次短促的重击，总量 0.1
    peak_two, _ = sc.max_event_impulse(steps, merge_gap_steps=3)
    assert peak_two == pytest.approx(0.1)


def test_events_separated_by_a_short_gap_are_merged() -> None:
    import numpy as np

    steps = np.zeros(50)
    steps[10] = 0.03
    steps[12] = 0.03  # 间隔 1 步，小于合并间隔
    peak, _ = sc.max_event_impulse(steps, merge_gap_steps=3)
    assert peak == pytest.approx(0.06)

    peak_split, _ = sc.max_event_impulse(steps, merge_gap_steps=0)
    assert peak_split == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# 安全证据
# ---------------------------------------------------------------------------


def test_unknown_actor_makes_the_episode_unverified(benchmark_episodes) -> None:
    """身份解析不出来的高力接触点意味着"没发现违规"这句话没有依据。"""

    result = _judged(benchmark_episodes, "unknown_actor")
    assert result.grade == sc.G_UNVERIFIED
    assert result.score is None
    assert not result.leaderboard_eligible
    # 集内其余判定照常：这一集只是不进正式榜，不是判不了。
    assert result.success
    assert result.progress == pytest.approx(1.0)


def test_incomplete_collision_coverage_makes_the_episode_unverified(benchmark_episodes) -> None:
    result = _judged(benchmark_episodes, "coverage_gap")
    assert result.grade == sc.G_UNVERIFIED
    assert "collision_coverage_unverified" in result.safety_coverage["notes"]


def test_contact_overflow_is_a_platform_fault_not_a_policy_failure(benchmark_episodes) -> None:
    result = _judged(benchmark_episodes, "contact_overflow")
    assert result.grade == sc.G_UNVERIFIED
    assert result.n_platform_faults == 1
    assert result.n_policy_faults == 0
    assert result.primary_failure == "contact_buffer_overflow"


def test_box_displacement_reports_not_applicable_for_a_static_box(benchmark_episodes) -> None:
    """两个纸盒目前只有 CollisionAPI，撞盒没有位移证据，只能报 n/a。"""

    record, spec = benchmark_episodes("perfect_one_ball")
    context = ck.build_context(record, spec)
    disturbance = ck.box_disturbance(context)
    assert not disturbance["source"]["available"]
    assert not disturbance["target"]["available"]
    # 位移判据豁免，但接触力阈值仍然生效。
    coverage = sc.safety_coverage(context)
    assert coverage["box_pose_exempt"]
    assert coverage["verified"]


# ---------------------------------------------------------------------------
# 失败归因
# ---------------------------------------------------------------------------


def test_failure_priority_puts_hard_violation_first(benchmark_episodes) -> None:
    result = _judged(benchmark_episodes, "overforce_sustained")
    assert result.primary_failure == "object_overforce"
    kinds = [f["kind"] for f in result.all_failures]
    assert "no_lift" in kinds, "其余标签仍要出现在 all_failures 里"


def test_attribution_reports_how_far_the_run_ever_got(benchmark_episodes) -> None:
    """抬起来又掉了是 transport_loss，不是 no_contact——归因看曾经走到哪一步。"""

    assert _judged(benchmark_episodes, "transit_drop").primary_failure == "transport_loss"


def test_release_before_lifting_is_never_credited(benchmark_episodes) -> None:
    result = _judged(benchmark_episodes, "rolled_in_no_grasp")
    assert result.progress == 0.0
    assert result.primary_failure == "no_contact"


def test_episode_score_is_deterministic(benchmark_episodes) -> None:
    """同日志同规则包判两次必须逐位一致，否则重打分毫无意义。"""

    record, spec = benchmark_episodes("perfect_two_balls")
    first = judge(record, spec).as_dict()
    second = judge(record, spec).as_dict()
    assert first == second


@pytest.mark.parametrize("case", ["perfect_two_balls", "knock_out"])
def test_verdict_is_derived_from_s_and_primary_failure(benchmark_episodes, case: str) -> None:
    """平台统一读 ``verdict``：passed 恒为 bool 且等于 S==1，失败时 reason 取主失败原因。"""

    report = _judged(benchmark_episodes, case).as_dict()
    passed = report["S"] == 1
    assert report["verdict"] == {
        "passed": passed,
        "status": "passed" if passed else "failed",
        "reason": None if passed else report["primary_failure"],
    }
    assert case != "knock_out" or report["verdict"]["reason"] == "object_out_of_bounds"
