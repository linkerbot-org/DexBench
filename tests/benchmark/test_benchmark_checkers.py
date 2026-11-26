"""checker 词表与 attempt 状态机：因果前置、名额绑定、失持与恢复。

合成矩阵在这里被逐条检验。每个用例只回答一个问题：**这条判据能不能被绕过**。
"""

from __future__ import annotations

import copy

import pytest

from vtla_bench.benchmark import checkers as ck
from vtla_bench.benchmark.judge import judge
from vtla_bench.benchmark.spec import load_resolved_task


def _judged(benchmark_episodes, case: str, profile: str | None = None):
    record, spec = benchmark_episodes(case, profile)
    return judge(record, spec), spec


def _outcome(benchmark_episodes, case: str):
    record, spec = benchmark_episodes(case)
    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    outcome.checker_results.extend(ck.run_task_checkers(context, outcome))
    return context, outcome


def _milestones(result, object_uid: str = "ball_0") -> dict[str, bool]:
    return result.per_object[object_uid]["milestones"]


# ---------------------------------------------------------------------------
# 正例
# ---------------------------------------------------------------------------


def test_complete_transfer_walks_the_whole_chain(benchmark_episodes) -> None:
    result, _ = _judged(benchmark_episodes, "perfect_one_ball")
    assert result.success
    milestones = _milestones(result)
    for name in ("touch", "lift_clear", "above_target", "release_in", "settled_in", "commit"):
        assert milestones[name], name


def test_two_balls_bind_separate_delivery_slots(benchmark_episodes) -> None:
    """同款球没有可见身份，UID 只供裁判去重；一次抓取不能顶两个名额。"""

    result, _ = _judged(benchmark_episodes, "perfect_two_balls")
    assert result.success
    assert set(result.per_object) == {"ball_0", "ball_1"}
    for object_uid in ("ball_0", "ball_1"):
        assert _milestones(result, object_uid)["commit"]


def test_shallow_delivery_is_opt_in_and_does_not_change_old_task(benchmark_episodes) -> None:
    original, original_spec = benchmark_episodes("perfect_two_balls")
    record = copy.deepcopy(original)
    record.box_entry("B")["cavity_local"]["z_rim"] = 0.047
    old_context = ck.build_context(record, original_spec)
    shallow_context = ck.build_context(record, load_resolved_task("bbt_two_shallow"))
    for uid in record.object_uids():
        assert not old_context.objects[uid].inside_target[-1]
        assert shallow_context.objects[uid].inside_target[-1]


# ---------------------------------------------------------------------------
# 因果前置
# ---------------------------------------------------------------------------


def test_a_ball_that_rolls_in_by_itself_scores_nothing(benchmark_episodes) -> None:
    """没有合法 LiftClear，后面的落盒判据一律不成立——把球拍进盒子拿不到放置分。"""

    result, _ = _judged(benchmark_episodes, "rolled_in_no_grasp")
    milestones = _milestones(result)
    assert not milestones["touch"]
    assert not milestones["settled_in"]
    assert not milestones["commit"]
    assert result.progress == 0.0
    assert result.primary_failure == "no_contact"


def test_contact_on_the_box_floor_is_not_a_grasp(benchmark_episodes) -> None:
    """两指按住盒底的球算 Caged，但支撑力还在，不构成 LiftClear。"""

    result, _ = _judged(benchmark_episodes, "caged_no_lift")
    milestones = _milestones(result)
    assert milestones["touch"]
    assert not milestones["lift_clear"]
    assert result.primary_failure == "no_lift"

    caged = next(r for r in result.checker_results if r["name"] == "caged")
    assert caged["passed"]


def test_reaching_in_without_touching_gives_no_progress(benchmark_episodes) -> None:
    result, _ = _judged(benchmark_episodes, "no_contact")
    reach = next(r for r in result.checker_results if r["name"] == "reach_inside")
    touch = next(r for r in result.checker_results if r["name"] == "touch")
    assert reach["passed"], "指腹确实进了内腔"
    assert not touch["passed"]
    assert result.progress == 0.0


def test_a_sliding_ball_is_not_held(benchmark_episodes) -> None:
    """Held 只看掌系相对位移，不看抓型：球在手里滑了 4 cm 就不算握住。"""

    result, _ = _judged(benchmark_episodes, "slide_no_hold")
    assert _milestones(result)["touch"]
    assert not _milestones(result)["lift_clear"]


# ---------------------------------------------------------------------------
# 失持、撤销与恢复
# ---------------------------------------------------------------------------


def test_dropping_in_transit_invalidates_the_attempt(benchmark_episodes) -> None:
    """曾经抬出去过不算数：保留进度归零，历史最好留在 P_peak 里。"""

    result, _ = _judged(benchmark_episodes, "transit_drop")
    assert not _milestones(result)["lift_clear"]
    assert result.progress == 0.0
    assert result.progress_peak > 0.0
    assert result.primary_failure == "transport_loss"


def test_regrasp_builds_a_fresh_chain(benchmark_episodes) -> None:
    """第一个 attempt 失持作废，第二个必须从头建链——旧证据不复用。"""

    _context, outcome = _outcome(benchmark_episodes, "regrasp")
    attempts = outcome.per_object["ball_0"]
    assert len(attempts) >= 2
    assert [a.attempt_id for a in attempts] == sorted(a.attempt_id for a in attempts)

    first, last = attempts[0], attempts[-1]
    assert first.invalid_reason == "slip"
    assert not first.active
    assert last.committed
    assert last.milestones["touch"] > (first.invalidated_at or 0)

    result, _ = _judged(benchmark_episodes, "regrasp")
    assert result.success
    assert result.metrics["regrasp_count"]["value"] >= 1


def test_slip_threshold_comes_from_the_rule_bundle(benchmark_episodes) -> None:
    record, spec = benchmark_episodes("transit_drop")
    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    slipped = [a for a in outcome.attempts if a.invalid_reason == "slip"]
    assert slipped
    expected = spec.steps(spec.rules.number("attempts.slip_break_s"))
    assert expected == ck.AttemptMachine(context).slip_steps


@pytest.mark.parametrize("over_target", [True, False])
def test_v3_high_free_release_is_legal_only_over_target(tmp_path, benchmark_rules_v3, over_target):
    from vtla_bench.benchmark import synthetic as sy
    from vtla_bench.benchmark.episode import load_episode

    old_spec = load_resolved_task("bbt_one")
    spec = benchmark_rules_v3(old_spec)
    builder = sy.EpisodeBuilder(spec, duration_s=4.7)
    sy.script_transfer(
        builder, "ball_0", "right", timing=sy.TransferTiming(lift_height=1.30),
        target_xy=(0.0 if over_target else 0.25, 0.0),
    )
    pads = set(builder.pad_actor.values())
    for contact in builder._contacts:
        if contact.actor_a in pads or contact.actor_b in pads:
            contact.t1 = min(contact.t1, 2.3)
    path = builder.build(tmp_path, episode_uuid="high_release", policy_seed=0)
    record = load_episode(path)
    result = judge(record, spec)
    attempt = result.per_object["ball_0"]["attempts"][0]
    if over_target:
        assert result.success
        assert attempt["invalid_reason"] == ""
        assert result.per_object["ball_0"]["milestones"]["release_in"]
        old_result = judge(record, old_spec)
        assert not old_result.success
        assert old_result.per_object["ball_0"]["attempts"][0]["invalid_reason"] == "slip"
    else:
        assert not result.success
        assert attempt["invalid_reason"] == "slip"


def test_v3_still_requires_a_grasp_before_delivery(benchmark_episodes, benchmark_rules_v3):
    record, spec = benchmark_episodes("rolled_in_no_grasp")
    result = judge(record, benchmark_rules_v3(spec))
    assert not result.success
    assert result.progress == 0.0


# ---------------------------------------------------------------------------
# 终局判据
# ---------------------------------------------------------------------------


def test_all_done_requires_the_policy_to_keep_acting(benchmark_episodes) -> None:
    """验证窗里停止下发动作等于提前退出，不算完成。"""

    result, _ = _judged(benchmark_episodes, "policy_stops_early")
    assert not result.success
    done = next(r for r in result.checker_results if r["name"] == "all_done")
    assert done["reason"] == "policy_stopped_before_verification"
    # 进度照常保留：动作停了不代表球没送到。
    assert result.progress == pytest.approx(1.0)


@pytest.mark.parametrize(
    "field,limit", (("body_linear_velocity", 0.05), ("body_angular_velocity", 1.0))
)
def test_final_verification_must_still_be_settled(benchmark_episodes, field, limit):
    record, spec = benchmark_episodes("perfect_one_ball")
    record = copy.deepcopy(record)
    index = record.object_entry("ball_0")["body_index"]
    record.truth[field][-1, index, 0] = limit + 0.01
    result = judge(record, spec)
    assert not result.success
    assert result.primary_failure == "unsettled_at_verification"
    assert result.metrics["time_to_complete_s"]["value"] is None


def test_partial_delivery_scores_half(benchmark_episodes) -> None:
    result, _ = _judged(benchmark_episodes, "timeout_partial")
    assert not result.success
    assert result.progress == pytest.approx(0.5)
    assert result.metrics["chain_length"]["value"] == 1


def test_gentle_release_of_an_already_resting_ball_has_no_impact(benchmark_episodes) -> None:
    """缓慢松手时球早就压在盒底，读到的是静置支撑力，冲量应当是 0 而不是积分值。"""

    record, spec = benchmark_episodes("perfect_one_ball")
    context = ck.build_context(record, spec)
    outcome = ck.AttemptMachine(context).run()
    attempt = next(a for a in outcome.attempts if a.committed)
    assert ck.first_impact_impulse(context, attempt) == pytest.approx(0.0)


def test_task_checkers_only_run_when_the_task_lists_them(benchmark_episodes) -> None:
    _, outcome = _outcome(benchmark_episodes, "perfect_one_ball")
    names = {r.name for r in outcome.checker_results}
    assert {"reach_inside", "all_done"} <= names
    # bbt_one 不含这几条，跑了才是错的。
    assert names.isdisjoint({"exact_count", "hand_sequence", "force_budget", "gentle_release"})


# ---------------------------------------------------------------------------
# 多 runtime profile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ["lab_240_30", "sim_60_15_diagnostic", "sim_60_30"])
def test_verdicts_survive_a_change_of_control_rate(benchmark_episodes, profile: str) -> None:
    """同一段剧本换控制节拍后，结果判定不变；只有可分辨性的提示会变。"""

    result, spec = _judged(benchmark_episodes, "perfect_one_ball", profile)
    assert result.success
    assert result.progress == pytest.approx(1.0)
    if spec.runtime.physics_hz < 240:
        assert any(n.startswith("timing_resolution_coarse") for n in result.notes)


def test_non_lockstep_profile_is_diagnostic_only(benchmark_episodes) -> None:
    """观测比控制快就不满足"一次观测换一次动作"，结果不与主榜混排。"""

    result, _ = _judged(benchmark_episodes, "perfect_one_ball", "sim_60_15_diagnostic")
    assert result.success
    assert not result.leaderboard_eligible
    assert "runtime_not_lockstep:diagnostic_board_only" in result.notes
