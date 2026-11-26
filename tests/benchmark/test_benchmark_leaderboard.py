"""一条命令从 episode 目录出榜（交付计划 §3.1 分板、§5 CoreScore、§12.2 自验证门、§13 M6）。

关注四件事：分板不靠人工声明而靠 ``policy_inputs`` 与 profile 事实、CoreScore 缺板时
显式扣发、不过门的提交仍然显示但不排名、同一批输入两次出榜逐位一致。
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from typing import Any

import pytest

from vtla_bench.benchmark import __main__ as cli
from vtla_bench.benchmark import episode as ep
from vtla_bench.benchmark import leaderboard as lb
from vtla_bench.benchmark import report as rp
from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark import synthetic as sy
from vtla_bench.benchmark.judge import judge


def _resolved(task_id: str, *, verified: bool) -> Any:
    spec = sp.load_resolved_task(task_id)
    return sy.spec_with_verified_occlusion(spec) if verified else spec


def _verified_resolver(meta: dict[str, Any]) -> Any:
    """测试用 spec 解析器：合成集是用"遮挡已审核"的规格判的，重打分门必须用同一份。"""

    return _resolved(str(meta["task_id"]), verified=True)


def _plain_resolver(meta: dict[str, Any]) -> Any:
    return _resolved(str(meta["task_id"]), verified=False)


def _make_run(
    root: pathlib.Path,
    name: str,
    case_names: Sequence[str],
    *,
    verified: bool = True,
    policy_inputs: Sequence[str] = ("obs.tactile_counts", "obs.q_rad"),
    policy_name: str | None = None,
    condition: str = "clean",
    baseline: str | None = None,
    tactile_source: str | None = None,
) -> pathlib.Path:
    """造一条提交：合成若干集 -> judge 落报告 -> 按提交身份改写 meta。"""

    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    for index, case_name in enumerate(case_names):
        case = sy.CASES[case_name]
        spec = _resolved(case.task_id, verified=verified)
        path = sy.make_episode(case, run_dir, spec, episode_uuid=f"{name}_{case_name}_{index}")
        rp.write_report(path, judge(ep.load_episode(path), spec))

        meta_path = path / ep.META_FILE
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["policy_inputs"] = list(policy_inputs)
        if policy_name is not None:
            meta["runtime"]["policy_name"] = policy_name
        if baseline is not None:
            meta["runtime"]["baseline"] = baseline
        if tactile_source is not None:
            meta["runtime"]["tactile_source"] = tactile_source
        meta["runtime"]["condition"] = condition
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return run_dir


def _build(run_dirs: Sequence[pathlib.Path], **kwargs: Any) -> lb.Leaderboard:
    kwargs.setdefault("spec_resolver", _verified_resolver)
    kwargs.setdefault("n_boot", 200)
    return lb.build_leaderboard(list(run_dirs), **kwargs)


def test_multiple_report_versions_require_explicit_selection(tmp_path) -> None:
    run = _make_run(tmp_path, "versions", ["perfect_one_ball"])
    directory = next(run.iterdir())
    original = next((directory / "reports").glob("*.json"))
    (original.parent / "other_version.json").write_bytes(original.read_bytes())
    # 报错要列出候选 judge_hash 并提示用 --judge-hash 选定，编排方据此直接修正参数。
    with pytest.raises(
        lb.LeaderboardError, match=r"ambiguous_reports:.*judge_hashes=.*other_version.*--judge-hash"
    ):
        _build([run])
    assert _build([run], judge_hash=original.stem).submissions[0].n_episodes == 1


def _submission(board: lb.Leaderboard, submission_id: str) -> lb.Submission:
    return next(s for s in board.submissions if s.submission_id == submission_id)


@pytest.fixture()
def three_submissions(tmp_path: pathlib.Path) -> pathlib.Path:
    """三条提交：一条正常主榜、一条读真值、一条代理触觉。"""

    root = tmp_path / "runs"
    _make_run(
        root,
        "policy_tactile",
        ["perfect_one_ball", "touch_only"],
        policy_name="vtla_v1",
        policy_inputs=("obs.tactile_counts", "obs.q_rad", "scene.box_prior"),
    )
    _make_run(
        root,
        "policy_privileged",
        ["perfect_one_ball", "touch_only"],
        policy_name="dexgen_script",
        policy_inputs=("obs.q_rad", "ground_truth/object_pose"),
    )
    _make_run(
        root,
        "policy_proxy",
        ["perfect_one_ball"],
        policy_name="proxy_probe",
        tactile_source="proxy",
    )
    return root


# ---------------------------------------------------------------------------
# 分板
# ---------------------------------------------------------------------------


def test_ground_truth_readers_and_proxy_tactile_land_on_diagnostic_boards(
    three_submissions: pathlib.Path,
) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))

    main = _submission(board, "policy_tactile")
    privileged = _submission(board, "policy_privileged")
    proxy = _submission(board, "policy_proxy")

    assert main.board_class == lb.BOARD_MAIN and main.ranked
    assert privileged.board_class == lb.BOARD_PRIVILEGED
    assert "policy_reads_ground_truth" in privileged.diagnostic_reasons
    assert not privileged.ranked
    assert proxy.board_class == lb.BOARD_PROXY
    assert "tactile_source_proxy" in proxy.diagnostic_reasons
    assert not proxy.ranked

    assert board.as_dict()["boards"][lb.BOARD_MAIN] == ["policy_tactile"]


def test_diagnostic_submissions_still_show_numbers(three_submissions: pathlib.Path) -> None:
    """不排名不等于不显示：诊断板照样给出 n 与分数，只是带着理由。"""

    board = _build(sorted(three_submissions.glob("policy_*")))
    privileged = _submission(board, "policy_privileged")
    assert privileged.rows and privileged.rows[0].n == 2
    assert privileged.rows[0].score_mean is not None


def test_policy_identity_comes_from_episode_meta(three_submissions: pathlib.Path) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))
    main = _submission(board, "policy_tactile")
    assert main.policy_name == "vtla_v1"
    assert main.policy_name_source == "episode_meta"
    assert main.condition == "clean"
    assert "obs.tactile_counts" in main.policy_inputs


def test_missing_policy_name_falls_back_to_the_run_dir_with_an_explicit_source(
    tmp_path: pathlib.Path,
) -> None:
    """meta 没写策略名时不猜：退回目录名，并把来源写进榜单。"""

    root = tmp_path / "runs"
    _make_run(root, "anonymous_run", ["perfect_one_ball"])
    board = _build([root / "anonymous_run"])
    submission = _submission(board, "anonymous_run")
    assert submission.policy_name == "anonymous_run"
    assert submission.policy_name_source == "run_dir_name"


def test_unverified_occlusion_marks_the_whole_submission_as_pipeline_smoke(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "runs"
    _make_run(root, "smoke_run", ["perfect_one_ball"], verified=False)
    board = lb.build_leaderboard([root / "smoke_run"], spec_resolver=_plain_resolver, n_boot=200)
    submission = _submission(board, "smoke_run")
    assert submission.pipeline_smoke
    assert "hidden_source_unverified" in submission.diagnostic_reasons
    assert not submission.ranked
    assert "pipeline-smoke/diagnostic" in lb.summary_markdown(board)


# ---------------------------------------------------------------------------
# 主榜与 CoreScore
# ---------------------------------------------------------------------------


def test_main_board_lists_only_release_ready_a_tasks(three_submissions: pathlib.Path) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))
    main = _submission(board, "policy_tactile")
    task_specs = {row.task_id: row.board for row in main.rows}
    assert set(task_specs) <= {"bbt_one", "bbt_two"}
    assert set(task_specs.values()) == {"A"}


def test_core_score_is_withheld_while_b_and_c_are_absent(
    three_submissions: pathlib.Path,
) -> None:
    """B/C 缺席时不是"分低"，而是不发布——标题与字段都要说清楚。"""

    board = _build(sorted(three_submissions.glob("policy_*")))
    main = _submission(board, "policy_tactile")
    assert main.core_score is None
    assert main.core_score_status == "withheld"
    assert main.core_score_withheld_reason == "boards_missing:B,C"
    assert board.title == "O6-BBT / A only"


def test_rows_carry_success_counts_intervals_and_provenance(
    three_submissions: pathlib.Path,
) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))
    row = _submission(board, "policy_tactile").rows[0]
    assert row.n == 2 and row.successes == 1
    assert 0.0 < row.success_ci[0] < row.success_rate < row.success_ci[1] < 1.0
    assert row.failure_distribution == {"no_lift": 1}
    assert row.n_unverified == 0
    assert row.rule_version == "0.2.0-draft"
    assert len(row.judge_hash) == 16
    assert row.suite_version


# ---------------------------------------------------------------------------
# 自验证门
# ---------------------------------------------------------------------------


def _gate(submission: lb.Submission, name: str) -> lb.GateResult:
    return next(gate for gate in submission.gates if gate.name == name)


def test_hold_baseline_passes_when_it_scores_zero(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "runs"
    _make_run(root, "hold", ["no_reach"], policy_name="hold", baseline="hold")
    board = _build([root / "hold"])
    submission = _submission(board, "hold")
    assert _gate(submission, "hold_baseline").status == lb.GATE_PASS
    assert submission.ranked


def test_a_hold_baseline_that_scores_above_zero_fails_the_gate_but_stays_visible(
    tmp_path: pathlib.Path,
) -> None:
    """Hold 拿到分只可能是判定有漏洞。仍然显示，但不排名。"""

    root = tmp_path / "runs"
    _make_run(root, "hold_broken", ["perfect_one_ball"], policy_name="hold", baseline="hold")
    board = _build([root / "hold_broken"])
    submission = _submission(board, "hold_broken")
    gate = _gate(submission, "hold_baseline")
    assert gate.status == lb.GATE_FAIL
    assert gate.detail.startswith("hold_baseline_scored_above_zero:")
    assert "gate_failed:hold_baseline" in submission.diagnostic_reasons
    assert not submission.ranked
    assert submission.rows, "不排名的提交仍然要显示数字"


def test_hold_gate_is_not_applicable_to_ordinary_submissions(
    three_submissions: pathlib.Path,
) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))
    gate = _gate(_submission(board, "policy_tactile"), "hold_baseline")
    assert gate.status == lb.GATE_NOT_APPLICABLE


def test_rescore_and_observation_contract_gates_pass_on_clean_runs(
    three_submissions: pathlib.Path,
) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))
    submission = _submission(board, "policy_tactile")
    assert _gate(submission, "rescore_consistency").status == lb.GATE_PASS
    assert _gate(submission, "rescore_consistency").n_checked == 2
    assert _gate(submission, "observation_contract").status == lb.GATE_PASS


def test_rescore_gate_catches_a_tampered_report(tmp_path: pathlib.Path) -> None:
    """报告被改过就不再逐位一致，这条门就是为此存在的。"""

    root = tmp_path / "runs"
    run_dir = _make_run(root, "tampered", ["perfect_one_ball"])
    report_path = next(run_dir.glob("episode_*/reports/*.json"))
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["score"] = 42.0
    payload["S"] = 0
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    board = _build([run_dir])
    submission = _submission(board, "tampered")
    gate = _gate(submission, "rescore_consistency")
    assert gate.status == lb.GATE_FAIL
    assert gate.detail.startswith("rescore_mismatch:")
    assert not submission.ranked


def test_observation_contract_gate_fails_on_a_polluted_observation(
    tmp_path: pathlib.Path,
) -> None:
    import numpy as np

    root = tmp_path / "runs"
    run_dir = _make_run(root, "polluted", ["perfect_one_ball"])
    episode = next(run_dir.glob("episode_*"))
    with np.load(episode / ep.ARRAYS_FILE, allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    arrays["obs_object_pose"] = np.zeros((arrays["obs_capture_tick"].shape[0], 7), np.float32)
    np.savez(episode / ep.ARRAYS_FILE, **arrays)

    board = _build([run_dir])
    submission = _submission(board, "polluted")
    gate = _gate(submission, "observation_contract")
    assert gate.status == lb.GATE_FAIL
    assert gate.detail.startswith("observation_contract_errors:")
    assert not submission.ranked


# ---------------------------------------------------------------------------
# 统计组
# ---------------------------------------------------------------------------


def test_submissions_with_overlapping_intervals_share_a_statistical_group(
    tmp_path: pathlib.Path,
) -> None:
    """两条一模一样的提交必须并列，不能因为浮点噪声排出先后。"""

    root = tmp_path / "runs"
    _make_run(root, "twin_a", ["perfect_one_ball", "touch_only"], policy_name="twin_a")
    _make_run(root, "twin_b", ["perfect_one_ball", "touch_only"], policy_name="twin_b")
    _make_run(root, "floor", ["no_reach", "no_contact"], policy_name="floor")

    board = _build(sorted(root.glob("*")))
    groups = board.statistical_groups[lb.BOARD_MAIN]["bbt_one"]
    assert groups[0] == ["twin_a", "twin_b"] or groups[0] == ["twin_b", "twin_a"]
    assert groups[-1] == ["floor"]
    assert len(groups) == 2


# ---------------------------------------------------------------------------
# 可序列化与确定性
# ---------------------------------------------------------------------------


def test_leaderboard_json_is_serialisable_without_nan(three_submissions: pathlib.Path) -> None:
    board = _build(sorted(three_submissions.glob("policy_*")))
    text = lb.dumps(board)  # allow_nan=False：出现 NaN 就抛，不产出非法 JSON
    payload = json.loads(text)
    assert payload["leaderboard_schema"] == lb.LEADERBOARD_SCHEMA
    assert payload["title"] == "O6-BBT / A only"


def test_building_the_same_leaderboard_twice_is_bit_identical(
    three_submissions: pathlib.Path,
) -> None:
    runs = sorted(three_submissions.glob("policy_*"))
    first = lb.dumps(_build(runs))
    second = lb.dumps(_build(runs))
    assert first == second
    assert lb.summary_markdown(_build(runs)) == lb.summary_markdown(_build(runs))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_leaderboard_writes_both_artefacts(
    tmp_path: pathlib.Path, three_submissions: pathlib.Path
) -> None:
    out = tmp_path / "board"
    runs = [str(p) for p in sorted(three_submissions.glob("policy_*"))]
    assert cli.main(["leaderboard", *runs, "--out", str(out)]) == 0
    payload = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
    assert payload["leaderboard_schema"] == lb.LEADERBOARD_SCHEMA
    assert {s["submission_id"] for s in payload["submissions"]} == {
        "policy_tactile",
        "policy_privileged",
        "policy_proxy",
    }
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert markdown.startswith("# O6-BBT /")
    assert "自验证门" in markdown


def test_cli_reports_a_run_dir_without_episodes(tmp_path: pathlib.Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["leaderboard", str(empty), "--out", str(tmp_path / "board")]) == 1


def test_named_submission_merges_single_episode_runs(tmp_path: pathlib.Path) -> None:
    """平台的锁步运行一次一集：``--submission NAME=DIR1,DIR2`` 把它们合成一条提交。"""

    run_a = _make_run(tmp_path, "run_a", ["perfect_one_ball"], policy_name=None)
    run_b = _make_run(tmp_path, "run_b", ["touch_only"], policy_name=None)
    board = _build([], submissions=[("model_x", [run_a, run_b])])
    (submission,) = board.submissions
    assert submission.submission_id == "model_x"
    assert submission.n_episodes == 2
    assert submission.policy_name_source == "submission_name"
    with pytest.raises(lb.LeaderboardError, match="duplicate_submission:run_a"):
        _build([run_a], submissions=[("run_a", [run_b])])

    out = tmp_path / "board"
    argv = ["leaderboard", "--submission", f"model_x={run_a},{run_b}", "--out", str(out)]
    assert cli.main(argv) == 0
    payload = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
    assert [s["submission_id"] for s in payload["submissions"]] == ["model_x"]


def test_leaderboard_reads_reports_written_outside_the_episodes(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "immutable"
    for case_name in ("perfect_one_ball", "touch_only"):
        cli.main(["synth", "--case", case_name, "--out", str(run)])
    reports = tmp_path / "platform_reports"
    assert cli.main(["judge", str(run), "--reports-dir", str(reports)]) == 0
    assert not list(run.glob("*/reports"))
    with pytest.raises(lb.LeaderboardError, match="no_reports"):
        _build([run], spec_resolver=_plain_resolver)
    board = _build([run], spec_resolver=_plain_resolver, reports_dir=reports)
    submission = board.submissions[0]
    assert submission.n_episodes == 2
    assert (
        next(g for g in submission.gates if g.name == "rescore_consistency").status == lb.GATE_PASS
    )
