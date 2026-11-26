"""CLI 与重打分：synth -> judge -> aggregate 全链路。

最关键的一条是**重打分**：规则改版后不用重跑仿真，直接对已有日志再判一次，
新旧结论并存在各自的 ``reports/<judge_hash>.json`` 里，历史结论不会被悄悄覆盖。
"""

from __future__ import annotations

import json
import pathlib

import pytest
import yaml

from vtla_bench.benchmark import __main__ as cli
from vtla_bench.benchmark import episode as ep
from vtla_bench.benchmark import report as rp
from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark import synthetic as sy
from vtla_bench.benchmark.judge import JUDGE_VERSION, judge, judge_hash


def test_synth_judge_aggregate_round_trip(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    assert cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)]) == 0
    assert cli.main(["synth", "--case", "touch_only", "--out", str(run)]) == 0
    assert cli.main(["judge", str(run)]) == 0
    assert cli.main(["aggregate", str(run)]) == 0

    leaderboard = json.loads((run / "leaderboard.json").read_text(encoding="utf-8"))
    assert leaderboard["leaderboard_schema"] == rp.LEADERBOARD_SCHEMA
    summary = (run / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# O6-BBT /")
    assert "失败分布" in summary or "任务" in summary


def test_validate_accepts_a_freshly_recorded_episode(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    episode = next(run.glob("episode_*"))
    assert cli.main(["validate", str(episode)]) == 0


def test_validate_rejects_a_polluted_observation(tmp_path: pathlib.Path) -> None:
    import numpy as np

    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    episode = next(run.glob("episode_*"))
    with np.load(episode / ep.ARRAYS_FILE, allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    arrays["obs_object_pose"] = np.zeros((arrays["obs_capture_tick"].shape[0], 7), np.float32)
    np.savez(episode / ep.ARRAYS_FILE, **arrays)
    assert cli.main(["validate", str(episode)]) == 1


def test_report_lands_under_the_episode_with_a_judge_hash_name(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    cli.main(["judge", str(run)])
    episode = next(run.glob("episode_*"))
    reports = sorted((episode / "reports").glob("*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["report_schema"] == rp.REPORT_SCHEMA
    assert payload["judge_hash"] == reports[0].stem
    assert payload["judge_version"] == JUDGE_VERSION
    assert payload["rule_version"] == "0.2.0-draft"


def test_rescoring_is_bit_identical(tmp_path: pathlib.Path) -> None:
    """同日志同规则包判两次必须逐位一致，否则"可重打分"这句话不成立。"""

    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_two_balls", "--out", str(run)])
    episode = next(run.glob("episode_*"))

    cli.main(["judge", str(run)])
    first = (next((episode / "reports").glob("*.json"))).read_bytes()
    cli.main(["judge", str(run)])
    second = (next((episode / "reports").glob("*.json"))).read_bytes()
    assert first == second


def test_a_new_rule_bundle_writes_a_second_report_side_by_side(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """规则改版不覆盖旧结论：两版报告以各自的 judge_hash 并存。"""

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for path in sp.PROFILE_DIR.glob("*.yaml"):
        (profiles / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    data = yaml.safe_load((profiles / "rules_0.2.0-draft.yaml").read_text(encoding="utf-8"))
    data["rule_version"] = "0.2.1-test"
    data["checkers"]["lift_clear"]["min_lift_m"] = 0.20  # 抬得更高才算抬出
    (profiles / "rules_0.2.1-test.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.setattr(sp, "PROFILE_DIR", profiles)

    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    episode = next(run.glob("episode_*"))

    assert cli.main(["judge", str(run)]) == 0
    assert cli.main(["rescore", str(run), "--rules-bundle", "0.2.1-test"]) == 0

    reports = sorted((episode / "reports").glob("*.json"))
    assert len(reports) == 2, "新规则必须写成另一个文件，不能覆盖旧结论"
    versions = {json.loads(p.read_text(encoding="utf-8"))["rule_version"] for p in reports}
    assert versions == {"0.2.0-draft", "0.2.1-test"}

    verdicts = {
        json.loads(p.read_text(encoding="utf-8"))["rule_version"]: json.loads(
            p.read_text(encoding="utf-8")
        )["S"]
        for p in reports
    }
    # 抬升门槛提到 0.20 m 之后，同一段日志不再算抬出，结论确实翻转了。
    assert verdicts["0.2.0-draft"] == 1
    assert verdicts["0.2.1-test"] == 0


def test_judge_hash_tracks_rules_spec_and_implementation() -> None:
    base = sy.spec_with_verified_occlusion(sp.load_resolved_task("bbt_one"))
    other_task = sy.spec_with_verified_occlusion(sp.load_resolved_task("bbt_two"))
    other_runtime = sy.spec_with_verified_occlusion(
        sp.load_resolved_task("bbt_one", runtime_override="sim_60_30")
    )
    hashes = {judge_hash(base), judge_hash(other_task), judge_hash(other_runtime)}
    assert len(hashes) == 3


def test_judge_refuses_an_invalid_episode_by_default(tmp_path: pathlib.Path) -> None:
    import numpy as np

    from vtla_bench.benchmark.judge import JudgeError

    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    episode = next(run.glob("episode_*"))
    with np.load(episode / ep.TRUTH_FILE, allow_pickle=False) as handle:
        truth = {key: handle[key] for key in handle.files}
    truth["tick"] = truth["tick"] + np.arange(truth["tick"].shape[0])
    np.savez(episode / ep.TRUTH_FILE, **truth)

    record = ep.load_episode(episode)
    spec = sy.spec_with_verified_occlusion(sp.load_resolved_task("bbt_one"))
    with pytest.raises(JudgeError, match="benchmark_episode_invalid"):
        judge(record, spec)

    # --lenient 只记 note，用于诊断而不是发布。
    lenient = judge(record, spec, strict=False)
    assert any(note.startswith("schema:") for note in lenient.notes)
    assert not lenient.leaderboard_eligible


def test_synth_all_generates_the_whole_matrix(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    assert cli.main(["synth", "--case", "all", "--out", str(run)]) == 0
    assert len(list(run.glob("episode_*"))) == len(sy.CASES)


def test_default_profiles_mark_alpha_results_as_pipeline_smoke(tmp_path: pathlib.Path) -> None:
    """遮挡还没审核过，任何结果都只能是链路 smoke，不能支撑触觉结论。"""

    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    record = ep.load_episode(next(run.glob("episode_*")))
    result = judge(record, sp.load_resolved_task("bbt_one"))
    assert "hidden_source_unverified:pipeline-smoke" in result.notes
    assert not result.leaderboard_eligible


# ---------------------------------------------------------------------------
# 编排方（SimService 平台）以子进程调用的参数
# ---------------------------------------------------------------------------


def _batch(root: pathlib.Path) -> pathlib.Path:
    """合成批次布局 ``<batch>/b*/benchmark/episode_*``，外加一个不是 benchmark episode 的 meta.json。"""

    batch = root / "batch"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(batch / "b0" / "benchmark")])
    cli.main(["synth", "--case", "touch_only", "--out", str(batch / "b1" / "benchmark")])
    simple = batch / "b1" / "episodes" / "eval_0000"
    simple.mkdir(parents=True)
    (simple / ep.META_FILE).write_text('{"episode_id": "eval_0000"}', encoding="utf-8")
    return batch


def _judge_lines(output: str) -> list[dict]:
    return [
        json.loads(line[len("JUDGE ") :])
        for line in output.splitlines()
        if line.startswith("JUDGE ")
    ]


def test_judge_and_validate_discover_a_batch_and_reports_dir_keeps_episodes_untouched(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = _batch(tmp_path)
    assert cli.main(["validate", str(batch)]) == 0
    before = {p: ep.content_digest(p) for p in ep.find_episode_dirs(batch)}
    assert len(before) == 2
    # 数据集导出带走的判分证据副本（有 reports、没有数组）不是录制；没有数组也没有报告的是坏录制，仍要被发现
    source = next(iter(before))
    copy, broken = batch / "lerobot/dataset/evaluation/episode_000000", batch / "b001/benchmark/episode_broken"
    for target in (copy, broken):
        target.mkdir(parents=True)
        (target / ep.META_FILE).write_bytes((source / ep.META_FILE).read_bytes())
    (copy / "reports").mkdir()
    assert set(ep.find_episode_dirs(batch)) == {*before, broken}
    broken.joinpath(ep.META_FILE).unlink()
    capsys.readouterr()

    out = tmp_path / "platform_reports"
    assert cli.main(["judge", str(batch), "--reports-dir", str(out)]) == 0
    lines = _judge_lines(capsys.readouterr().out)
    assert {line["passed"] for line in lines} == {True, False}
    for line in lines:
        episode = pathlib.Path(line["episode"])
        assert not (episode / "reports").exists()
        assert ep.content_digest(episode) == before[episode]
        report = pathlib.Path(line["report"])
        assert report.parent.parent == rp.report_base(episode, out)
        assert report.parent.parent.name.startswith(episode.name + "-")
        assert report.name == f"{line['judge_hash']}.json"
        payload = json.loads(report.read_text(encoding="utf-8"))
        assert payload["verdict"]["passed"] is line["passed"]
        assert line["error"] is None


def test_judge_reports_a_bad_episode_and_keeps_going(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = _batch(tmp_path)
    bad = next((batch / "b0" / "benchmark").glob("episode_*"))
    (bad / ep.TRUTH_FILE).unlink()
    assert cli.main(["judge", str(batch)]) == 1
    lines = _judge_lines(capsys.readouterr().out)
    assert [line["error"] is None for line in lines] == [False, True]
    assert cli.main(["judge", str(tmp_path / "empty")]) == 1


def test_rules_list_is_the_whitelist_judge_accepts_by_id_or_path(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["rules", "list", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["schema"] == "evolabs.vtla_bench.rule_bundles.v0"
    bundle = next(row for row in document["bundles"] if row["id"] == "0.2.0-draft")
    assert bundle["version"] == "0.2.0-draft" and bundle["draft"] is True
    assert pathlib.Path(bundle["path"]).is_file()

    run = tmp_path / "run"
    cli.main(["synth", "--case", "perfect_one_ball", "--out", str(run)])
    hashes = []
    for selector in ([], ["--rules-bundle", bundle["id"]], ["--rules-bundle", bundle["path"]]):
        capsys.readouterr()
        assert cli.main(["judge", str(run), *selector]) == 0
        hashes.append(_judge_lines(capsys.readouterr().out)[0]["judge_hash"])
    assert len(set(hashes)) == 1
