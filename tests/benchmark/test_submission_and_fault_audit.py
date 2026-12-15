"""Submission manifest, source-closure judge hash, retry dedup, and report/JSON tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import tomllib

import pytest
from scene_fixtures import fixture as scene_fixture

from vtla_bench.benchmark import aggregate as ag
from vtla_bench.benchmark import leaderboard as lb
from vtla_bench.benchmark import report as rp
from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark.judge import JUDGE_SOURCE_FILES, judge_hash
from vtla_bench.benchmark.scenes.judge import judge_scene
from vtla_bench.benchmark.scenes.summary import summarize as summarize_scenes
from vtla_bench.benchmark.submission import (
    SUBMISSION_FIELDS,
    SUBMISSION_SCHEMA,
    SubmissionError,
    load_submission_manifest,
    require_suite_version,
)


def _write_manifest(path: pathlib.Path, *, suite_version: str = "vtla-v1@2026-W50") -> dict:
    identity = {
        "image_digest": "sha256:" + "a" * 64,
        "contract_version": "evolabs.vtla.policy.v1",
        "suite_version": suite_version,
        "judge_hash": "b" * 16,
    }
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload = {
        "schema": SUBMISSION_SCHEMA,
        **identity,
        "submission_identity": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "request_sha256": "c" * 64,
        "episode_key": "d" * 64,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_submission_manifest_verification_and_suite_binding(tmp_path: pathlib.Path) -> None:
    manifest_path = tmp_path / "submission.json"
    payload = _write_manifest(manifest_path)
    loaded = load_submission_manifest(manifest_path)
    assert all(loaded[k] == payload[k] for k in SUBMISSION_FIELDS)

    require_suite_version({"episode_uuid": "ep-1", "suite_version": "vtla-v1@2026-W50"}, loaded)
    with pytest.raises(SubmissionError, match="suite_version_mismatch"):
        require_suite_version({"episode_uuid": "ep-1", "suite_version": "vtla-v1@2026-W49"}, loaded)

    bad = dict(payload, submission_identity="0" * 64)
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SubmissionError, match="submission_identity_mismatch"):
        load_submission_manifest(manifest_path)


def test_judge_hash_tracks_source_closure_and_w4_alias_loads() -> None:
    resolved = sp.load_resolved_task("yellow_ball_asset_random_v2_rc1")
    assert resolved.task.task_id == "yellow_ball_asset_random_v2"
    h1 = judge_hash(resolved)
    h2 = judge_hash(resolved)
    assert h1 == h2 and len(h1) == 16
    assert "submission.py" in JUDGE_SOURCE_FILES


def test_retry_dedup_strict_json_and_none_ci_markdown() -> None:
    rows = [
        {
            "episode_uuid": "ep-1",
            "task_id": "bbt_one",
            "judge_hash": "h1",
            "rule_version": "0.3.1-draft",
            "leaderboard_eligible": False,
            "S": 0,
            "P": 0.0,
            "quality": None,
            "score": 0.0,
            "grade": "unverified",
            "outcome": "platform_fault",
            "n_platform_faults": 1,
            "n_policy_faults": 0,
            "attempt_index": 0,
            "retry_count": 0,
            "platform_fault_attempts": 1,
            "primary_failure": "sim_crash",
            "violations": [],
        },
        {
            "episode_uuid": "ep-1",
            "task_id": "bbt_one",
            "judge_hash": "h1",
            "rule_version": "0.3.1-draft",
            "leaderboard_eligible": True,
            "S": 1,
            "P": 1.0,
            "quality": 0.9,
            "score": 95.0,
            "grade": "verified",
            "outcome": "success",
            "n_platform_faults": 0,
            "n_policy_faults": 0,
            "attempt_index": 1,
            "retry_count": 1,
            "platform_fault_attempts": 1,
            "primary_failure": None,
            "violations": [],
        },
    ]
    summary = ag.aggregate_run(rows, n_boot=50)
    assert summary.n_episodes == 1
    assert summary.retry_count == 1
    assert summary.platform_fault_attempts == 1
    assert summary.tasks["bbt_one"].successes == 1
    json.dumps(summary.as_dict(), allow_nan=False)

    assert rp._fmt_ci([None, None]) == "n/a"
    md = rp.summary_markdown(summary)
    assert "重跑 1" in md


def test_scene_retry_dedup_and_policy_fault_score_mean(tmp_path: pathlib.Path) -> None:
    passed = judge_scene(scene_fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    passed["episode_uuid"] = "scene-ep-1"
    passed["attempt_index"] = 1
    passed["retry_count"] = 1
    passed["platform_fault_attempts"] = 1

    superseded = dict(passed, outcome="platform_fault", success=False, attempt_index=0, retry_count=0)
    legacy_pf = dict(
        passed,
        episode_uuid="scene-ep-2",
        outcome="policy_fault",
        success=False,
        attempt_index=0,
        retry_count=0,
        platform_fault_attempts=0,
        score={"value": None, "status": "unscored"},
    )
    groups = summarize_scenes([superseded, passed, legacy_pf])["groups"]
    assert len(groups) == 1
    g = groups[0]
    assert g["recorded"] == 2
    assert g["evaluated"] == 2
    assert g["success_rate"] == pytest.approx(0.5)
    assert g["score_mean"] == pytest.approx(passed["score"]["value"] / 2.0)
    assert g["retry_count"] == 1


def test_pyproject_metadata_and_archive_read_only_guard(tmp_path: pathlib.Path) -> None:
    pyproject = tomllib.loads((pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml").read_text("utf-8"))
    authors = [a.get("name") for a in pyproject["project"]["authors"]]
    assert "Pengfei Wang" in authors
    assert pyproject["project"]["scripts"]["vtla-bench"] == "vtla_bench.benchmark.__main__:main"

    (tmp_path / "leaderboard.json").write_text(json.dumps({"archive_read_only": True}), encoding="utf-8")
    dummy_board = lb.Leaderboard(
        suite="O6-BBT",
        title="t",
        suite_version="0.3.1-draft",
        archive_read_only=False,
        submissions=(),
        statistical_groups={},
        caveats=(),
    )
    with pytest.raises(lb.LeaderboardError, match="archive_read_only"):
        lb.write_leaderboard(dummy_board, tmp_path)
