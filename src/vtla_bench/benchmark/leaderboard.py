"""从 episode 目录出榜（交付计划 §3.1 子榜与诊断板、§5 计分、§12.2 自验证门、§13 M6）。

一个 ``run_dir``（或 ``--submission`` 合并的一组目录）= 一条提交。提交的身份（策略名、条件、``policy_inputs``）只从 episode
``meta.json`` 读，不从目录名猜、也不给默认值兜底：读不到就显式记成 ``unspecified``
并在提交里标出来源，让"这条提交到底是什么"永远可追。

三条分板纪律：

- **读了真值就不进正式榜**。``policy_inputs`` 里出现 ``ground_truth/*``（或 ``truth.*``）
  的提交进 ``Privileged-Diagnostic``，它只是判定上界与链路 smoke，不是能力证据。
- **代理触觉只进诊断板**。``tactile_source: proxy`` 的读数不是被认证的传感器口径。
- **遮挡未审核则整榜是 smoke**。``hidden_source_verified`` 不为 true 时，这条提交的
  任何数字都只说明流水线跑通了，不支撑任何触觉或能力结论。

不过自验证门的提交仍然显示（隐藏失败比展示失败更危险），但不参与排名，
并带上 ``gate_failed:<name>``。
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from . import aggregate as ag
from . import episode as ep
from . import report as rp
from . import spec as sp
from .judge import judge as judge_episode
from .judge import judge_hash as compute_judge_hash
from .submission import (
    SUBMISSION_FIELDS,
    SubmissionError,
    load_submission_manifest,
    require_suite_version,
)

LEADERBOARD_SCHEMA = "evolabs.vtla_bench.leaderboard_multi.v1"
WEEKLY_SUITE = re.compile(r"^(?P<suite>.+)@(?P<year>[0-9]{4})-W(?P<week>[0-9]{2})$")

#: 板名。主榜之外的都是诊断板，两者的数字永远不混在一起比较。
BOARD_MAIN = "Main"
BOARD_PRIVILEGED = "Privileged-Diagnostic"
BOARD_PROXY = "Sensor-Proxy-Diagnostic"

#: 主榜的子榜集合（§3.1）。alpha 期只有 A 有数据，B/C 缺席时 CoreScore 显式扣发。
MAIN_BOARDS = ("A", "B", "C")

#: 主榜只列 A 板任务，且任务本身必须 ``release_ready``。
MAIN_BOARD_IDS = ("A",)

#: ``policy_inputs`` 里代表"读了裁判私有真值"的命名空间。
PRIVILEGED_INPUT_ROOTS = ("ground_truth", "truth")

GATE_PASS = "pass"
GATE_FAIL = "fail"
GATE_NOT_APPLICABLE = "not_applicable"
GATE_SKIPPED = "skipped"

#: 提交级 spec 解析器：``meta -> ResolvedTaskSpec``。测试与重放可以注入自己的解析器。
SpecResolver = Callable[[dict[str, Any]], Any]


class LeaderboardError(RuntimeError):
    """出榜前提不满足（目录里没有 episode、没有报告等）。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateResult:
    """一个自验证门的结论。``not_applicable`` 与 ``skipped`` 都不算通过也不算失败。"""

    name: str
    status: str
    detail: str = ""
    n_checked: int = 0

    @property
    def failed(self) -> bool:
        return self.status == GATE_FAIL

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "n_checked": self.n_checked,
        }


@dataclass(frozen=True)
class LeaderboardRow:
    """榜单的一行：一条提交在一个任务上的结果。"""

    submission_id: str
    task_id: str
    board: str
    n: int
    successes: int
    success_rate: float | None
    success_ci: tuple[float, float]
    score_mean: float | None
    score_ci: tuple[float, float]
    progress_mean: float | None
    quality_mean: float | None
    hard_violation_rate: float | None
    n_unverified: int
    n_episodes_total: int
    failure_distribution: dict[str, int]
    rule_version: str
    judge_hash: str
    suite_version: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "submission_id": self.submission_id,
            "task_id": self.task_id,
            "board": self.board,
            "n": self.n,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "success_ci": list(self.success_ci),
            "score_mean": self.score_mean,
            "score_ci": list(self.score_ci),
            "progress_mean": self.progress_mean,
            "quality_mean": self.quality_mean,
            "hard_violation_rate": self.hard_violation_rate,
            "n_unverified": self.n_unverified,
            "n_episodes_total": self.n_episodes_total,
            "failure_distribution": dict(sorted(self.failure_distribution.items())),
            "rule_version": self.rule_version,
            "judge_hash": self.judge_hash,
            "suite_version": self.suite_version,
        }


@dataclass(frozen=True)
class Submission:
    """一条提交（一个 run 目录）。"""

    submission_id: str
    submission_identity: str | None
    submission: dict[str, str] | None
    run_dir: str
    policy_name: str
    policy_name_source: str
    condition: str
    baseline: str | None
    policy_inputs: tuple[str, ...]
    board_class: str
    diagnostic_reasons: tuple[str, ...]
    pipeline_smoke: bool
    ranked: bool
    rows: tuple[LeaderboardRow, ...]
    excluded_tasks: tuple[dict[str, str], ...]
    gates: tuple[GateResult, ...]
    boards: dict[str, float | None]
    core_score: float | None
    core_score_status: str
    core_score_withheld_reason: str | None
    n_episodes: int
    n_diagnostic: int
    rule_version: str
    judge_hash: str
    suite_version: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "submission_id": self.submission_id,
            "submission_identity": self.submission_identity,
            "submission": dict(self.submission) if self.submission is not None else None,
            "run_dir": self.run_dir,
            "policy_name": self.policy_name,
            "policy_name_source": self.policy_name_source,
            "condition": self.condition,
            "baseline": self.baseline,
            "policy_inputs": list(self.policy_inputs),
            "board_class": self.board_class,
            "diagnostic_reasons": list(self.diagnostic_reasons),
            "pipeline_smoke": self.pipeline_smoke,
            "ranked": self.ranked,
            "rows": [row.as_dict() for row in self.rows],
            "excluded_tasks": [dict(item) for item in self.excluded_tasks],
            "gates": [gate.as_dict() for gate in self.gates],
            "boards": dict(self.boards),
            "core_score": self.core_score,
            "core_score_status": self.core_score_status,
            "core_score_withheld_reason": self.core_score_withheld_reason,
            "n_episodes": self.n_episodes,
            "n_diagnostic": self.n_diagnostic,
            "rule_version": self.rule_version,
            "judge_hash": self.judge_hash,
            "suite_version": self.suite_version,
        }


@dataclass(frozen=True)
class Leaderboard:
    """整张榜：主榜 + 各诊断板 + 统计组 + 自验证门。"""

    suite: str
    title: str
    suite_version: str
    archive_read_only: bool
    submissions: tuple[Submission, ...]
    statistical_groups: dict[str, dict[str, list[list[str]]]]
    caveats: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "leaderboard_schema": LEADERBOARD_SCHEMA,
            "suite": self.suite,
            "title": self.title,
            "suite_version": self.suite_version,
            "archive_read_only": self.archive_read_only,
            "boards": {
                board: [s.submission_id for s in self.submissions if s.board_class == board]
                for board in (BOARD_MAIN, BOARD_PRIVILEGED, BOARD_PROXY)
            },
            "submissions": [s.as_dict() for s in self.submissions],
            "statistical_groups": {
                board: {task: [list(g) for g in groups] for task, groups in sorted(tasks.items())}
                for board, tasks in sorted(self.statistical_groups.items())
            },
            "caveats": list(self.caveats),
        }
        return json_safe(payload)

    def submissions_on(self, board_class: str) -> list[Submission]:
        return [s for s in self.submissions if s.board_class == board_class]


# ---------------------------------------------------------------------------
# 读盘
# ---------------------------------------------------------------------------


def _load_reports_for(
    directory: pathlib.Path,
    judge_hash: str | None,
    reports_dir: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """一集的报告。``reports_dir`` 给出时按 ``report_base`` 去影子目录找，不读 episode 本身。"""

    folder = rp.report_base(directory, reports_dir) / "reports"
    if not folder.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    names: list[str] = []
    for path in sorted(folder.glob("*.json")):
        if judge_hash is not None and path.stem != judge_hash:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("report_schema") != rp.REPORT_SCHEMA:
            continue
        rows.append(payload)
        names.append(path.stem)
    if len(rows) > 1:
        raise LeaderboardError(
            f"benchmark_leaderboard_ambiguous_reports:{directory}:"
            f"judge_hashes={','.join(names)}:pass --judge-hash"
        )
    return rows


def _first(values: Iterable[Any], default: str = "unspecified") -> str:
    ordered = sorted({str(v) for v in values if v is not None and str(v) != ""})
    if not ordered:
        return default
    return ",".join(ordered)


# ---------------------------------------------------------------------------
# 分板
# ---------------------------------------------------------------------------


def _reads_ground_truth(policy_inputs: Sequence[str]) -> bool:
    """``policy_inputs`` 里出现真值命名空间即为特权策略。"""

    for entry in policy_inputs:
        root = str(entry).replace("/", ".").split(".", 1)[0].strip().lower()
        if root in PRIVILEGED_INPUT_ROOTS:
            return True
    return False


def classify_board(
    policy_inputs: Sequence[str], *, tactile_source: str, hidden_source_verified: bool
) -> tuple[str, tuple[str, ...]]:
    """返回 ``(board_class, diagnostic_reasons)``。理由是 snake_case reason_code。"""

    reasons: list[str] = []
    board = BOARD_MAIN
    if _reads_ground_truth(policy_inputs):
        board = BOARD_PRIVILEGED
        reasons.append("policy_reads_ground_truth")
    elif tactile_source == "proxy":
        board = BOARD_PROXY
        reasons.append("tactile_source_proxy")
    elif tactile_source == "unspecified":
        board = BOARD_PROXY
        reasons.append("tactile_source_unspecified")
    if not hidden_source_verified:
        reasons.append("hidden_source_unverified")
    return board, tuple(reasons)


# ---------------------------------------------------------------------------
# 自验证门（§12.2 里能离线算的三条）
# ---------------------------------------------------------------------------


def _default_spec_resolver(meta: dict[str, Any]) -> Any:
    runtime = meta.get("runtime", {}) or {}
    return sp.load_resolved_task(
        str(meta["task_id"]), runtime_override=runtime.get("runtime_profile_id")
    )


def gate_hold_baseline(baseline: str | None, reports: Sequence[dict[str, Any]]) -> GateResult:
    """Hold 基线必须 Score = 0 且无硬违规，否则判定有漏洞（§12.2）。"""

    name = "hold_baseline"
    if baseline != "hold":
        return GateResult(name, GATE_NOT_APPLICABLE, "baseline_not_hold", 0)
    if not reports:
        return GateResult(name, GATE_SKIPPED, "no_reports", 0)
    offenders = [
        str(row.get("episode_uuid"))
        for row in reports
        if row.get("score") is not None and float(row["score"]) > 0.0
    ]
    violated = [str(row.get("episode_uuid")) for row in reports if row.get("G") == "violated"]
    if offenders:
        return GateResult(
            name,
            GATE_FAIL,
            "hold_baseline_scored_above_zero:" + ",".join(sorted(offenders)[:5]),
            len(reports),
        )
    if violated:
        return GateResult(
            name,
            GATE_FAIL,
            "hold_baseline_hard_violation:" + ",".join(sorted(violated)[:5]),
            len(reports),
        )
    return GateResult(name, GATE_PASS, "", len(reports))


def gate_observation_contract(
    episode_dirs: Sequence[pathlib.Path], spec_resolver: SpecResolver
) -> GateResult:
    """观测契约：``validate_episode`` 必须零错误（obs/truth 无交集也在其中）。"""

    name = "observation_contract"
    errors: list[str] = []
    checked = 0
    for directory in episode_dirs:
        record = ep.load_episode(directory)
        spec = spec_resolver(record.meta)
        checked += 1
        for item in ep.validate_episode(record, spec):
            errors.append(f"{directory.name}:{item}")
    if not checked:
        return GateResult(name, GATE_SKIPPED, "no_episodes", 0)
    if errors:
        return GateResult(
            name, GATE_FAIL, "observation_contract_errors:" + ";".join(errors[:3]), checked
        )
    return GateResult(name, GATE_PASS, "", checked)


def gate_rescore_consistency(
    episode_dirs: Sequence[pathlib.Path],
    spec_resolver: SpecResolver,
    judge_hash: str | None,
    reports_dir: pathlib.Path | None = None,
) -> GateResult:
    """重打分一致性：同日志同 judge 必须逐位一致，否则 report 不能自证口径。

    只有当重新解析出的规格哈希与报告里的一致时才比对；不一致说明报告是另一套规格
    产出的，那不是"不一致"而是"不可比"，记为 skipped。
    """

    name = "rescore_consistency"
    mismatches: list[str] = []
    checked = 0
    skipped = 0
    for directory in episode_dirs:
        stored = _load_reports_for(directory, judge_hash, reports_dir)
        if not stored:
            skipped += 1
            continue
        record = ep.load_episode(directory)
        spec = spec_resolver(record.meta)
        expected_hash = compute_judge_hash(spec)
        target = next((row for row in stored if row.get("judge_hash") == expected_hash), None)
        if target is None or target.get("spec_sha256") != spec.spec_sha256:
            skipped += 1
            continue
        # verdict 由 S / primary_failure 派生；旧报告没有这个字段，比对时两边都剔除。
        attempt = {
            key: target.get(key, 0 if key != "request_sha256" else None)
            for key in (
                "attempt_index",
                "retry_count",
                "request_sha256",
                "platform_fault_attempts",
            )
        }
        recomputed = {
            k: v
            for k, v in judge_episode(record, spec, strict=False, attempt=attempt).as_dict().items()
            if k != "verdict"
        }
        reference = {k: v for k, v in target.items() if k not in ("report_schema", "verdict")}
        checked += 1
        if _canonical(recomputed) != _canonical(reference):
            mismatches.append(str(record.episode_uuid))
    if mismatches:
        return GateResult(
            name, GATE_FAIL, "rescore_mismatch:" + ",".join(sorted(mismatches)[:5]), checked
        )
    if not checked:
        return GateResult(name, GATE_SKIPPED, f"not_comparable:{skipped}", 0)
    return GateResult(name, GATE_PASS, f"skipped:{skipped}" if skipped else "", checked)


def _canonical(payload: Any) -> str:
    return json.dumps(json_safe(payload), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _read_submission_manifest(run_dir: pathlib.Path) -> dict[str, Any] | None:
    """读平台生成的只读身份投影；榜单进程不登记、不修改、不另造身份。"""

    path = run_dir / "submission.json"
    if not path.exists():
        return None
    try:
        return load_submission_manifest(path)
    except SubmissionError as error:
        raise LeaderboardError(str(error)) from error


def _platform_submission(
    run_dirs: Sequence[pathlib.Path],
) -> tuple[dict[str, str] | None, str | None]:
    manifests = [(directory, _read_submission_manifest(directory)) for directory in run_dirs]
    present = [(directory, manifest) for directory, manifest in manifests if manifest is not None]
    if not present:
        return None, None
    if len(present) != len(run_dirs):
        missing = ",".join(str(directory) for directory, manifest in manifests if manifest is None)
        raise LeaderboardError(f"benchmark_submission_manifest_missing:{missing}")
    first = present[0][1]
    assert first is not None
    identity = {key: str(first[key]) for key in SUBMISSION_FIELDS}
    identity_hash = str(first["submission_identity"])
    for directory, manifest in present[1:]:
        assert manifest is not None
        other = {key: str(manifest[key]) for key in SUBMISSION_FIELDS}
        if other != identity or manifest["submission_identity"] != identity_hash:
            raise LeaderboardError(f"benchmark_submission_identity_conflict:{directory}")
    return identity, identity_hash


def _suite_week(suite_version: str) -> tuple[int, int] | None:
    match = WEEKLY_SUITE.fullmatch(suite_version)
    if match is None:
        return None
    year, week = int(match.group("year")), int(match.group("week"))
    try:
        date.fromisocalendar(year, week, 1)
    except ValueError as error:
        raise LeaderboardError(
            f"benchmark_leaderboard_suite_week_invalid:{suite_version}"
        ) from error
    return year, week


def _select_suite_version(
    submissions: Sequence[Submission], requested: str | None, as_of: date | None
) -> tuple[str, bool]:
    """默认只选当前 ISO 周；显式选旧周时返回只读归档，无周标签的旧离线运行保持兼容。"""

    today = as_of or datetime.now(UTC).date()
    current = (today.isocalendar().year, today.isocalendar().week)
    available = sorted({submission.suite_version for submission in submissions})
    weekly = [version for version in available if _suite_week(version) is not None]
    if requested is None:
        if weekly:
            matches = [version for version in weekly if _suite_week(version) == current]
            if not matches:
                raise LeaderboardError(
                    f"benchmark_leaderboard_current_suite_missing:{current[0]}-W{current[1]:02d}"
                )
            if len(matches) > 1:
                raise LeaderboardError(
                    "benchmark_leaderboard_current_suite_ambiguous:" + ",".join(matches)
                )
            selected = matches[0]
        elif len(available) == 1:
            selected = available[0]
        else:
            raise LeaderboardError(
                "benchmark_leaderboard_current_suite_ambiguous:" + ",".join(available)
            )
    else:
        if requested not in available:
            raise LeaderboardError(f"benchmark_leaderboard_suite_missing:{requested}")
        selected = requested
    week = _suite_week(selected)
    if week is not None and week > current:
        raise LeaderboardError(f"benchmark_leaderboard_future_suite:{selected}")
    return selected, (week is not None and week != current)


# ---------------------------------------------------------------------------
# 出榜
# ---------------------------------------------------------------------------


def build_leaderboard(
    run_dirs: Sequence[pathlib.Path | str] = (),
    *,
    submissions: Sequence[tuple[str, Sequence[pathlib.Path | str]]] = (),
    judge_hash: str | None = None,
    suite: str = "O6-BBT",
    spec_resolver: SpecResolver | None = None,
    reports_dir: pathlib.Path | str | None = None,
    n_boot: int = 2000,
    seed: int = ag.ANALYSIS_SEED,
    suite_version: str | None = None,
    as_of: date | None = None,
) -> Leaderboard:
    """把若干提交做成一张榜。

    每个 ``run_dirs`` 目录是一条以目录名命名的提交；``submissions`` 的每项 ``(名字, 目录列表)``
    把多个目录（例如多个单集锁步运行）合成一条提交。目录下的 episode 递归发现。
    ``reports_dir`` 给出时从 ``report_base`` 影子目录读报告（判分时用了 ``--reports-dir``）。
    平台提交的 ``suite_version`` 只读自 ``submission.json``；缺省仅显示 ``as_of`` 所在 ISO 周，
    显式选择旧周会标记为只读归档。不同周的提交和统计组永不混排。
    """

    resolver = spec_resolver or _default_spec_resolver
    entries = [
        (pathlib.Path(run_dir).name, "run_dir_name", [pathlib.Path(run_dir)])
        for run_dir in run_dirs
    ]
    entries += [
        (str(name), "submission_name", [pathlib.Path(d) for d in dirs])
        for name, dirs in submissions
    ]
    if not entries:
        raise LeaderboardError("benchmark_leaderboard_no_submissions")
    records: list[tuple[Submission, list[dict[str, Any]]]] = []
    for name, name_source, dirs in entries:
        records.append(
            _build_submission(
                name,
                name_source,
                dirs,
                judge_hash=judge_hash,
                reports_dir=pathlib.Path(reports_dir) if reports_dir is not None else None,
                suite=suite,
                resolver=resolver,
                n_boot=n_boot,
                seed=seed,
            )
        )

    selected_version, archive_read_only = _select_suite_version(
        [submission for submission, _ in records], suite_version, as_of
    )
    records = [item for item in records if item[0].suite_version == selected_version]
    names = [submission.submission_id for submission, _ in records]
    if duplicated := sorted({name for name in names if names.count(name) > 1}):
        raise LeaderboardError("benchmark_leaderboard_duplicate_submission:" + ",".join(duplicated))
    identities = [
        submission.submission_identity
        for submission, _ in records
        if submission.submission_identity is not None
    ]
    if duplicated := sorted({key for key in identities if identities.count(key) > 1}):
        raise LeaderboardError(
            "benchmark_leaderboard_duplicate_submission_identity:" + ",".join(duplicated)
        )

    built = [submission for submission, _ in records]
    all_reports = [row for _, reports in records for row in reports]
    built.sort(key=lambda s: (_board_order(s.board_class), s.submission_id))
    groups = _statistical_groups(built)
    title = _title(suite, built)
    caveats = tuple(rp.collect_caveats(all_reports))
    return Leaderboard(
        suite=suite,
        title=title,
        suite_version=selected_version,
        archive_read_only=archive_read_only,
        submissions=tuple(built),
        statistical_groups=groups,
        caveats=caveats,
    )


def _board_order(board_class: str) -> int:
    return {BOARD_MAIN: 0, BOARD_PRIVILEGED: 1, BOARD_PROXY: 2}.get(board_class, 3)


def _build_submission(
    name: str,
    name_source: str,
    run_dirs: Sequence[pathlib.Path],
    *,
    judge_hash: str | None,
    reports_dir: pathlib.Path | None,
    suite: str,
    resolver: SpecResolver,
    n_boot: int,
    seed: int,
) -> tuple[Submission, list[dict[str, Any]]]:
    found: dict[pathlib.Path, pathlib.Path] = {}
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            raise LeaderboardError(f"benchmark_leaderboard_run_dir_missing:{run_dir}")
        for directory in ep.find_episode_dirs(run_dir):
            found.setdefault(directory.resolve(), directory)
    episode_dirs = [found[key] for key in sorted(found)]
    label = ",".join(str(run_dir) for run_dir in run_dirs)
    platform_submission, platform_identity = _platform_submission(run_dirs)
    if not episode_dirs:
        raise LeaderboardError(f"benchmark_leaderboard_no_episodes:{label}")

    metas = [json.loads((d / ep.META_FILE).read_text(encoding="utf-8")) for d in episode_dirs]
    reports: list[dict[str, Any]] = []
    for directory in episode_dirs:
        reports.extend(_load_reports_for(directory, judge_hash, reports_dir))
    if not reports:
        raise LeaderboardError(f"benchmark_leaderboard_no_reports:{label}")
    reports = ag._final_attempts(reports)

    identity = _submission_identity(name, name_source, metas)
    if platform_submission is not None:
        try:
            for meta in metas:
                require_suite_version(meta, platform_submission)
        except SubmissionError as error:
            raise LeaderboardError(str(error)) from error
        report_hashes = {str(row.get("judge_hash")) for row in reports}
        if report_hashes != {platform_submission["judge_hash"]}:
            raise LeaderboardError(
                "benchmark_submission_judge_mismatch:" + ",".join(sorted(report_hashes))
            )
        # 周身份以平台注册表的只读投影为准，任务 YAML 和录制 meta 都不能覆盖它。
        identity["suite_version"] = platform_submission["suite_version"]
    # 规则包与 judge 版本以报告为准：报告才是判定口径的载体。
    identity["rule_version"] = _first(row.get("rule_version") for row in reports)
    identity["judge_hash"] = _first(row.get("judge_hash") for row in reports)
    hidden_verified = not any(
        str(note).startswith("hidden_source_unverified")
        for row in reports
        for note in row.get("notes", ())
    )
    board_class, reasons = classify_board(
        identity["policy_inputs"],
        tactile_source=identity["tactile_source"],
        hidden_source_verified=hidden_verified,
    )
    pipeline_smoke = "hidden_source_unverified" in reasons

    gates = (
        gate_hold_baseline(identity["baseline"], reports),
        gate_rescore_consistency(episode_dirs, resolver, judge_hash, reports_dir),
        gate_observation_contract(episode_dirs, resolver),
    )
    failed = tuple(f"gate_failed:{gate.name}" for gate in gates if gate.failed)
    reasons = tuple(dict.fromkeys(reasons + failed))

    board_of_task = _board_of_task({str(row["task_id"]) for row in reports})
    release_ready = _release_ready({str(row["task_id"]) for row in reports})

    # 主榜只列 A 板且 release_ready 的任务；其余任务连同理由单独列出，不静默丢弃。
    kept: list[dict[str, Any]] = []
    excluded: dict[str, str] = {}
    for row in reports:
        task_id = str(row["task_id"])
        if board_class == BOARD_MAIN and board_of_task.get(task_id) not in MAIN_BOARD_IDS:
            excluded[task_id] = "task_not_on_main_board"
            continue
        if board_class == BOARD_MAIN and not release_ready.get(task_id, False):
            excluded[task_id] = "task_not_release_ready"
            continue
        kept.append(row)

    ranked = board_class == BOARD_MAIN and not pipeline_smoke and not failed
    aggregate_rows = kept if ranked else [_force_eligible(row) for row in kept]
    summary = ag.aggregate_run(
        aggregate_rows,
        suite=suite,
        boards=MAIN_BOARDS,
        board_of_task=board_of_task,
        n_boot=n_boot,
        seed=seed,
    )

    unverified = defaultdict(int)
    totals = defaultdict(int)
    for row in kept:
        task_id = str(row["task_id"])
        totals[task_id] += 1
        if row.get("G") == "unverified":
            unverified[task_id] += 1

    submission_id = name
    rows = tuple(
        LeaderboardRow(
            submission_id=submission_id,
            task_id=task_id,
            board=task.board,
            n=task.n,
            successes=task.successes,
            success_rate=task.success_rate,
            success_ci=ag.wilson_ci(task.successes, task.n),
            score_mean=task.score_mean,
            score_ci=task.score_ci,
            progress_mean=task.progress_mean,
            quality_mean=task.quality_mean,
            hard_violation_rate=task.hard_violation_rate,
            n_unverified=unverified[task_id],
            n_episodes_total=totals[task_id],
            failure_distribution=task.failure_distribution,
            rule_version=identity["rule_version"],
            judge_hash=identity["judge_hash"],
            suite_version=identity["suite_version"],
        )
        for task_id, task in sorted(summary.tasks.items())
    )

    if summary.core_score is None:
        core_status = "withheld"
        core_reason = "boards_missing:" + ",".join(summary.boards_missing or ("all",))
    else:
        core_status = "published"
        core_reason = None

    submission = Submission(
        submission_id=submission_id,
        submission_identity=platform_identity,
        submission=platform_submission,
        run_dir=label,
        policy_name=identity["policy_name"],
        policy_name_source=identity["policy_name_source"],
        condition=identity["condition"],
        baseline=identity["baseline"],
        policy_inputs=tuple(identity["policy_inputs"]),
        board_class=board_class,
        diagnostic_reasons=reasons,
        pipeline_smoke=pipeline_smoke,
        ranked=ranked,
        rows=rows,
        excluded_tasks=tuple(
            {"task_id": task_id, "reason_code": reason}
            for task_id, reason in sorted(excluded.items())
        ),
        gates=gates,
        boards=dict(summary.boards),
        core_score=summary.core_score,
        core_score_status=core_status,
        core_score_withheld_reason=core_reason,
        n_episodes=len(reports),
        n_diagnostic=len(reports) - sum(row.n for row in rows),
        rule_version=identity["rule_version"],
        judge_hash=identity["judge_hash"],
        suite_version=identity["suite_version"],
    )
    return submission, reports


def _force_eligible(row: dict[str, Any]) -> dict[str, Any]:
    """诊断板要显示数字，但只放行那些"仅因提交级理由"而不合格的集。

    单集自身的问题（真值不可核验、平台故障、schema 错）仍然排除在外。
    """

    if row.get("G") not in ("verified_ok", "violated"):
        return row
    if int(row.get("n_platform_faults", 0)) != 0:
        return row
    if any(str(note).startswith("schema:") for note in row.get("notes", ())):
        return row
    return {**row, "leaderboard_eligible": True}


def _submission_identity(
    name: str, name_source: str, metas: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """提交身份只从 meta 读。读不到不猜，显式标 ``unspecified`` 或退回提交名并记来源。"""

    runtimes = [meta.get("runtime", {}) or {} for meta in metas]
    names = {str(rt["policy_name"]) for rt in runtimes if rt.get("policy_name")}
    if names:
        policy_name = ",".join(sorted(names))
        source = "episode_meta"
    else:
        policy_name = name
        source = name_source

    inputs: list[str] = []
    for meta in metas:
        for entry in meta.get("policy_inputs", ()) or ():
            if str(entry) not in inputs:
                inputs.append(str(entry))

    return {
        "policy_name": policy_name,
        "policy_name_source": source,
        "condition": _first(rt.get("condition") for rt in runtimes),
        "baseline": (
            min({str(rt["baseline"]) for rt in runtimes if rt.get("baseline")})
            if any(rt.get("baseline") for rt in runtimes)
            else None
        ),
        "policy_inputs": sorted(inputs),
        "tactile_source": _first(rt.get("tactile_source") for rt in runtimes),
        # 规则包与套件身份**不从录制里读**：仿真录的是它自己跑了什么，规则包是判分时才绑定的。
        # rule_version 由调用方用报告覆盖（见 build_leaderboard）；suite_version 从任务规格解析。
        "rule_version": _first(meta.get("rule_version") for meta in metas),
        "suite_version": _first(
            _suite_version_of_task(meta.get("task_id")) or meta.get("suite_version")
            for meta in metas
        ),
    }


def _suite_version_of_task(task_id: Any) -> str | None:
    """任务 id → 套件版本。任务规格才是套件身份的载体。"""

    if not task_id:
        return None
    try:
        return sp.load_task_spec(sp.TASK_DIR / f"{task_id}.yaml").suite_version
    except (OSError, sp.SpecError):
        return None


def _board_of_task(task_ids: Iterable[str]) -> dict[str, str]:
    return {
        task_id: sp.load_task_spec(sp.TASK_DIR / f"{task_id}.yaml").board
        for task_id in sorted(task_ids)
    }


def _release_ready(task_ids: Iterable[str]) -> dict[str, bool]:
    return {
        task_id: sp.load_task_spec(sp.TASK_DIR / f"{task_id}.yaml").release_ready
        for task_id in sorted(task_ids)
    }


def _statistical_groups(submissions: Sequence[Submission]) -> dict[str, dict[str, list[list[str]]]]:
    """同板同任务的提交按区间重叠并成统计组（§5 末段）。"""

    buckets: dict[str, dict[str, list[tuple[str, float, tuple[float, float]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for submission in submissions:
        for row in submission.rows:
            if row.score_mean is None or not math.isfinite(row.score_mean):
                continue
            buckets[submission.board_class][row.task_id].append(
                (submission.submission_id, row.score_mean, tuple(row.score_ci))
            )
    return {
        board: {
            task_id: ag.statistical_groups(entries) for task_id, entries in sorted(tasks.items())
        }
        for board, tasks in sorted(buckets.items())
    }


def _title(suite: str, submissions: Sequence[Submission]) -> str:
    """标题沿用 ``O6-BBT / A only``：覆盖了哪几个子榜必须写在标题里。"""

    present = sorted(
        {
            row.board
            for submission in submissions
            if submission.board_class == BOARD_MAIN
            for row in submission.rows
            if row.score_mean is not None
        }
    )
    ordered = [board for board in MAIN_BOARDS if board in present]
    missing = [board for board in MAIN_BOARDS if board not in present]
    if missing:
        return f"{suite} / {'+'.join(ordered) or 'no board'} only"
    return f"{suite} / full"


# ---------------------------------------------------------------------------
# 序列化与 Markdown
# ---------------------------------------------------------------------------


def json_safe(value: Any) -> Any:
    """把 NaN/Inf 换成 ``null``，元组换成列表：榜单必须是合法 JSON。"""

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if dataclasses.is_dataclass(value):
        return json_safe(dataclasses.asdict(value))
    return str(value)


def leaderboard_json(board: Leaderboard) -> dict[str, Any]:
    return board.as_dict()


def dumps(board: Leaderboard) -> str:
    """固定 ``sort_keys`` 与 ``allow_nan=False``：同一批输入两次出榜逐位一致。"""

    return (
        json.dumps(board.as_dict(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )


def _row_line(row: LeaderboardRow, submission: Submission, group: str) -> str:
    failures = ", ".join(
        f"`{label}`×{count}" for label, count in sorted(row.failure_distribution.items())
    )
    return (
        "| `{sid}` | `{task}` | {board} | {grp} | {k}/{n} | {sci} | {score} | {scoreci} | "
        "{p} | {q} | {hv} | {uv} | {fail} |"
    ).format(
        sid=submission.submission_id,
        task=row.task_id,
        board=row.board,
        grp=group,
        k=row.successes,
        n=row.n,
        sci=rp._fmt_ci(row.success_ci),
        score=rp._fmt(row.score_mean, 1),
        scoreci=rp._fmt_ci(row.score_ci, 1),
        p=rp._fmt(row.progress_mean),
        q=rp._fmt(row.quality_mean),
        hv=rp._fmt(row.hard_violation_rate),
        uv=row.n_unverified,
        fail=failures or "—",
    )


def _group_label(
    groups: dict[str, dict[str, list[list[str]]]], board: str, task: str, sid: str
) -> str:
    for index, members in enumerate(groups.get(board, {}).get(task, []), start=1):
        if sid in members:
            return f"G{index}"
    return "—"


def summary_markdown(board: Leaderboard) -> str:
    """一页纸的人读榜单。风格与 ``report.summary_markdown`` 一致：标题写清覆盖范围。"""

    lines: list[str] = [f"# {board.title}", ""]
    visibility = "只读归档，不与当周混排" if board.archive_read_only else "当周"
    lines.append(f"套件版本：`{board.suite_version}`（{visibility}）")
    lines.append("")
    ranked = [s for s in board.submissions if s.ranked]
    lines.append(
        f"共 {len(board.submissions)} 条提交，其中 {len(ranked)} 条参与排名；"
        "其余只进诊断板或未过自验证门。"
    )
    lines.append("")

    for board_class in (BOARD_MAIN, BOARD_PRIVILEGED, BOARD_PROXY):
        members = board.submissions_on(board_class)
        if not members:
            continue
        lines.append(f"## {board_class}")
        lines.append("")
        lines.append(
            "| 提交 | 任务 | 子榜 | 统计组 | S k/n | 95% CI | Score | 95% CI | P | Q | "
            "hard violation | unverified | 失败标签 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for submission in members:
            for row in submission.rows:
                group = _group_label(
                    board.statistical_groups, board_class, row.task_id, submission.submission_id
                )
                lines.append(_row_line(row, submission, group))
        lines.append("")

        lines.append("| 提交 | 策略 | 条件 | CoreScore | rule_version | judge | suite | 标记 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for submission in members:
            core = (
                rp._fmt(submission.core_score, 1)
                if submission.core_score_status == "published"
                else f"withheld（{submission.core_score_withheld_reason}）"
            )
            marks = ", ".join(f"`{item}`" for item in submission.diagnostic_reasons) or "—"
            if submission.pipeline_smoke:
                marks += " · `pipeline-smoke/diagnostic`"
            lines.append(
                f"| `{submission.submission_id}` | {submission.policy_name} | {submission.condition} | "
                f"{core} | `{submission.rule_version}` | `{submission.judge_hash}` | "
                f"`{submission.suite_version}` | {marks} |"
            )
        lines.append("")

    lines.append("## 自验证门")
    lines.append("")
    lines.append("| 提交 | 门 | 结果 | n | 说明 |")
    lines.append("|---|---|---|---|---|")
    for submission in board.submissions:
        for gate in submission.gates:
            lines.append(
                f"| `{submission.submission_id}` | `{gate.name}` | {gate.status} | "
                f"{gate.n_checked} | {gate.detail or '—'} |"
            )
    lines.append("")

    if board.caveats:
        lines.append("## 口径与限制")
        lines.append("")
        for note in board.caveats:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def write_leaderboard(
    board: Leaderboard, out_dir: pathlib.Path | str
) -> tuple[pathlib.Path, pathlib.Path]:
    """写 ``leaderboard.json`` 与 ``summary.md``，返回两个路径。"""

    directory = pathlib.Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "leaderboard.json"
    md_path = directory / "summary.md"
    if board.archive_read_only and (json_path.exists() or md_path.exists()):
        raise LeaderboardError(f"benchmark_leaderboard_archive_read_only:{directory}")
    if json_path.is_file():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and existing.get("archive_read_only"):
            raise LeaderboardError(f"benchmark_leaderboard_archive_read_only:{directory}")
    json_path.write_text(dumps(board), encoding="utf-8")
    md_path.write_text(summary_markdown(board), encoding="utf-8")
    return json_path, md_path
