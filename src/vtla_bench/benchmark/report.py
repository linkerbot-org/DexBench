"""报告落盘、榜单 JSON 与 Markdown 摘要。

每集的报告写在 ``<episode>/reports/<judge_hash>.json``：judge 版本或规则包一变就是
另一个文件名，多版本并存，历史结论不会被悄悄覆盖。
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from collections.abc import Iterable, Sequence
from typing import Any

from .aggregate import RunSummary

REPORT_SCHEMA = "evolabs.vtla_bench.report.v0"
LEADERBOARD_SCHEMA = "evolabs.vtla_bench.leaderboard.v0"


def report_base(
    episode_dir: pathlib.Path | str, reports_dir: pathlib.Path | str | None = None
) -> pathlib.Path:
    """报告所在的 ``reports/`` 的上级目录。

    默认就是 episode 本身。给了 ``reports_dir`` 时（锁步录制是不可变证据，不能写回），换成
    ``<reports_dir>/<episode 目录名>-<解析后绝对路径 sha256 前 12 位>``：只由 episode 路径决定，
    判分与出榜各自都能算出同一个位置；这个影子目录仍按 ``*/reports/*.json`` 排布，
    ``aggregate`` / ``scene-summary`` 可以直接对 ``reports_dir`` 使用。
    """

    episode_dir = pathlib.Path(episode_dir)
    if reports_dir is None:
        return episode_dir
    resolved = episode_dir.resolve()
    key = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    base = pathlib.Path(reports_dir) / f"{resolved.name}-{key}"
    if base.resolve().is_relative_to(resolved):
        raise ValueError(f"benchmark_reports_dir_inside_episode:{reports_dir}")
    return base


def write_report(episode_dir: pathlib.Path | str, result: Any) -> pathlib.Path:
    """把 ``JudgeResult`` 写进 episode 目录。返回报告路径。"""

    directory = pathlib.Path(episode_dir) / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{result.judge_hash}.json"
    payload = {"report_schema": REPORT_SCHEMA, **result.as_dict()}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def load_reports(
    run_dir: pathlib.Path | str, judge_hash: str | None = None
) -> list[dict[str, Any]]:
    """读一个 run 目录下所有 episode 的报告。同一集有多版报告时按 hash 选。"""

    root = pathlib.Path(run_dir)
    rows: list[dict[str, Any]] = []
    for reports_dir in sorted(root.glob("*/reports")):
        candidates = sorted(reports_dir.glob("*.json"))
        if judge_hash is not None:
            candidates = [p for p in candidates if p.stem == judge_hash]
        for path in candidates:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("report_schema") != REPORT_SCHEMA:
                continue
            if judge_hash is not None and payload.get("judge_hash", path.stem) != judge_hash:
                continue
            rows.append(payload)
    return rows


def leaderboard_json(summary: RunSummary, *, caveats: Sequence[str] = ()) -> dict[str, Any]:
    """榜单结构。``title`` 里必须写清覆盖了哪几个子榜，缺板不靠改权重掩盖。"""

    return {
        "leaderboard_schema": LEADERBOARD_SCHEMA,
        **summary.as_dict(),
        "caveats": list(caveats),
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_ci(interval: Sequence[float | None] | None, digits: int = 3) -> str:
    if not interval or len(interval) != 2:
        return "n/a"
    lo, hi = interval
    if lo is None or hi is None or not math.isfinite(lo) or not math.isfinite(hi):
        return "n/a"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def summary_markdown(summary: RunSummary, *, caveats: Sequence[str] = ()) -> str:
    """一页纸的人读摘要。标题带子榜覆盖范围，表里带 n 与置信区间。"""

    lines: list[str] = []
    lines.append(f"# {summary.title}")
    lines.append("")
    lines.append(
        f"规则包 `{summary.rule_version}` · judge `{summary.judge_hash}` · "
        f"共 {summary.n_episodes} 集，其中 {summary.n_diagnostic} 集只进诊断板。"
    )
    lines.append(
        f"模型故障 {summary.n_policy_faults} · 最终平台故障 {summary.n_platform_faults} · "
        f"证据不足 {summary.n_insufficient_evidence} · 重跑 {summary.retry_count} · "
        f"平台故障 attempts {summary.platform_fault_attempts}（后三类故障/重跑审计不进入成绩分母）。"
    )
    lines.append("")

    if summary.boards_missing:
        lines.append(f"> 子榜 {', '.join(summary.boards_missing)} 尚无合格数据，CoreScore 不发布。")
        lines.append("")

    lines.append("## 任务")
    lines.append("")
    lines.append(
        "| 任务 | 板 | n | success | 95% CI | Score | 95% CI | P | Q | hard violation | unverified |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for task_id, task in sorted(summary.tasks.items()):
        lines.append(
            f"| `{task_id}` | {task.board} | {task.n} | {_fmt(task.success_rate)} | {_fmt_ci(task.success_ci)} | {_fmt(task.score_mean, 1)} | {_fmt_ci(task.score_ci, 1)} | {_fmt(task.progress_mean)} | {_fmt(task.quality_mean)} | {_fmt(task.hard_violation_rate)} | {_fmt(task.unverified_rate)} |"
        )
    lines.append("")

    lines.append("## 子榜")
    lines.append("")
    lines.append("| 子榜 | 分数 |")
    lines.append("|---|---|")
    for board, value in sorted(summary.boards.items()):
        lines.append(f"| {board} | {_fmt(value, 1)} |")
    lines.append(f"| CoreScore | {_fmt(summary.core_score, 1)} |")
    lines.append("")

    failures: dict[str, int] = {}
    for task in summary.tasks.values():
        for label, count in task.failure_distribution.items():
            failures[label] = failures.get(label, 0) + count
    if failures:
        lines.append("## 失败分布")
        lines.append("")
        lines.append("| primary_failure | 次数 |")
        lines.append("|---|---|")
        for label, count in sorted(failures.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{label}` | {count} |")
        lines.append("")

    if caveats:
        lines.append("## 口径与限制")
        lines.append("")
        for note in caveats:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def collect_caveats(reports: Iterable[dict[str, Any]]) -> list[str]:
    """把各集的 note 去重成榜单级别的限制说明。"""

    seen: dict[str, int] = {}
    for row in reports:
        for note in row.get("notes", ()):
            seen[str(note)] = seen.get(str(note), 0) + 1
    return [f"`{note}`（{count} 集）" for note, count in sorted(seen.items())]
