"""汇总与统计（交付计划 §5 汇总规则、§11.1 统计协议）。

三条纪律：

- **按物理实例聚类**。同一个环境实例的多条指令/多次重跑不是独立样本，
  bootstrap 必须按 cluster 抽，否则置信区间会被系统性地做窄。
- **固定样本设计**。不做非预注册的序贯检验；这里只提供固定 n 的区间估计。
- **证据不足就不排名**。区间重叠的相邻名次并列显示成同一统计组。
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP = 10_000
#: 分析用随机种子固定，保证同一批 report 反复聚合得到同一个区间。
ANALYSIS_SEED = 20260908


def wilson_ci(successes: int, total: int, alpha: float = DEFAULT_ALPHA) -> tuple[float, float]:
    """Bernoulli 结果的 Wilson 区间。n=100 时半宽约 9.6 个百分点。"""

    if total <= 0:
        return (float("nan"), float("nan"))
    z = _normal_quantile(1.0 - alpha / 2.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def _normal_quantile(p: float) -> float:
    """标准正态分位数（Acklam 有理逼近）。避免为一个分位数引入 scipy。"""

    if not 0.0 < p < 1.0:
        raise ValueError(f"benchmark_quantile_out_of_range:{p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    low, high = 0.02425, 1.0 - 0.02425
    if p < low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Any],
    *,
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = ANALYSIS_SEED,
) -> tuple[float, float, float]:
    """按 cluster 重抽的分层 bootstrap。返回 ``(mean, lo, hi)``。"""

    array = np.asarray([v for v in values], dtype=np.float64)
    if array.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    groups: dict[Any, list[int]] = defaultdict(list)
    for index, key in enumerate(clusters):
        groups[key].append(index)
    keys = list(groups)
    indices = [np.asarray(groups[key], dtype=np.int64) for key in keys]
    mean = float(array.mean())
    if len(keys) < 2:
        return (mean, float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = np.concatenate([indices[j] for j in draws[b]])
        samples[b] = array[picked].mean()
    lo, hi = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (mean, float(lo), float(hi))


def hoeffding_ci(
    mean_diff: float, n_clusters: int, *, alpha: float = DEFAULT_ALPHA, span: float = 2.0
) -> tuple[float, float]:
    """退化情形（cluster 太少、bootstrap 不可信）的保守区间。

    ``span`` 是取值范围宽度；配对差落在 [-1, 1] 时为 2，此时半宽退化成
    ``sqrt(2*ln(2/alpha)/n)``，与交付计划 §11.1 的写法一致。
    """

    if n_clusters <= 0:
        return (float("nan"), float("nan"))
    half = span * math.sqrt(math.log(2.0 / alpha) / (2.0 * n_clusters))
    return (mean_diff - half, mean_diff + half)


def delta_paired(
    treatment: Sequence[float],
    control: Sequence[float],
    clusters: Sequence[Any],
    *,
    alpha: float = DEFAULT_ALPHA,
    seed: int = ANALYSIS_SEED,
    n_boot: int = DEFAULT_BOOTSTRAP,
) -> dict[str, Any]:
    """配对差及其区间。触觉消融 ``Delta_mask`` 与 ``Delta_blind`` 都走这里。

    配对必须逐 episode 对齐（同实例、同 seed、同条件，只改被干预的那一项），
    否则算出来的差里混着实例难度差异。
    """

    a = np.asarray(treatment, dtype=np.float64)
    b = np.asarray(control, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"benchmark_delta_shape_mismatch:{a.shape}:{b.shape}")
    if a.size == 0:
        return {"delta": None, "ci": (None, None), "n_pairs": 0, "method": "none"}
    diff = a - b
    n_clusters = len(set(clusters))
    if n_clusters >= 2:
        mean, lo, hi = cluster_bootstrap_ci(diff, clusters, alpha=alpha, n_boot=n_boot, seed=seed)
        method = "cluster_bootstrap"
    else:
        mean = float(diff.mean())
        lo, hi = hoeffding_ci(mean, max(1, n_clusters), alpha=alpha)
        method = "hoeffding"
    return {
        "delta": mean,
        "ci": (lo, hi),
        "n_pairs": int(diff.size),
        "n_clusters": n_clusters,
        "method": method,
        "excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0.0 or hi < 0.0)),
    }


def robust_score(clean_mean: float, perturbed_means: Sequence[float]) -> float | None:
    """鲁棒性：扰动下的平均表现相对 clean 的保留比例。绝对分与差值另报。"""

    values = [v for v in perturbed_means if v is not None and math.isfinite(v)]
    if not values or clean_mean is None or not math.isfinite(clean_mean) or abs(clean_mean) < 1e-12:
        return None
    return float(np.mean(values) / clean_mean)


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def _json_interval(interval):
    return [float(value) if value is not None and math.isfinite(value) else None
            for value in interval]


@dataclass
class TaskSummary:
    task_id: str
    board: str
    n: int
    n_eligible: int
    successes: int
    success_rate: float | None
    success_ci: tuple[float, float]
    score_mean: float | None
    score_ci: tuple[float, float]
    progress_mean: float | None
    quality_mean: float | None
    hard_violation_rate: float | None
    unverified_rate: float | None
    platform_fault_rate: float | None
    n_policy_faults: int
    n_platform_faults: int
    n_insufficient_evidence: int
    retry_count: int
    platform_fault_attempts: int
    failure_distribution: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "board": self.board,
            "n": self.n,
            "n_eligible": self.n_eligible,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "success_ci": _json_interval(self.success_ci),
            "score_mean": self.score_mean,
            "score_ci": _json_interval(self.score_ci),
            "progress_mean": self.progress_mean,
            "quality_mean": self.quality_mean,
            "hard_violation_rate": self.hard_violation_rate,
            "unverified_rate": self.unverified_rate,
            "platform_fault_rate": self.platform_fault_rate,
            "n_policy_faults": self.n_policy_faults,
            "n_platform_faults": self.n_platform_faults,
            "n_insufficient_evidence": self.n_insufficient_evidence,
            "retry_count": self.retry_count,
            "platform_fault_attempts": self.platform_fault_attempts,
            "failure_distribution": dict(sorted(self.failure_distribution.items())),
        }


@dataclass
class RunSummary:
    suite: str
    rule_version: str
    judge_hash: str
    tasks: dict[str, TaskSummary]
    boards: dict[str, float | None]
    core_score: float | None
    boards_missing: tuple[str, ...]
    title: str
    n_episodes: int
    n_diagnostic: int
    n_policy_faults: int
    n_platform_faults: int
    n_insufficient_evidence: int
    retry_count: int
    platform_fault_attempts: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "title": self.title,
            "rule_version": self.rule_version,
            "judge_hash": self.judge_hash,
            "tasks": {k: v.as_dict() for k, v in sorted(self.tasks.items())},
            "boards": self.boards,
            "core_score": self.core_score,
            "boards_missing": list(self.boards_missing),
            "n_episodes": self.n_episodes,
            "n_diagnostic": self.n_diagnostic,
            "n_policy_faults": self.n_policy_faults,
            "n_platform_faults": self.n_platform_faults,
            "n_insufficient_evidence": self.n_insufficient_evidence,
            "retry_count": self.retry_count,
            "platform_fault_attempts": self.platform_fault_attempts,
        }


def _final_attempts(rows):
    """同一逻辑集只保留最大 attempt；历史故障次数由最终报告的审计字段携带。"""
    selected = {}
    for row in rows:
        attempt = row.get("attempt_index", 0)
        retry = row.get("retry_count", 0)
        identity = (row["task_id"], row.get("judge_hash"), row["episode_uuid"])
        if type(attempt) is not int or attempt < 0 or type(retry) is not int or retry != attempt:
            raise ValueError(f"invalid_report_attempt:{identity}")
        previous = selected.get(identity)
        if previous is not None:
            previous_attempt = previous.get("attempt_index", 0)
            if (previous.get("request_sha256") and row.get("request_sha256")
                    and previous["request_sha256"] != row["request_sha256"]):
                raise ValueError(f"conflicting_report_request:{identity}")
            if attempt < previous_attempt:
                continue
            if attempt == previous_attempt:
                if previous != row:
                    raise ValueError(f"conflicting_report:{identity}")
                continue
        selected[identity] = row
    return list(selected.values())


def aggregate_run(
    reports: Iterable[dict[str, Any]],
    *,
    suite: str = "O6-BBT",
    boards: Sequence[str] = ("A", "B", "C"),
    board_of_task: dict[str, str] | None = None,
    cluster_of: dict[str, Any] | None = None,
    seed: int = ANALYSIS_SEED,
    n_boot: int = 2000,
) -> RunSummary:
    """把一批 episode report 聚合成榜单。

    只有 ``leaderboard_eligible`` 的集参与排名；其余进诊断计数。
    task 内各变体等权 -> task 等权成子榜 -> ``CoreScore = (A+B+C)/3``。
    子榜缺任务时不补权重，直接在标题里写清只有哪几个板。
    """

    rows = _final_attempts(list(reports))
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    diagnostic = 0
    for row in rows:
        all_by_task[str(row["task_id"])].append(row)
        if row.get("leaderboard_eligible"):
            by_task[str(row["task_id"])].append(row)
        else:
            diagnostic += 1

    board_map = dict(board_of_task or {})
    summaries: dict[str, TaskSummary] = {}
    for task_id, audit_entries in all_by_task.items():
        summaries[task_id] = _summarise_task(
            task_id,
            by_task.get(task_id, []),
            board_map.get(task_id, "A"),
            cluster_of or {},
            seed=seed,
            n_boot=n_boot,
            audit_entries=audit_entries,
        )

    board_scores: dict[str, float | None] = {}
    for board in boards:
        values = [
            s.score_mean
            for s in summaries.values()
            if s.board == board and s.score_mean is not None
        ]
        board_scores[board] = float(np.mean(values)) if values else None

    present = [board for board in boards if board_scores.get(board) is not None]
    missing = tuple(board for board in boards if board_scores.get(board) is None)
    core = (
        float(np.mean([board_scores[b] for b in present])) if len(present) == len(boards) else None
    )
    title = f"{suite} / {'+'.join(present) or 'no board'} only" if missing else f"{suite} / full"

    rule_versions = {str(row.get("rule_version")) for row in rows} or {"unknown"}
    judge_hashes = {str(row.get("judge_hash")) for row in rows} or {"unknown"}

    return RunSummary(
        suite=suite,
        rule_version=",".join(sorted(rule_versions)),
        judge_hash=",".join(sorted(judge_hashes)),
        tasks=summaries,
        boards=board_scores,
        core_score=core,
        boards_missing=missing,
        title=title,
        n_episodes=len(rows),
        n_diagnostic=diagnostic,
        n_policy_faults=sum(task.n_policy_faults for task in summaries.values()),
        n_platform_faults=sum(task.n_platform_faults for task in summaries.values()),
        n_insufficient_evidence=sum(task.n_insufficient_evidence for task in summaries.values()),
        retry_count=sum(task.retry_count for task in summaries.values()),
        platform_fault_attempts=sum(task.platform_fault_attempts for task in summaries.values()),
    )


def _summarise_task(
    task_id: str,
    entries: list[dict[str, Any]],
    board: str,
    cluster_of: dict[str, Any],
    *,
    seed: int,
    n_boot: int,
    audit_entries: list[dict[str, Any]],
) -> TaskSummary:
    n = len(entries)
    clusters = [
        cluster_of.get(str(row.get("episode_uuid")), str(row.get("episode_uuid")))
        for row in entries
    ]

    successes = sum(1 for row in entries if int(row.get("S", 0)) == 1)
    scores = [float(row["score"]) for row in entries if row.get("score") is not None]
    score_clusters = [
        clusters[index] for index, row in enumerate(entries) if row.get("score") is not None
    ]
    progress = [float(row.get("P", 0.0)) for row in entries]
    qualities = [float(row["Q"]) for row in entries if row.get("Q") is not None]
    violated = sum(1 for row in entries if row.get("G") == "violated")
    unverified = sum(1 for row in entries if row.get("G") == "unverified")
    policy_faults = sum(int(row.get("n_policy_faults", 0)) for row in audit_entries)
    platform_faults = sum(int(row.get("n_platform_faults", 0)) for row in audit_entries)
    insufficient = sum(row.get("outcome") == "insufficient_evidence" for row in audit_entries)
    retries = sum(int(row.get("retry_count", 0)) for row in audit_entries)
    platform_attempts = sum(
        max(int(row.get("platform_fault_attempts", 0)), int(row.get("n_platform_faults", 0)))
        for row in audit_entries
    )

    failures: dict[str, int] = defaultdict(int)
    for row in entries:
        label = row.get("primary_failure")
        if label:
            failures[str(label)] += 1

    if scores:
        _, lo, hi = cluster_bootstrap_ci(scores, score_clusters, n_boot=n_boot, seed=seed)
        score_mean = float(np.mean(scores))
    else:
        score_mean, lo, hi = None, float("nan"), float("nan")

    return TaskSummary(
        task_id=task_id,
        board=board,
        n=n,
        n_eligible=n,
        successes=successes,
        success_rate=successes / n if n else None,
        success_ci=wilson_ci(successes, n),
        score_mean=score_mean,
        score_ci=(lo, hi),
        progress_mean=float(np.mean(progress)) if progress else None,
        quality_mean=float(np.mean(qualities)) if qualities else None,
        hard_violation_rate=violated / n if n else None,
        unverified_rate=unverified / n if n else None,
        platform_fault_rate=platform_attempts / (n + platform_attempts) if n + platform_attempts else None,
        n_policy_faults=policy_faults,
        n_platform_faults=platform_faults,
        n_insufficient_evidence=insufficient,
        retry_count=retries,
        platform_fault_attempts=platform_attempts,
        failure_distribution=dict(failures),
    )


def statistical_groups(
    entries: Sequence[tuple[str, float, tuple[float, float]]],
) -> list[list[str]]:
    """区间重叠的相邻名次并成一组。榜单据此显示"同一统计组"而不是硬排名次。"""

    ordered = sorted(entries, key=lambda item: item[1], reverse=True)
    groups: list[list[str]] = []
    for name, _, interval in ordered:
        if groups and _overlaps(interval, _group_interval(ordered, groups[-1])):
            groups[-1].append(name)
        else:
            groups.append([name])
    return groups


def _group_interval(
    ordered: Sequence[tuple[str, float, tuple[float, float]]], names: Sequence[str]
) -> tuple[float, float]:
    lows, highs = [], []
    for name, _, interval in ordered:
        if name in names:
            lows.append(interval[0])
            highs.append(interval[1])
    return (min(lows), max(highs))


def _overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    if any(not math.isfinite(v) for v in (*a, *b)):
        return False
    return a[0] <= b[1] and b[0] <= a[1]
