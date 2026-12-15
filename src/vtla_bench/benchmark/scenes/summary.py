"""Explicit denominators, without pooling teleoperation and policy rollouts."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from statistics import median

from ..aggregate import delta_paired, wilson_ci
from .judge import REPORT_SCHEMA

JUDGED = ("passed", "failed", "policy_fault")


def read_scene_reports(root, judge_hash=None):
    rows = []
    for path in sorted(root.rglob("reports/*.json")):
        row = json.loads(path.read_text())
        if row.get("report_schema") == REPORT_SCHEMA and (
            judge_hash is None or row["judge_hash"] == judge_hash
        ):
            rows.append(row)
    return rows


def _ruling(row):
    return {key: value for key, value in row.items() if key != "verdict"}


def split_condition(condition_id):
    """``<分布>.<触觉>``，如 ``id.intact``、``ood.mass.masked``；没有点号的旧写法整体当触觉条件。"""
    distribution, _, tactile = str(condition_id).rpartition(".")
    return distribution or "unspecified", tactile


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _interval(successes, total):
    if not total:
        return None
    return list(wilson_ci(successes, total))


def _group(values):
    counts = Counter(r["outcome"] for r in values)
    judged = [r for r in values if r["outcome"] in JUDGED]
    stages, first_failed, metrics = defaultdict(int), Counter(), defaultdict(list)
    for row in judged:
        for check in row["checks"]:
            stages[check["name"]] += check["status"] == "passed"
        failed = next((c["name"] for c in row["checks"] if c["status"] != "passed"), None)
        if failed and row["outcome"] == "failed":
            first_failed[failed] += 1
        for name, value in (row.get("metrics") or {}).items():
            if _number(value):
                metrics[name].append(float(value))
    scores = [
        float((row.get("score") or {}).get("value"))
        if _number((row.get("score") or {}).get("value"))
        else 0.0
        for row in judged
        if _number((row.get("score") or {}).get("value")) or row["outcome"] == "policy_fault"
    ]
    evaluated = len(judged)
    platform_attempts = sum(
        max(int(row.get("platform_fault_attempts", 0)), int(row["outcome"] == "platform_fault"))
        for row in values
    )
    return {
        "recorded": len(values),
        "evaluated": evaluated,
        "outcomes": dict(counts),
        "successes": counts["passed"],
        "n_policy_faults": counts["policy_fault"],
        "n_platform_faults": counts["platform_fault"],
        "n_insufficient_evidence": counts["insufficient_evidence"],
        "retry_count": sum(int(row.get("retry_count", 0)) for row in values),
        "platform_fault_attempts": platform_attempts,
        "platform_fault_rate": counts["platform_fault"] / len(values) if values else None,
        "success_rate": counts["passed"] / evaluated if evaluated else None,
        "success_ci95": _interval(counts["passed"], evaluated),
        "score_mean": sum(scores) / len(scores) if scores else None,
        "stage_reach": {name: hit / evaluated for name, hit in stages.items()} if evaluated else {},
        "first_failed_stage": dict(first_failed),
        "metric_median": {name: median(v) for name, v in sorted(metrics.items())},
        "metric_n": {name: len(v) for name, v in sorted(metrics.items())},
    }


def _paired_outcomes(groups_by_key):
    """(任务, 裁判, 控制器类型, 控制器, 分布) → 实例 → {触觉条件: 0/1}；只收判了通过 / 未通过的集。"""
    pairs = defaultdict(lambda: defaultdict(dict))
    for (task, judge, controller, controller_id, condition_id), by_id in groups_by_key.items():
        distribution, tactile = split_condition(condition_id)
        key = (task, judge, controller, controller_id, distribution)
        for row in by_id.values():
            instance = row.get("instance_id")
            if instance is not None and row["outcome"] in JUDGED:
                pairs[key][instance][tactile] = 1.0 if row["outcome"] == "passed" else 0.0
    return pairs


def _drop_vs_intact(instances, condition):
    """同实例配对的 ``S(intact) − S(condition)``；没有配上的实例返回 None。"""
    matched = sorted(i for i, v in instances.items() if "intact" in v and condition in v)
    if not matched:
        return None
    intact = [instances[i]["intact"] for i in matched]
    other = [instances[i][condition] for i in matched]
    return matched, intact, other, delta_paired(intact, other, matched)


def _identity(key):
    task, judge, controller, controller_id, distribution = key
    return {
        "task_id": task,
        "judge_hash": judge,
        "controller_kind": controller,
        "controller_id": controller_id,
        "distribution": distribution,
    }


def tactile_dependence(groups_by_key):
    """同实例配对的触觉依赖度 ``TRI = S(intact) − S(masked)``，只配同任务、同裁判、同权重、同分布的实例。"""
    result = []
    for key, instances in sorted(_paired_outcomes(groups_by_key).items()):
        paired = _drop_vs_intact(instances, "masked")
        if paired is None:
            continue
        matched, intact, masked, delta = paired
        result.append(
            {
                **_identity(key),
                "pairs": len(matched),
                "intact_successes": int(sum(intact)),
                "masked_successes": int(sum(masked)),
                "tri": delta["delta"],
                "tri_ci95": list(delta["ci"]),
                "ci_method": delta["method"],
                "significant": delta.get("excludes_zero", False),
            }
        )
    return result


def condition_drops(groups_by_key):
    """每个非 intact 触觉条件相对 intact 的同实例配对下降量（触觉鲁棒列；masked 的下降量即 TRI）。"""
    result = []
    for key, instances in sorted(_paired_outcomes(groups_by_key).items()):
        conditions = sorted({name for values in instances.values() for name in values} - {"intact"})
        for condition in conditions:
            paired = _drop_vs_intact(instances, condition)
            if paired is None:
                continue
            matched, intact, other, delta = paired
            result.append(
                {
                    **_identity(key),
                    "tactile_condition": condition,
                    "pairs": len(matched),
                    "intact_successes": int(sum(intact)),
                    "condition_successes": int(sum(other)),
                    "drop": delta["delta"],
                    "drop_ci95": list(delta["ci"]),
                    "ci_method": delta["method"],
                    "significant": delta.get("excludes_zero", False),
                }
            )
    return result


def distribution_drops(groups_by_key):
    """每个分布外因素相对分布内的同实例配对下降量 ``S(id) − S(ood.<因素>)``，按触觉条件分开配
    （泛化列；同一实例 = 同任务同种子同集号，分布外只改采样范围）。"""
    pairs = defaultdict(lambda: defaultdict(dict))
    for (task, judge, controller, controller_id, condition_id), by_id in groups_by_key.items():
        distribution, tactile = split_condition(condition_id)
        for row in by_id.values():
            instance = row.get("instance_id")
            if instance is not None and row["outcome"] in JUDGED:
                pairs[(task, judge, controller, controller_id, tactile)][instance][distribution] = (
                    1.0 if row["outcome"] == "passed" else 0.0)
    result = []
    for (task, judge, controller, controller_id, tactile), instances in sorted(pairs.items()):
        shifted = sorted({name for values in instances.values() for name in values} - {"id", "unspecified"})
        for distribution in shifted:
            matched = sorted(i for i, v in instances.items() if "id" in v and distribution in v)
            if not matched:
                continue
            inside = [instances[i]["id"] for i in matched]
            outside = [instances[i][distribution] for i in matched]
            delta = delta_paired(inside, outside, matched)
            result.append(
                {
                    **_identity((task, judge, controller, controller_id, distribution)),
                    "tactile_condition": tactile,
                    "pairs": len(matched),
                    "id_successes": int(sum(inside)),
                    "distribution_successes": int(sum(outside)),
                    "drop": delta["delta"],
                    "drop_ci95": list(delta["ci"]),
                    "ci_method": delta["method"],
                    "significant": delta.get("excludes_zero", False),
                }
            )
    return result


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (
            row["task_id"],
            row["judge_hash"],
            row.get("controller_kind", "unknown"),
            row.get("controller_id", "unspecified"),
            row.get("condition_id", "unspecified"),
        )
        identity = row["episode_uuid"]
        previous = groups[key].get(identity)
        attempt = row.get("attempt_index", 0)
        if (
            type(attempt) is not int
            or attempt < 0
            or type(row.get("retry_count", 0)) is not int
            or row.get("retry_count", 0) != attempt
        ):
            raise ValueError(f"invalid_scene_attempt:{identity}")
        if previous is not None:
            previous_attempt = previous.get("attempt_index", 0)
            if (
                previous.get("request_sha256")
                and row.get("request_sha256")
                and previous["request_sha256"] != row["request_sha256"]
            ):
                raise ValueError(f"conflicting_scene_request:{identity}")
            if attempt < previous_attempt:
                continue
            if attempt == previous_attempt:
                if _ruling(previous) != _ruling(row):
                    raise ValueError(f"conflicting_scene_report:{identity}")
                continue
        groups[key][identity] = row
    result = []
    for (task, judge, controller, controller_id, condition_id), by_id in sorted(groups.items()):
        result.append(
            {
                "task_id": task,
                "judge_hash": judge,
                "controller_kind": controller,
                "controller_id": controller_id,
                "condition_id": condition_id,
                **_group(list(by_id.values())),
            }
        )
    return {
        "schema": "evolabs.vtla_bench.scene_summary.v2",
        "groups": result,
        "tactile_dependence": tactile_dependence(groups),
        "condition_drops": condition_drops(groups),
        "distribution_drops": distribution_drops(groups),
        "leaderboard_eligible": False,
        "unrecorded_requests": None,
        "notes": [
            "Only recorded episodes are counted; unstarted requests are not inferred.",
            "Rule versions and controller sources remain separate; no cross-task total score.",
            "Success intervals are Wilson 95%; TRI pairs intact and masked runs by instance_id.",
            "condition_drops pairs every other tactile condition with intact by instance_id.",
        ],
    }
