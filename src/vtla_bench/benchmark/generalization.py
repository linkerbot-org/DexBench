"""VTLA Benchmark “泛化能力（Generalization）”维度评测汇总与子任务漏斗分析。

将五类标准泛化子维度（``visual_appearance``、``geometric_layout``、``object_physics``、
``sensor_perturbation``、``semantic_grounding``）、两层评测角色（``benchmark_denominator`` 可解基准分母
vs ``closed_loop_probe`` VLA 闭环自适应探针）、因子组去重（``factor_group``）、缺失条件覆盖率与
Fail-Closed 计分以及 L1–L4 (+L2a) 四阶段子任务漏斗整合为统一的离线聚合接口。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import yaml

from .aggregate import wilson_ci
from .spec import PROFILE_DIR

GENERALIZATION_SCHEMA = "evolabs.vtla_bench.generalization.v0"
DEFAULT_GENERALIZATION_VERSION = "0.2.0-draft"
COMPAT_PROFILE_FILENAME = "generalization_0.1.0-draft.yaml"
DEFAULT_MIN_ID_SUCCESS_RATE = 0.20
DEFAULT_MIN_ID_EPISODES = 3
CANONICAL_DIMENSIONS = (
    "visual_appearance",
    "geometric_layout",
    "object_physics",
    "sensor_perturbation",
    "semantic_grounding",
)
VALID_EVALUATION_ROLES = (
    "baseline",
    "benchmark_denominator",
    "closed_loop_probe",
    "planned",
)
FUNNEL_STAGES = ("L1_approach", "L2a_touch", "L2_grasp", "L3_lift", "L4_place")


class GeneralizationError(ValueError):
    """泛化能力维度配置或输入报告不合法。"""


def _validate_profile_dimensions_and_scenarios(data: Mapping[str, Any]) -> None:
    dims_cfg = data.get("dimensions")
    if not isinstance(dims_cfg, Mapping) or not dims_cfg:
        raise GeneralizationError("generalization_profile_dimensions_missing")
    for dim in dims_cfg:
        if dim not in CANONICAL_DIMENSIONS:
            raise GeneralizationError(f"generalization_unknown_dimension:profile:{dim}")
    scenarios_cfg = data.get("scenarios") or {}
    base_cond = str(data.get("baseline_condition", "id"))
    for cond, meta in scenarios_cfg.items():
        if not isinstance(meta, Mapping):
            raise GeneralizationError(f"generalization_scenario_invalid:{cond}")
        role = str(meta.get("evaluation_role", "benchmark_denominator"))
        if role not in VALID_EVALUATION_ROLES:
            raise GeneralizationError(f"generalization_unknown_role:{cond}:{role}")
        dim = str(meta.get("dimension", ""))
        if cond == base_cond or role == "baseline":
            if dim not in ("baseline", *CANONICAL_DIMENSIONS):
                raise GeneralizationError(f"generalization_unknown_dimension:{cond}:{dim}")
        elif dim not in dims_cfg or dim not in CANONICAL_DIMENSIONS:
            raise GeneralizationError(f"generalization_unknown_dimension:{cond}:{dim}")


def load_generalization_profile(version: str = DEFAULT_GENERALIZATION_VERSION) -> dict[str, Any]:
    """加载泛化能力维度 profile（兼容 ``generalization_0.1.0-draft.yaml`` 单源规格文件）。"""
    path = PROFILE_DIR / f"generalization_{version}.yaml"
    if not path.is_file() and version == DEFAULT_GENERALIZATION_VERSION:
        compat_path = PROFILE_DIR / COMPAT_PROFILE_FILENAME
        if compat_path.is_file():
            path = compat_path
    if not path.is_file():
        raise GeneralizationError(f"generalization_profile_not_found:{version}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("generalization_schema") != GENERALIZATION_SCHEMA:
        raise GeneralizationError(f"generalization_profile_schema_invalid:{path}")
    if version == DEFAULT_GENERALIZATION_VERSION and path.name == COMPAT_PROFILE_FILENAME:
        if str(data.get("generalization_version", "")) != version:
            raise GeneralizationError(f"generalization_profile_not_found:{version}")
    _validate_profile_dimensions_and_scenarios(data)
    return data


def _checker_passed(report: Mapping[str, Any], names: Sequence[str]) -> bool:
    target = set(names)
    for item in report.get("checker_evidence") or []:
        if isinstance(item, Mapping) and item.get("name") in target and bool(item.get("passed")):
            return True
    return False


def _milestone_achieved(report: Mapping[str, Any], names: Sequence[str]) -> bool:
    target = set(names)
    per_obj = report.get("per_object_attempts") or {}
    if isinstance(per_obj, Mapping):
        for entry in per_obj.values():
            if not isinstance(entry, Mapping):
                continue
            milestones = entry.get("milestones") or {}
            if any(bool(milestones.get(name)) for name in target):
                return True
            for attempt in entry.get("attempts") or []:
                if isinstance(attempt, Mapping):
                    att_m = attempt.get("milestones") or {}
                    if any(att_m.get(name) is not None for name in target):
                        return True
    return False


_SCENE_STAGE_GROUPS = {
    "L1_approach": frozenset({"reach_inside", "grasp", "stabilize", "donor_hold"}),
    "L2a_touch": frozenset({"touch", "grasp", "stabilize", "donor_hold"}),
    "L2_grasp": frozenset({"grasp", "stabilize", "donor_hold"}),
    "L3_lift": frozenset({
        "lift", "load", "arrest", "lift_hold", "transport", "reorient",
        "aligned", "inserted", "turn", "detach", "overlap", "receiver_hold",
        "align", "nest", "lift_clear",
    }),
    "L4_place": frozenset({"place", "seated", "hold", "release", "settle"}),
}


def _is_report_success(report: Mapping[str, Any]) -> bool:
    if report.get("report_schema") == "evolabs.vtla_bench.scene_report.v1":
        return report.get("outcome") == "passed" or report.get("success") is True
    return bool(report.get("S", 0) == 1 or report.get("success") is True)


def _prepare_scored_reports(reports: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """按 episode_uuid 去重仅保留最终 attempt，并排除非模型故障的未定回合（policy_fault 留在分母）。"""
    deduped: list[Mapping[str, Any]] = []
    by_uuid: dict[str, tuple[int, int]] = {}
    for rep in reports:
        uid = rep.get("episode_uuid")
        if isinstance(uid, str) and uid:
            attempt = int(rep.get("attempt_index", 0) or 0)
            prev = by_uuid.get(uid)
            if prev is None:
                by_uuid[uid] = (attempt, len(deduped))
                deduped.append(rep)
            elif attempt >= prev[0]:
                deduped[prev[1]] = rep
                by_uuid[uid] = (attempt, prev[1])
        else:
            deduped.append(rep)

    scored: list[Mapping[str, Any]] = []
    for rep in deduped:
        outcome = rep.get("outcome")
        if outcome in ("platform_fault", "insufficient_evidence", "stopped"):
            continue
        if outcome != "policy_fault" and int(rep.get("n_platform_faults", 0) or 0) > 0:
            continue
        scored.append(rep)
    return scored


def subtask_funnel_from_report(report: Mapping[str, Any]) -> dict[str, bool]:
    """从单集 BBT 或公开七场景（S1–S7）judge report 提取单调闭合的 L1–L4 (+L2a) 子任务阶段达成布尔值。"""
    if report.get("report_schema") == "evolabs.vtla_bench.scene_report.v1" or isinstance(
        report.get("stages"), Mapping
    ):
        passed_stages = {
            str(k) for k, v in (report.get("stages") or {}).items()
            if (isinstance(v, Mapping) and v.get("passed")) or v is True
        }
        l4 = _is_report_success(report) or bool(passed_stages & _SCENE_STAGE_GROUPS["L4_place"])
        l3 = l4 or bool(passed_stages & _SCENE_STAGE_GROUPS["L3_lift"])
        l2 = l3 or bool(passed_stages & _SCENE_STAGE_GROUPS["L2_grasp"])
        l2a = l2 or bool(passed_stages & _SCENE_STAGE_GROUPS["L2a_touch"])
        l1 = l2a or bool(passed_stages & _SCENE_STAGE_GROUPS["L1_approach"])
        return {
            "L1_approach": l1, "L2a_touch": l2a, "L2_grasp": l2, "L3_lift": l3, "L4_place": l4,
        }

    l4 = bool(report.get("S", 0) == 1 or report.get("success") is True) or _checker_passed(
        report, ("all_done",)
    )
    l3 = (
        l4
        or _checker_passed(report, ("lift_clear",))
        or _milestone_achieved(report, ("lift_clear", "above_target", "release_in", "settled_in"))
    )
    l2 = l3 or _checker_passed(report, ("caged", "held"))
    l2a = (
        l2
        or _checker_passed(report, ("touch",))
        or _milestone_achieved(report, ("touch",))
        or float(report.get("P_peak", report.get("P", 0.0)) or 0.0) > 0.0
    )
    l1 = l2a or _checker_passed(report, ("reach_inside",))
    return {
        "L1_approach": bool(l1),
        "L2a_touch": bool(l2a),
        "L2_grasp": bool(l2),
        "L3_lift": bool(l3),
        "L4_place": bool(l4),
    }


def aggregate_subtask_funnel(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """聚合一组 episode 报告的 L1–L4 (+L2a) 阶段达成率与相邻阶段条件转化率。"""
    n = len(reports)
    counts = dict.fromkeys(FUNNEL_STAGES, 0)
    for rep in reports:
        flags = subtask_funnel_from_report(rep)
        for stage in FUNNEL_STAGES:
            if flags[stage]:
                counts[stage] += 1
    rates = {stage: (counts[stage] / n if n > 0 else 0.0) for stage in FUNNEL_STAGES}
    transitions = (
        ("L1_to_L2a", "L1_approach", "L2a_touch"),
        ("L2a_to_L2", "L2a_touch", "L2_grasp"),
        ("L2_to_L3", "L2_grasp", "L3_lift"),
        ("L3_to_L4", "L3_lift", "L4_place"),
    )
    conditional: dict[str, float | None] = {}
    for key, prev_s, next_s in transitions:
        denom = counts[prev_s]
        conditional[key] = (counts[next_s] / denom) if denom > 0 else None
    bottleneck: str | None = None
    if n > 0 and counts["L4_place"] < n:
        drops = [
            ("L1_approach", n - counts["L1_approach"]),
            ("L2a_touch", counts["L1_approach"] - counts["L2a_touch"]),
            ("L2_grasp", counts["L2a_touch"] - counts["L2_grasp"]),
            ("L3_lift", counts["L2_grasp"] - counts["L3_lift"]),
            ("L4_place", counts["L3_lift"] - counts["L4_place"]),
        ]
        bottleneck = max(drops, key=lambda item: item[1])[0]
    return {
        "n_episodes": n,
        "counts": counts,
        "rates": rates,
        "conditional_conversion": conditional,
        "primary_stage_bottleneck": bottleneck,
    }


def retention_ratio(ood_sr: float | None, id_sr: float | None) -> float | None:
    """计算单条件相对 ID 基线的保持率。

    当输入非有限或 ID 基线缺失（``id_sr is None``）/ 不可用（``id_sr <= 0.0``）时严格返回 ``None``。
    """
    if ood_sr is None or id_sr is None:
        return None
    ood_val, id_val = float(ood_sr), float(id_sr)
    if not (math.isfinite(ood_val) and math.isfinite(id_val)) or id_val <= 0.0:
        return None
    return float(np.clip(ood_val / id_val, 0.0, 1.0))


def summarize_generalization_runs(
    runs_by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    profile: Mapping[str, Any] | None = None,
    strict_coverage: bool = False,
    min_id_success_rate: float | None = None,
    min_id_episodes: int | None = None,
) -> dict[str, Any]:
    """按泛化维度标准聚合多条件 judge 报告（区分可解分母与闭环探针、因子组去重与覆盖率/Fail-Closed 计分）。

    Args:
        runs_by_condition: 条件名到单集 judge report 序列的映射。
        profile: 自定义泛化 profile 字典；默认加载 ``0.2.0-draft`` 单源规格。
        strict_coverage: 若为 True，当存在未运行的 canonical ``benchmark_denominator`` 条件时立即抛出
            ``GeneralizationError("generalization_missing_denominator_conditions:...")``（Fail-Closed）。
        min_id_success_rate: 低 ID 基线噪声警示门槛（默认 ``0.20``）；当 ``0 < id_sr < min_id_success_rate``
            且产出保持率时，输出 ``low_id_baseline_warning=True`` 及 ``"low_id_baseline"`` 警示码。
        min_id_episodes: 小样本 ID 基线警示门槛（默认 ``3``）；当 ``0 < n_id < min_id_episodes``
            且产出保持率时，输出 ``small_id_sample_warning=True`` 及 ``"small_id_sample"`` 警示码。
    """
    prof = dict(profile) if profile is not None else load_generalization_profile()
    _validate_profile_dimensions_and_scenarios(prof)
    scenarios_cfg = prof.get("scenarios") or {}
    dims_cfg = prof.get("dimensions") or {}
    base_cond = str(prof.get("baseline_condition", "id"))
    min_gate = float(prof.get("solvability_gate_min_success", 0.70))
    eff_min_id_sr = float(
        prof.get("min_id_success_rate", DEFAULT_MIN_ID_SUCCESS_RATE)
        if min_id_success_rate is None
        else min_id_success_rate
    )
    eff_min_id_n = int(
        prof.get("min_id_episodes", DEFAULT_MIN_ID_EPISODES)
        if min_id_episodes is None
        else min_id_episodes
    )

    planned_tasks = {
        str(entry.get("task_id") or key)
        for key, entry in (prof.get("scene_catalog") or {}).items()
        if isinstance(entry, Mapping)
        and str(entry.get("status") or "planned_spec") not in ("implemented", "implemented_and_gated")
    }
    base_reports = _prepare_scored_reports(runs_by_condition.get(base_cond, ()))
    id_n = len(base_reports)
    id_sr: float | None = None
    id_reason: str | None = "id_baseline_missing"
    if base_reports:
        id_ok = sum(1 for r in base_reports if _is_report_success(r))
        id_sr = id_ok / id_n
        id_reason = "id_baseline_zero" if id_sr <= 0.0 else None

    scenario_rows: dict[str, dict[str, Any]] = {}
    denom_retentions: list[float] = []
    denom_srs: list[float] = []
    probe_srs: list[float] = []
    by_dim_srs: dict[str, list[float]] = {dim: [] for dim in dims_cfg}
    by_dim_active_scenarios: dict[str, int] = dict.fromkeys(dims_cfg, 0)
    by_dim_active_fgs: dict[str, set[str]] = {dim: set() for dim in dims_cfg}
    by_dim_retentions: dict[str, list[float]] = {dim: [] for dim in dims_cfg}
    by_dim_fg_retentions: dict[str, dict[str, list[float]]] = {dim: {} for dim in dims_cfg}
    all_fg_retentions: dict[str, list[float]] = {}
    canonical_cond_retentions: dict[str, list[float]] = {}
    present_canonical_denom: set[str] = set()

    for cond, raw_reports in runs_by_condition.items():
        if cond not in scenarios_cfg:
            raise GeneralizationError(f"generalization_unknown_condition:{cond}")
        meta = scenarios_cfg[cond]
        role = str(meta.get("evaluation_role", "benchmark_denominator"))
        dim = str(meta.get("dimension", ""))
        if cond != base_cond and role != "baseline":
            if dim not in dims_cfg or dim not in CANONICAL_DIMENSIONS:
                raise GeneralizationError(f"generalization_unknown_dimension:{cond}:{dim}")

        reports = _prepare_scored_reports(raw_reports)
        n = len(reports)
        ok = sum(1 for r in reports if _is_report_success(r))
        sr = ok / n if n > 0 else 0.0
        ci_lo, ci_hi = wilson_ci(ok, n) if n > 0 else (None, None)
        p_vals = [float(r.get("P", r.get("progress", 0.0)) or 0.0) for r in reports]
        mean_p = float(np.mean(p_vals)) if p_vals else 0.0
        fg = str(meta.get("factor_group") or meta.get("alias_of") or cond)
        canonical_cond = str(meta.get("alias_of") or cond)
        core_suite = bool(meta.get("core_suite", False))
        is_planned_run = bool(reports) and all(
            str(r.get("task_id") or "") in planned_tasks for r in reports
        )
        if cond == base_cond:
            ret = 1.0 if (n > 0 and id_reason is None) else None
        else:
            ret = retention_ratio(sr, id_sr) if n > 0 else None
        delta_sr = None if (cond == base_cond or id_sr is None or n == 0) else (sr - id_sr)
        funnel = aggregate_subtask_funnel(reports)

        scenario_rows[cond] = {
            "condition": cond,
            "canonical_condition": canonical_cond,
            "title": str(meta.get("title") or meta.get("scene_code") or cond),
            "scene_code": str(meta.get("scene_code", cond)),
            "dimension": dim,
            "factor_group": fg,
            "evaluation_role": "planned" if (is_planned_run and cond != base_cond) else role,
            "core_suite": False if is_planned_run else core_suite,
            "n_episodes": n,
            "successes": ok,
            "success_rate": sr,
            "success_ci95": [ci_lo, ci_hi],
            "mean_progress": mean_p,
            "retention_vs_id": ret,
            "delta_sr_vs_id": delta_sr,
            "solvability_gate": "pass" if sr >= min_gate else "fail",
            "subtask_funnel": funnel,
        }
        if cond != base_cond and n > 0 and not is_planned_run:
            if role == "benchmark_denominator":
                denom_srs.append(sr)
                by_dim_srs[dim].append(sr)
                by_dim_active_scenarios[dim] += 1
                by_dim_active_fgs[dim].add(fg)
                present_canonical_denom.add(canonical_cond)
                if ret is not None:
                    denom_retentions.append(ret)
                    by_dim_retentions[dim].append(ret)
                    by_dim_fg_retentions[dim].setdefault(fg, []).append(ret)
                    all_fg_retentions.setdefault(fg, []).append(ret)
                    canonical_cond_retentions.setdefault(canonical_cond, []).append(ret)
            elif role == "closed_loop_probe":
                probe_srs.append(sr)

    # 计算期望的 canonical 分母条件集合与 core_suite 条件集合（仅统计 benchmark_denominator，兼容 alias_of 映射）
    expected_denom_conds: list[str] = []
    expected_core_conds: list[str] = []
    expected_dim_fgs: dict[str, list[str]] = {dim: [] for dim in dims_cfg}
    for cond, meta in scenarios_cfg.items():
        if cond == base_cond or meta.get("alias_of"):
            continue
        role = str(meta.get("evaluation_role", "benchmark_denominator"))
        if role == "benchmark_denominator":
            expected_denom_conds.append(cond)
            if bool(meta.get("core_suite", False)):
                expected_core_conds.append(cond)
            dim = str(meta.get("dimension", ""))
            fg = str(meta.get("factor_group") or cond)
            if dim in expected_dim_fgs and fg not in expected_dim_fgs[dim]:
                expected_dim_fgs[dim].append(fg)

    present_denom_conds = [c for c in expected_denom_conds if c in present_canonical_denom]
    missing_denom_conds = [c for c in expected_denom_conds if c not in present_canonical_denom]
    denom_coverage = (
        len(present_denom_conds) / len(expected_denom_conds) if expected_denom_conds else 1.0
    )

    present_core_conds = [c for c in expected_core_conds if c in present_canonical_denom]
    missing_core_conds = [c for c in expected_core_conds if c not in present_canonical_denom]
    core_coverage = (
        len(present_core_conds) / len(expected_core_conds) if expected_core_conds else 1.0
    )

    if strict_coverage and missing_denom_conds:
        raise GeneralizationError(
            f"generalization_missing_denominator_conditions:{','.join(missing_denom_conds)}"
        )

    applicable_weight_sum = sum(
        float(dims_cfg[d].get("weight", 0.0))
        for d in dims_cfg
        if (expected_dim_fgs.get(d) or []) and float(dims_cfg[d].get("weight", 0.0)) > 0
    )
    retention_reason: str | None = (
        id_reason if id_reason is not None else ("not_applicable" if applicable_weight_sum <= 0 else None)
    )

    fail_closed_denom_vals: list[float] = []
    fail_closed_core_vals: list[float] = []
    present_core_vals: list[float] = []
    if retention_reason is None:
        fail_closed_denom_vals = [
            float(np.mean(canonical_cond_retentions[c])) if c in canonical_cond_retentions else 0.0
            for c in expected_denom_conds
        ]
        fail_closed_core_vals = [
            float(np.mean(canonical_cond_retentions[c])) if c in canonical_cond_retentions else 0.0
            for c in expected_core_conds
        ]
        present_core_vals = [
            float(np.mean(canonical_cond_retentions[c]))
            for c in present_core_conds
            if c in canonical_cond_retentions
        ]

    dimension_summary: dict[str, dict[str, Any]] = {}
    weighted_num = 0.0
    weighted_den = 0.0
    fc_weighted_num = 0.0
    fc_weighted_den = 0.0
    active_dim_means: list[float] = []
    fc_dim_means: list[float] = []

    for dim, cfg in dims_cfg.items():
        exp_fgs = expected_dim_fgs.get(dim) or []
        applicable = len(exp_fgs) > 0
        weight = float(cfg.get("weight", 0.0))
        effective_weight = (
            (weight / applicable_weight_sum)
            if (applicable and weight > 0 and applicable_weight_sum > 0)
            else 0.0
        )
        srs = by_dim_srs.get(dim) or []
        mean_sr = float(np.mean(srs)) if srs else None

        if not applicable or id_reason is not None:
            fg_means: dict[str, float] = {}
            mean_ret: float | None = None
            raw_mean_ret: float | None = None
            fc_dim_ret: float | None = None
        else:
            vals = by_dim_retentions.get(dim) or []
            fg_map = by_dim_fg_retentions.get(dim) or {}
            fg_means = {fg: float(np.mean(fg_vals)) for fg, fg_vals in fg_map.items() if fg_vals}
            mean_ret = float(np.mean(list(fg_means.values()))) if fg_means else None
            raw_mean_ret = float(np.mean(vals)) if vals else None
            fc_fg_vals = [fg_means.get(fg, 0.0) for fg in exp_fgs]
            fc_dim_ret = float(np.mean(fc_fg_vals))

        dimension_summary[dim] = {
            "label": str(cfg.get("label", dim)),
            "applicable": applicable,
            "weight": weight,
            "effective_weight": effective_weight,
            "n_active_scenarios": by_dim_active_scenarios[dim],
            "n_active_factor_groups": len(by_dim_active_fgs[dim]),
            "n_expected_factor_groups": len(exp_fgs),
            "factor_group_retentions": fg_means,
            "mean_retention": mean_ret,
            "raw_scenario_mean_retention": raw_mean_ret,
            "fail_closed_retention": fc_dim_ret,
            "mean_success_rate": mean_sr,
        }
        if mean_ret is not None:
            active_dim_means.append(mean_ret)
            if weight > 0:
                weighted_num += weight * mean_ret
                weighted_den += weight
        if fc_dim_ret is not None:
            fc_dim_means.append(fc_dim_ret)
            if effective_weight > 0:
                fc_weighted_num += effective_weight * fc_dim_ret
                fc_weighted_den += effective_weight

    dedup_fg_vals = (
        [float(np.mean(v)) for v in all_fg_retentions.values() if v]
        if retention_reason is None
        else []
    )

    low_id_baseline_warning = bool(
        retention_reason is None and id_sr is not None and 0.0 < id_sr < eff_min_id_sr
    )
    small_id_sample_warning = bool(
        retention_reason is None and id_sr is not None and id_sr > 0.0 and 0 < id_n < eff_min_id_n
    )
    id_below_solvability_gate = bool(
        retention_reason is None and id_sr is not None and 0.0 < id_sr < min_gate
    )
    warnings: list[str] = []
    if low_id_baseline_warning:
        warnings.append("low_id_baseline")
    if small_id_sample_warning:
        warnings.append("small_id_sample")

    return {
        "generalization_schema": GENERALIZATION_SCHEMA,
        "generalization_version": str(prof.get("generalization_version", DEFAULT_GENERALIZATION_VERSION)),
        "suite": str(prof.get("suite", "VTLA-Generalization-v1")),
        "baseline_condition": base_cond,
        "baseline_episodes": id_n,
        "baseline_success_rate": id_sr,
        "min_id_success_rate": eff_min_id_sr,
        "min_id_episodes": eff_min_id_n,
        "solvability_gate_min_success": min_gate,
        "low_id_baseline_warning": low_id_baseline_warning,
        "small_id_sample_warning": small_id_sample_warning,
        "id_below_solvability_gate": id_below_solvability_gate,
        "warnings": warnings,
        "retention_unavailable_reason": retention_reason,
        "generalization_denominator_score": (
            float(np.mean(denom_retentions)) if (retention_reason is None and denom_retentions) else None
        ),
        "generalization_denominator_raw_sr": (
            float(np.mean(denom_srs)) if denom_srs else None
        ),
        "deduplicated_denominator_score": (
            float(np.mean(dedup_fg_vals)) if (retention_reason is None and dedup_fg_vals) else None
        ),
        "core_suite_retention_score": (
            float(np.mean(present_core_vals)) if (retention_reason is None and present_core_vals) else None
        ),
        "generalization_retention_macro": (
            float(np.mean(active_dim_means)) if (retention_reason is None and active_dim_means) else None
        ),
        "weighted_dimension_retention": (
            weighted_num / weighted_den if (retention_reason is None and weighted_den > 0) else None
        ),
        "fail_closed_denominator_score": (
            float(np.mean(fail_closed_denom_vals))
            if (retention_reason is None and fail_closed_denom_vals)
            else None
        ),
        "fail_closed_core_score": (
            float(np.mean(fail_closed_core_vals))
            if (retention_reason is None and fail_closed_core_vals)
            else None
        ),
        "fail_closed_retention_macro": (
            float(np.mean(fc_dim_means)) if (retention_reason is None and fc_dim_means) else None
        ),
        "fail_closed_weighted_retention": (
            fc_weighted_num / fc_weighted_den
            if (retention_reason is None and fc_weighted_den > 0)
            else None
        ),
        "denominator_coverage": denom_coverage,
        "expected_denominator_conditions": expected_denom_conds,
        "present_denominator_conditions": present_denom_conds,
        "missing_denominator_conditions": missing_denom_conds,
        "core_suite_coverage": core_coverage,
        "expected_core_conditions": expected_core_conds,
        "present_core_conditions": present_core_conds,
        "missing_core_conditions": missing_core_conds,
        "closed_loop_probe_score": float(np.mean(probe_srs)) if probe_srs else None,
        "dimensions": dimension_summary,
        "scenarios": scenario_rows,
    }


def _discover_episode_dirs(cond_dir: Any) -> list[Any]:
    from pathlib import Path

    from . import episode as ep

    root = Path(cond_dir)
    if not root.is_dir():
        return []
    if (root / ep.META_FILE).is_file():
        return [root]
    candidates: list[Path] = []
    for pattern in ("*", "b*/*", "b*/benchmark/*"):
        for item in sorted(root.glob(pattern)):
            if item.is_dir() and (item / ep.META_FILE).is_file() and item not in candidates:
                candidates.append(item)
    return candidates


def _resolve_episode_spec(ep_dir: Any):
    import json

    from . import episode as ep
    from . import spec as sp
    from .scenes.catalog import available_scene_tasks, load_scene_task

    meta = json.loads((ep_dir / ep.META_FILE).read_text(encoding="utf-8"))
    task_id = str(meta["task_id"])
    if task_id in available_scene_tasks():
        return load_scene_task(task_id)
    runtime = meta.get("runtime", {}).get("runtime_profile_id")
    task = sp.load_task_spec(sp.TASK_DIR / f"{task_id}.yaml")
    return sp.resolve_profiles(task, runtime_override=str(runtime) if runtime else None)


def _load_single_episode_reports(ep_dir: Any, judge_hash: str | None = None) -> list[dict[str, Any]]:
    import json
    from pathlib import Path

    from . import report as rp

    reports_dir = Path(ep_dir) / "reports"
    if not reports_dir.is_dir():
        return []
    candidates = sorted(reports_dir.glob("*.json"))
    if judge_hash is not None:
        candidates = [p for p in candidates if p.stem == judge_hash]
    rows: list[dict[str, Any]] = []
    for path in candidates:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("report_schema") in (None, rp.REPORT_SCHEMA):
            rows.append(payload)
    return rows


def load_condition_reports(
    cond_dir: Any,
    *,
    judge_hash: str | None = None,
) -> list[dict[str, Any]]:
    """从单个分布条件目录（支持 ``<cond>/b*/benchmark/episode_*`` 等层级）加载或现场判定 judge 报告。"""
    from pathlib import Path

    from . import episode as ep
    from . import report as rp
    from .judge import judge as judge_episode

    root = Path(cond_dir)
    if not root.is_dir():
        return []

    ep_dirs = _discover_episode_dirs(root)
    if ep_dirs:
        out: list[dict[str, Any]] = []
        for ep_dir in ep_dirs:
            existing = _load_single_episode_reports(ep_dir, judge_hash)
            if existing:
                out.append(existing[-1])
                continue
            if judge_hash is not None:
                continue
            record = ep.load_episode(ep_dir)
            spec = _resolve_episode_spec(ep_dir)
            result = judge_episode(record, spec, strict=False)
            rp.write_report(ep_dir, result)
            loaded = _load_single_episode_reports(ep_dir)
            if loaded:
                out.append(loaded[-1])
        if out:
            return out

    # 回退：兼容仅存放 reports/<hash>.json（无 state.npz）的目录结构
    direct = rp.load_reports(root, judge_hash)
    if direct:
        return direct
    out = []
    for sub in sorted(root.glob("b*")):
        if sub.is_dir():
            out.extend(rp.load_reports(sub, judge_hash))
            for bench in sorted(sub.glob("benchmark")):
                if bench.is_dir():
                    out.extend(rp.load_reports(bench, judge_hash))
    return out


def summarize_gate_report(
    gate_report: Mapping[str, Any],
    *,
    profile: Mapping[str, Any] | None = None,
    gate_dir: Any | None = None,
    judge_hash: str | None = None,
    strict_coverage: bool = False,
) -> dict[str, Any]:
    """将门禁脚本生成的 ``gate_report.json`` 转换为 VTLA Benchmark 泛化维度汇总。

    若提供 ``gate_dir`` 且同级存在 ``<cond>/b*/benchmark/episode_*`` 真实录制数据，自动加载/运行
    ``judge`` 提取真实 L1–L4 (+L2a) 子任务阶段漏斗，同时对齐门禁的成功口径（如 ``physical_success``）。
    """
    from pathlib import Path

    prof = dict(profile) if profile is not None else load_generalization_profile()
    dists = gate_report.get("distributions") or {}
    metric = str(gate_report.get("metric", "physical_success"))
    gate_task = gate_report.get("task") or gate_report.get("task_id")
    root = Path(gate_dir) if gate_dir is not None else None
    runs: dict[str, list[dict[str, Any]]] = {}
    for cond, entry in dists.items():
        n = int(entry.get("episodes", 0))
        ok = int(entry.get("successes", 0))
        entry_task = entry.get("task_id") or gate_task
        real_reports: list[dict[str, Any]] = []
        if root is not None and (root / cond).is_dir():
            real_reports = load_condition_reports(root / cond, judge_hash=judge_hash)

        if real_reports and (n == 0 or len(real_reports) == n):
            details = list(entry.get("episodes_detail") or [])
            real_ok = sum(1 for r in real_reports if _is_report_success(r))
            if not details and n > 0 and real_ok != ok:
                real_reports = []
            else:
                aligned: list[dict[str, Any]] = []
                for idx, rep in enumerate(real_reports):
                    row = dict(rep)
                    if entry_task and not row.get("task_id"):
                        row["task_id"] = entry_task
                    if idx < len(details):
                        det = details[idx]
                        is_ok = bool(det.get("physical_success") if metric == "physical_success" else det.get("success"))
                        row["S"] = 1 if is_ok else 0
                        row["success"] = is_ok
                        if is_ok:
                            row["P"] = max(float(row.get("P", 0.0) or 0.0), 1.0)
                            row["P_peak"] = max(float(row.get("P_peak", 0.0) or 0.0), 1.0)
                    aligned.append(row)
                runs[cond] = aligned
                continue
        synthetic_reports: list[dict[str, Any]] = []
        for idx in range(n):
            is_ok = idx < ok
            row_s: dict[str, Any] = {
                "S": 1 if is_ok else 0,
                "P": 1.0 if is_ok else 0.0,
                "P_peak": 1.0 if is_ok else 0.0,
            }
            if entry_task:
                row_s["task_id"] = entry_task
            synthetic_reports.append(row_s)
        runs[cond] = synthetic_reports
    summary = summarize_generalization_runs(runs, profile=prof, strict_coverage=strict_coverage)
    for cond, entry in dists.items():
        if cond in summary["scenarios"] and "paired_with_id" in entry:
            summary["scenarios"][cond]["paired_with_id"] = dict(entry["paired_with_id"])
            summary["scenarios"][cond]["failure_reasons"] = dict(entry.get("failure_reasons") or {})
    return summary


def build_generalization_catalog(
    base_ood_factors: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str]]:
    """公共入口：从单源泛化 YAML 构建平台目录泛化规格与合并后的 ``ood_factors``。"""
    from .design_catalog import build_generalization_catalog as _build

    return _build(base_ood_factors)


def _fmt_pct(val: Any) -> str:
    return "n/a" if val is None else f"{100.0 * float(val):.1f}%"


def generalization_markdown(summary: Mapping[str, Any]) -> str:
    """生成 VTLA Benchmark 泛化能力维度 Markdown 报告（区分基准分母、去重宏平均、Fail-Closed 覆盖率与闭环探针）。"""
    denom_score = summary.get("generalization_denominator_score")
    denom_sr = summary.get("generalization_denominator_raw_sr")
    macro_score = summary.get("generalization_retention_macro")
    weighted_score = summary.get("weighted_dimension_retention")
    fc_denom = summary.get("fail_closed_denominator_score")
    fc_weighted = summary.get("fail_closed_weighted_retention")
    denom_cov = summary.get("denominator_coverage")
    probe_score = summary.get("closed_loop_probe_score")
    missing = summary.get("missing_denominator_conditions") or []
    unavail_reason = summary.get("retention_unavailable_reason")

    lines = [
        f"# VTLA Benchmark · 泛化能力（Generalization）维度报告 · `{summary.get('suite')}`",
        "",
        (
            f"- **基准分母保持率 (`GeneralizationDenominatorScore`)**: `{_fmt_pct(denom_score)}`"
            f" （分母场景平均成功率 `{_fmt_pct(denom_sr)}`，覆盖率 `{_fmt_pct(denom_cov)}`"
            f"，Fail-Closed 分母得分 `{_fmt_pct(fc_denom)}`）"
        ),
        (
            f"- **五维去重宏平均保持率 (`generalization_retention_macro`)**: `{_fmt_pct(macro_score)}`"
            f" （五维实测加权 `{_fmt_pct(weighted_score)}`"
            f"，五维 Fail-Closed 加权 `{_fmt_pct(fc_weighted)}`）"
        ),
        f"- **VLA 闭环自适应探针分 (`ClosedLoopProbeScore`, G03b/G05/G07b)**: `{_fmt_pct(probe_score)}`",
        (
            f"- **分布内基线 (`{summary.get('baseline_condition', 'id')}`) 成功率**: "
            f"`{_fmt_pct(summary.get('baseline_success_rate'))}`"
        ),
    ]
    if unavail_reason:
        lines.append(f"- **保持率不可用原因 (`retention_unavailable_reason`)**: `{unavail_reason}`")
    if summary.get("warnings"):
        lines.append(f"- **统计噪声提示 (`warnings`)**: `{', '.join(summary['warnings'])}`")
    if missing:
        lines.append(f"- **未覆盖分母条件 (`missing_denominator_conditions`)**: `{', '.join(missing)}`")
    lines.extend(
        [
            "",
            "## 场景明细与 L1–L4 子任务阶段漏斗",
            "",
            "| 条件 | 编号 | 子维度 | 因子组 | 评测角色 | 成功/集数 | 成功率 | 保持率 | L1入盒 | L2a触球 | L2稳持 | L3抬出 | L4放稳 |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cond, row in (summary.get("scenarios") or {}).items():
        rates = (row.get("subtask_funnel") or {}).get("rates") or {}
        lines.append(
            f"| `{cond}` | {row['scene_code']} | `{row['dimension']}` | `{row.get('factor_group', '-')}` | `{row['evaluation_role']}` "
            f"| {row['successes']}/{row['n_episodes']} | {_fmt_pct(row['success_rate'])} "
            f"| {_fmt_pct(row['retention_vs_id'])} "
            f"| {_fmt_pct(rates.get('L1_approach'))} | {_fmt_pct(rates.get('L2a_touch'))} "
            f"| {_fmt_pct(rates.get('L2_grasp'))} | {_fmt_pct(rates.get('L3_lift'))} "
            f"| {_fmt_pct(rates.get('L4_place'))} |"
        )
    return "\n".join(lines) + "\n"
