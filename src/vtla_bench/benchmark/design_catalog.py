"""评测体系目录：六个任务的维度、条件、阶段、指标与触觉必要性设计，供平台展示。

只描述"怎么评"；任务能否在某个节点上跑（评测配置、仿真环境）是执行方的事实，由平台自己标注。
"""

from __future__ import annotations

import pathlib
import re

import yaml

from . import spec as sp
from .generalization import FUNNEL_STAGES, load_generalization_profile
from .scenes.catalog import available_scene_tasks, load_scene_task
from .seed_suites import catalog_rows as seed_suite_rows

SCHEMA = "evolabs.vtla_bench.benchmark_catalog.v1"
PATH = pathlib.Path(__file__).parent / "config" / "benchmark_catalog_v1.yaml"

DIMENSION_ORDER = (
    ("geometric_layout", "布局"),
    ("visual_appearance", "视觉"),
    ("object_physics", "物理"),
    ("sensor_perturbation", "传感"),
    ("semantic_grounding", "语义"),
)

FUNNEL_SHORT_TITLES = {
    "L1_approach": "入盒",
    "L2a_touch": "触球",
    "L2_grasp": "稳持",
    "L3_lift": "抬出",
    "L4_place": "放稳",
}

SCENE_KEY_TO_BENCH_TASK = {
    "w4_blind_grasp_yellow_ball": "yellow_ball_asset_random_v2",
    "s1_can_slip": "s1_grasp_slip_recovery",
    "s2_inhand_reorientation": "s2_inhand_reorient",
    "s3_blind_peg_in_hole": "s3_blind_insertion",
    "s4_bimanual_screw": "s4_bimanual_screw",
    "s5_tactile_handover": "s5_tactile_handover",
    "s6_vbd_cup_stack": "s6_vbd_cup_stack",
    "s7_vbd_blind_ball_grasp": "s7_vbd_blind_ball_grasp",
}

W4_TASK_ALIASES = sp.W4_TASK_ALIASES
TASK_ALIASES = dict(sp.TASK_ALIASES)


def _bbt_task(task_id, shown):
    resolved = sp.load_resolved_task(task_id)
    weights = resolved.rules.value("scoring.milestone_weights")
    return {
        "task_id": task_id,
        "family": "bbt",
        "title": shown["title"],
        "instruction": shown["instruction"],
        "hands": list(resolved.task.allowed_hands),
        "timeout_s": resolved.task.timeout_s,
        "stages": list(weights),
        "stage_weights": dict(weights),
        "rule_version": resolved.rules.version,
        "spec_sha256": resolved.spec_sha256,
        "tactile": shown["tactile"],
        "metrics": shown["metrics"],
        "dimensions": shown["dimensions"],
        "planned_dimensions": shown["planned_dimensions"],
        "judge_ready": True,
    }


def _scene_task(task_id, raw):
    task = load_scene_task(task_id)
    data = task.data
    return {
        "task_id": task_id,
        "family": "scene",
        "title": data["title"],
        "instruction": data["instruction"],
        "hands": data["hands"],
        "timeout_s": data["timeout_s"],
        "stages": data["stages"],
        "stage_weights": data["stage_weights"],
        "rule_version": task.version,
        "spec_sha256": task.spec_sha256,
        "tactile": data["tactile"],
        "metrics": data["metrics"],
        "quality": data["quality"],
        "randomization": data["randomization"],
        "evidence": data["evidence"],
        "dimensions": raw["scene_dimensions"],
        "planned_dimensions": raw["scene_planned_dimensions"],
        "judge_ready": True,
    }


def _check_tactile_conditions(rows):
    """触觉条件：intact / masked 不带因子，其余必须指向扰动 profile 里的触觉因子与 L1/L2。"""
    from .perturb import available_factors

    factors = set(available_factors()["tactile"])
    seen = set()
    for row in rows:
        name = row["id"]
        if name in seen:
            raise ValueError(f"benchmark_catalog_condition_duplicate:{name}")
        seen.add(name)
        if name in ("intact", "masked"):
            if "factor" in row or "level" in row:
                raise ValueError(f"benchmark_catalog_condition_factor_unexpected:{name}")
        elif row.get("factor") not in factors or row.get("level") not in ("L1", "L2"):
            raise ValueError(f"benchmark_catalog_condition_factor_invalid:{name}")
    if not {"intact", "masked"} <= seen:
        raise ValueError("benchmark_catalog_condition_baseline_missing")


def build_generalization_catalog(
    base_ood_factors: list[dict] | None = None,
) -> tuple[dict, list[dict], set[str]]:
    """从泛化单源 YAML 构建平台泛化规格与合并后的 ``conditions.ood_factors``。"""
    prof = load_generalization_profile()
    dims_raw = prof["dimensions"]
    dim_titles = {dim_id: str(dims_raw[dim_id]["label"]) for dim_id, _ in DIMENSION_ORDER}
    dimensions = [
        {
            "id": dim_id,
            "title": str(dims_raw[dim_id]["label"]),
            "short_title": short,
            "weight": float(dims_raw[dim_id]["weight"]),
            "detail": str(dims_raw[dim_id]["description"]),
        }
        for dim_id, short in DIMENSION_ORDER
    ]
    raw_funnel = prof.get("subtask_funnel") or {}
    funnel_stages = [
        {
            "id": stage_id,
            "title": str((raw_funnel.get(stage_id) or {}).get("label") or stage_id),
            "short_title": FUNNEL_SHORT_TITLES[stage_id],
        }
        for stage_id in FUNNEL_STAGES
    ]

    w4_task_id = SCENE_KEY_TO_BENCH_TASK["w4_blind_grasp_yellow_ball"]
    w4_factors: list[dict] = []
    for cond, meta in (prof.get("scenarios") or {}).items():
        if (
            cond == prof.get("baseline_condition", "id")
            or meta.get("alias_of")
            or not cond.startswith("ood.")
        ):
            continue
        factor_id = cond.partition(".")[2]
        title = str(meta.get("title") or "").strip()
        if not title:
            raise ValueError(f"benchmark_catalog_ood_title_missing:{cond}")
        dim = str(meta["dimension"])
        w4_factors.append(
            {
                "id": factor_id,
                "condition_id": cond,
                "title": title,
                "description": str(meta.get("description") or ""),
                "scene_code": str(meta.get("scene_code") or cond),
                "dimension": dim,
                "dimension_title": dim_titles.get(dim, dim),
                "evaluation_role": str(meta.get("evaluation_role", "benchmark_denominator")),
                "factor_group": str(meta.get("factor_group") or factor_id),
                "core_suite": bool(meta.get("core_suite", False)),
                "tasks": [w4_task_id],
            }
        )

    tasks_map: dict[str, dict] = {}
    implemented_tasks: set[str] = set()
    scene_catalog = prof.get("scene_catalog") or {}
    for scene_key, bench_task_id in SCENE_KEY_TO_BENCH_TASK.items():
        entry = scene_catalog.get(scene_key) or {}
        raw_status = str(entry.get("status") or "planned_spec")
        status = "implemented" if raw_status in ("implemented", "implemented_and_gated") else "planned"
        if status == "implemented":
            implemented_tasks.add(bench_task_id)
        if scene_key == "w4_blind_grasp_yellow_ball":
            task_factors = [dict(f) for f in w4_factors]
        else:
            task_factors = []
            for cond, meta in (entry.get("ood_conditions") or {}).items():
                if not cond.startswith("ood."):
                    continue
                factor_id = cond.partition(".")[2]
                title = str(meta.get("title") or "").strip()
                if not title:
                    raise ValueError(f"benchmark_catalog_ood_title_missing:{scene_key}:{cond}")
                dim = str(meta["dimension"])
                role = str(
                    meta.get("evaluation_role")
                    or ("planned" if status == "planned" else "benchmark_denominator")
                )
                is_core = (
                    bool(meta.get("core_suite", False)) if role == "benchmark_denominator" else False
                )
                task_factors.append(
                    {
                        "id": factor_id,
                        "condition_id": cond,
                        "title": title,
                        "description": str(meta.get("ood_spec") or ""),
                        "scene_code": str(meta.get("scene_code") or cond),
                        "dimension": dim,
                        "dimension_title": dim_titles.get(dim, dim),
                        "evaluation_role": role,
                        "factor_group": str(meta.get("factor_group") or factor_id),
                        "core_suite": is_core,
                        "tasks": [bench_task_id],
                    }
                )
        tasks_map[bench_task_id] = {
            "task_id": bench_task_id,
            "status": status,
            "core_conditions": [
                f["condition_id"]
                for f in task_factors
                if f["evaluation_role"] == "benchmark_denominator" and f["core_suite"]
            ],
            "variant_conditions": [
                f["condition_id"]
                for f in task_factors
                if f["evaluation_role"] == "benchmark_denominator" and not f["core_suite"]
            ],
            "probe_conditions": [
                f["condition_id"]
                for f in task_factors
                if f["evaluation_role"] == "closed_loop_probe"
            ],
            "planned_conditions": [
                f["condition_id"] for f in task_factors if f["evaluation_role"] == "planned"
            ],
            "factors": task_factors,
        }

    if w4_task_id in tasks_map:
        w4_base = tasks_map[w4_task_id]
        for alias_id in W4_TASK_ALIASES:
            if w4_base["status"] == "implemented":
                implemented_tasks.add(alias_id)
            tasks_map[alias_id] = {
                **w4_base,
                "task_id": alias_id,
                "alias_of": w4_task_id,
                "factors": [{**f, "tasks": [alias_id]} for f in w4_factors],
            }

    merged_by_id: dict[str, dict] = {}
    for row in base_ood_factors or ():
        merged_by_id[row["id"]] = dict(row)
    for bench_task_id, task_entry in tasks_map.items():
        if task_entry.get("status") != "implemented":
            continue
        for factor in task_entry.get("factors", []):
            if factor.get("evaluation_role") == "planned":
                continue
            fid = factor["id"]
            if fid in merged_by_id and "dimension" in merged_by_id[fid]:
                existing_tasks = list(merged_by_id[fid].get("tasks") or [])
                if bench_task_id not in existing_tasks:
                    merged_by_id[fid]["tasks"] = [*existing_tasks, bench_task_id]
            else:
                merged_by_id[fid] = {
                    **merged_by_id.get(fid, {}),
                    **factor,
                    "tasks": list(factor["tasks"]),
                }

    generalization_doc = {
        "schema": str(prof["generalization_schema"]),
        "suite": str(prof["suite"]),
        "version": str(prof["generalization_version"]),
        "baseline_condition": str(prof.get("baseline_condition", "id")),
        "solvability_gate_min_success": float(prof.get("solvability_gate_min_success", 0.70)),
        "task_aliases": dict(TASK_ALIASES),
        "dimensions": dimensions,
        "funnel_stages": funnel_stages,
        "tasks": tasks_map,
    }
    return generalization_doc, list(merged_by_id.values()), implemented_tasks


def benchmark_catalog():
    raw = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA:
        raise ValueError("benchmark_catalog_invalid")
    tasks = [_bbt_task(task_id, shown) for task_id, shown in raw["bbt_tasks"].items()]
    tasks += [_scene_task(task_id, raw) for task_id in available_scene_tasks()]
    generalization_doc, merged_ood_factors, implemented_gen_tasks = build_generalization_catalog(
        raw["conditions"]["ood_factors"]
    )
    for task in tasks:
        dims = list(task["dimensions"])
        planned = list(task["planned_dimensions"])
        if task["task_id"] in implemented_gen_tasks:
            if "generalization" not in dims:
                dims.append("generalization")
            planned = [d for d in planned if d != "generalization"]
        task["dimensions"] = dims
        task["planned_dimensions"] = planned
    known = {d["id"] for d in raw["dimensions"]}
    for task in tasks:
        if not set(task["dimensions"]) | set(task["planned_dimensions"]) <= known:
            raise ValueError(f"benchmark_catalog_dimension_unknown:{task['task_id']}")
        if set(task["stages"]) - raw["stage_titles"].keys():
            raise ValueError(f"benchmark_catalog_stage_title_missing:{task['task_id']}")
    conditions = {**raw["conditions"], "ood_factors": merged_ood_factors}
    _check_tactile_conditions(conditions["tactile"])
    factors = [row["id"] for row in conditions["ood_factors"]]
    if len(set(factors)) != len(factors) or not all(
        re.fullmatch(r"[a-z][a-z0-9_]*", f) for f in factors
    ):
        raise ValueError("benchmark_catalog_ood_factor_invalid")
    seed_suites = seed_suite_rows({tier["id"]: tier["episodes"] for tier in raw["tiers"]})
    task_ids = {task["task_id"] for task in tasks}
    for suite in seed_suites:
        if suite["task_id"] not in task_ids:
            raise ValueError(f"benchmark_catalog_seed_suite_task_unknown:{suite['id']}")
    return {
        "schema": SCHEMA,
        "version": raw["version"],
        "dimensions": raw["dimensions"],
        "score": raw["score"],
        "conditions": conditions,
        "tiers": raw["tiers"],
        "seed_suites": seed_suites,
        "stage_titles": raw["stage_titles"],
        "tasks": tasks,
        "generalization": generalization_doc,
    }
