"""评测体系目录：六个任务的维度、条件、阶段、指标与触觉必要性设计，供平台展示。

只描述"怎么评"；任务能否在某个节点上跑（评测配置、仿真环境）是执行方的事实，由平台自己标注。
"""

from __future__ import annotations

import pathlib
import re

import yaml

from . import spec as sp
from .seed_suites import catalog_rows as seed_suite_rows
from .scenes.catalog import available_scene_tasks, load_scene_task

SCHEMA = "evolabs.vtla_bench.benchmark_catalog.v1"
PATH = pathlib.Path(__file__).parent / "config" / "benchmark_catalog_v1.yaml"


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


def benchmark_catalog():
    raw = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA:
        raise ValueError("benchmark_catalog_invalid")
    tasks = [_bbt_task(task_id, shown) for task_id, shown in raw["bbt_tasks"].items()]
    tasks += [_scene_task(task_id, raw) for task_id in available_scene_tasks()]
    known = {d["id"] for d in raw["dimensions"]}
    for task in tasks:
        if not set(task["dimensions"]) | set(task["planned_dimensions"]) <= known:
            raise ValueError(f"benchmark_catalog_dimension_unknown:{task['task_id']}")
        if set(task["stages"]) - raw["stage_titles"].keys():
            raise ValueError(f"benchmark_catalog_stage_title_missing:{task['task_id']}")
    _check_tactile_conditions(raw["conditions"]["tactile"])
    factors = [row["id"] for row in raw["conditions"]["ood_factors"]]
    if len(set(factors)) != len(factors) or not all(re.fullmatch(r"[a-z][a-z_]*", f) for f in factors):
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
        "conditions": raw["conditions"],
        "tiers": raw["tiers"],
        "seed_suites": seed_suites,
        "stage_titles": raw["stage_titles"],
        "tasks": tasks,
    }
