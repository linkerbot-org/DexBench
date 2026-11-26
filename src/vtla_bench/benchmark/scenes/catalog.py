"""Discover versioned task definitions independently of UI or scene count."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

CATALOG_DIR = Path(__file__).parents[1] / "config/scene_suites"

#: Task ids already written by recorders (e.g. dexgen ``s1_can_slip``) -> catalog task id.
LEGACY_TASKS = {"s1_can_slip_v1": "s1_grasp_slip_recovery"}


def canonical_task_id(task_id):
    """Map a recorded legacy task id to its catalog id; other ids pass through unchanged."""
    return LEGACY_TASKS.get(task_id, task_id)


@dataclass(frozen=True)
class SceneTask:
    task_id: str
    data: dict
    version: str
    common: dict

    @property
    def evaluator(self):
        return self.data.get("evaluator", self.task_id)

    @property
    def spec_sha256(self):
        payload = {
            "task_id": self.task_id,
            "task": self.data,
            "common": self.common,
            "version": self.version,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def public(self):
        from .judge import EVALUATORS

        return {
            "task_id": self.task_id,
            **self.data,
            "common": self.common,
            "rule_version": self.version,
            "spec_sha256": self.spec_sha256,
            "release_ready": False,
            "evaluation_ready": self.evaluator in EVALUATORS,
            "execution_ready": False,
        }


def available_scene_tasks():
    return tuple(sorted(_definitions()))


def _definitions():
    definitions = {}
    for path in sorted(CATALOG_DIR.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            not isinstance(raw, dict)
            or raw.get("schema") != "evolabs.vtla_bench.scene_suite.v1"
            or raw.get("release_ready") is not False
            or not isinstance(raw.get("tasks"), dict)
            or not isinstance(raw.get("common"), dict)
            or not isinstance(raw.get("version"), str)
        ):
            raise ValueError(f"scene_catalog_invalid:{path.name}")
        for task_id, task in raw["tasks"].items():
            if not re.fullmatch(r"[a-z0-9_]+", task_id) or not isinstance(task, dict):
                raise ValueError(f"scene_task_invalid:{task_id}")
            if task_id in definitions:
                raise ValueError(f"scene_task_duplicate:{task_id}")
            required = {
                "title",
                "instruction",
                "hands",
                "timeout_s",
                "stages",
                "rules",
                "evidence",
                "randomization",
            }
            required |= {"stage_weights", "quality", "tactile", "metrics"}
            if required - task.keys():
                raise ValueError(f"scene_task_incomplete:{task_id}")
            weights = task["stage_weights"]
            if set(weights) != set(task["stages"]) or abs(sum(weights.values()) - 1) > 1e-9:
                raise ValueError(f"scene_task_stage_weights_invalid:{task_id}")
            if any(term.get("metric") not in task["metrics"] or term.get("good") == term.get("bad")
                   for term in task["quality"]):
                raise ValueError(f"scene_task_quality_invalid:{task_id}")
            definitions[task_id] = SceneTask(task_id, task, raw["version"], raw["common"])
    return definitions


def load_scene_task(task_id: str) -> SceneTask:
    definitions = _definitions()
    if task_id not in definitions:
        raise ValueError(f"scene_task_unknown:{task_id}")
    return definitions[task_id]
