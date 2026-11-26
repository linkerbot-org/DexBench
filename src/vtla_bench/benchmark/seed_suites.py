"""冻结的评测种子清单：每个评测集三档（快筛 / 正式 / 发布）嵌套的种子列表。

清单只回答"评哪些种子"：种子到场景采样值的映射在仿真侧，这里记录的偏离量只供审计和分层展示。
清单冻结后不改，换种子就升版本另起一个文件；两份权重比较、触觉条件配对都用同一份清单里的种子。
"""

from __future__ import annotations

import functools
import pathlib

import yaml

SCHEMA = "evolabs.vtla_bench.seed_suite.v1"
DIR = pathlib.Path(__file__).parent / "config" / "seed_suites"
TIERS = ("quick", "formal", "release")


class SeedSuiteError(ValueError):
    """清单不合法。reason_code 可 grep。"""


def available_seed_suites() -> list[str]:
    return sorted(path.stem for path in DIR.glob("*.yaml"))


@functools.lru_cache(maxsize=None)
def load_seed_suite(suite_id: str) -> dict:
    path = DIR / f"{suite_id}.yaml"
    if not path.is_file():
        raise SeedSuiteError(f"seed_suite_unknown:{suite_id}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA or raw.get("id") != suite_id:
        raise SeedSuiteError(f"seed_suite_invalid:{suite_id}")
    tiers = raw["tiers"]
    if tuple(tiers) != TIERS:
        raise SeedSuiteError(f"seed_suite_tiers_invalid:{suite_id}")
    previous: set[int] = set()
    for name in TIERS:
        seeds = [int(seed) for seed in tiers[name]]
        if len(set(seeds)) != len(seeds):
            raise SeedSuiteError(f"seed_suite_seed_duplicate:{suite_id}:{name}")
        if not previous <= set(seeds):
            raise SeedSuiteError(f"seed_suite_tiers_not_nested:{suite_id}:{name}")
        previous = set(seeds)
    strata = raw["strata"]
    for seed in previous:
        row = raw["seeds"].get(seed)
        if row is None or row["stratum"] not in strata:
            raise SeedSuiteError(f"seed_suite_seed_unannotated:{suite_id}:{seed}")
        low, high = strata[row["stratum"]]["bound_mm"]
        offset = abs(float(row["ball_offset_mm"]))
        if offset < low or (high is not None and offset > high):
            raise SeedSuiteError(f"seed_suite_stratum_mismatch:{suite_id}:{seed}")
    return raw


def tier_seeds(suite_id: str, tier: str) -> list[int]:
    if tier not in TIERS:
        raise SeedSuiteError(f"seed_suite_tier_unknown:{tier}")
    return [int(seed) for seed in load_seed_suite(suite_id)["tiers"][tier]]


def catalog_rows(tier_sizes: dict[str, int]) -> list[dict]:
    """目录里展示的清单摘要；档位集数必须与目录 ``tiers`` 一致。"""
    rows = []
    for suite_id in available_seed_suites():
        raw = load_seed_suite(suite_id)
        sizes = {name: len(raw["tiers"][name]) for name in TIERS}
        if sizes != tier_sizes:
            raise SeedSuiteError(f"seed_suite_tier_size_mismatch:{suite_id}")
        rows.append({
            "id": suite_id,
            "task_id": raw["task_id"],
            "version": raw["version"],
            "frozen_at": str(raw["frozen_at"]),
            "stratify_by": raw["stratify_by"],
            "strata": {name: spec["title"] for name, spec in raw["strata"].items()},
            "tiers": {name: [int(seed) for seed in raw["tiers"][name]] for name in TIERS},
        })
    return rows
