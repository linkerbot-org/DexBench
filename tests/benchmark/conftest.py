"""tests/benchmark 共用 fixture：用合成 episode 矩阵构造 judge 输入（无 Isaac、无 pxr）。"""

from __future__ import annotations

import pytest


@pytest.fixture
def benchmark_rules_v3():
    from dataclasses import replace

    from vtla_bench.benchmark import spec as sp

    def upgrade(spec):
        rules = sp.load_rule_bundle("0.3.0-draft")
        return replace(
            spec, rules=rules,
            spec_sha256=sp.spec_sha256(spec.task, rules, spec.runtime, spec.sensor, spec.scene),
        )

    return upgrade


@pytest.fixture(scope="session")
def benchmark_episodes(tmp_path_factory):
    """``(case_name, runtime_profile=None) -> (EpisodeRecord, ResolvedTaskSpec)``。"""

    from vtla_bench.benchmark import episode as ep
    from vtla_bench.benchmark import spec as sp
    from vtla_bench.benchmark import synthetic as sy

    root = tmp_path_factory.mktemp("benchmark_episodes")
    cache: dict[tuple[str, str | None], tuple[object, object]] = {}

    def build(case_name: str, runtime_profile: str | None = None):
        key = (case_name, runtime_profile)
        if key not in cache:
            case = sy.CASES[case_name]
            resolved = sp.load_resolved_task(case.task_id, runtime_override=runtime_profile)
            if case.verified_occlusion:
                resolved = sy.spec_with_verified_occlusion(resolved)
            directory = root / (runtime_profile or "default")
            path = sy.make_episode(case, directory, resolved, episode_uuid=case_name)
            cache[key] = (ep.load_episode(path), resolved)
        return cache[key]

    return build
