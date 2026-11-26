"""VTLA Benchmark 的离线判定层（``O6-BBT``）。

纯 numpy，不 import 任何 Isaac / 引擎依赖，因此可以单测、可以在没有 GPU 的机器上
对历史 episode 重打分。引擎侧只负责按 ``recorder.TruthRecorder`` 的契约落盘。

入口：

- ``load_resolved_task(task_id)`` 取任务规格与四个 profile
- ``load_episode(dir)`` / ``validate_episode(rec, spec)`` 读日志与校验契约
- ``judge(rec, spec)`` 判一集（纯函数）
- ``aggregate_run(reports)`` 出榜单
"""

from __future__ import annotations

from .aggregate import RunSummary, aggregate_run, cluster_bootstrap_ci, delta_paired, wilson_ci
from .episode import EpisodeRecord, EpisodeSchemaError, load_episode, validate_episode
from .judge import JudgeError, JudgeResult, judge, judge_hash
from .leaderboard import (
    GateResult,
    Leaderboard,
    LeaderboardError,
    LeaderboardRow,
    Submission,
    build_leaderboard,
    write_leaderboard,
)
from .perturb import (
    PerturbationError,
    TactileCondition,
    TactileStream,
    apply_tactile_perturbation,
    env_seed,
    paired_instances,
    physics_condition,
    retain_impulse_waveform,
    stream_seed,
    tactile_condition,
)
from .recorder import ContactBatch, TruthRecorder
from .report import leaderboard_json, summary_markdown, write_report
from .spec import (
    ResolvedTaskSpec,
    SpecError,
    TaskSpec,
    available_tasks,
    load_resolved_task,
    load_task_spec,
    resolve_profiles,
)

__all__ = [
    "ContactBatch",
    "EpisodeRecord",
    "EpisodeSchemaError",
    "GateResult",
    "JudgeError",
    "JudgeResult",
    "Leaderboard",
    "LeaderboardError",
    "LeaderboardRow",
    "PerturbationError",
    "ResolvedTaskSpec",
    "RunSummary",
    "SpecError",
    "Submission",
    "TactileCondition",
    "TactileStream",
    "TaskSpec",
    "TruthRecorder",
    "aggregate_run",
    "apply_tactile_perturbation",
    "available_tasks",
    "build_leaderboard",
    "cluster_bootstrap_ci",
    "delta_paired",
    "env_seed",
    "judge",
    "judge_hash",
    "leaderboard_json",
    "load_episode",
    "load_resolved_task",
    "load_task_spec",
    "paired_instances",
    "physics_condition",
    "resolve_profiles",
    "retain_impulse_waveform",
    "stream_seed",
    "summary_markdown",
    "tactile_condition",
    "validate_episode",
    "wilson_ci",
    "write_leaderboard",
    "write_report",
]
