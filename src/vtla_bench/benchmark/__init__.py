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
from .generalization import (
    DEFAULT_MIN_ID_EPISODES,
    DEFAULT_MIN_ID_SUCCESS_RATE,
    GeneralizationError,
    aggregate_subtask_funnel,
    build_generalization_catalog,
    generalization_markdown,
    load_condition_reports,
    load_generalization_profile,
    retention_ratio,
    subtask_funnel_from_report,
    summarize_gate_report,
    summarize_generalization_runs,
)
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
from .submission import (
    SUBMISSION_FIELDS,
    SUBMISSION_SCHEMA,
    SubmissionError,
    find_submission_manifest,
    load_submission_manifest,
    require_suite_version,
)

__all__ = [
    "ContactBatch",
    "DEFAULT_MIN_ID_EPISODES",
    "DEFAULT_MIN_ID_SUCCESS_RATE",
    "EpisodeRecord",
    "EpisodeSchemaError",
    "GateResult",
    "GeneralizationError",
    "JudgeError",
    "JudgeResult",
    "Leaderboard",
    "LeaderboardError",
    "LeaderboardRow",
    "PerturbationError",
    "ResolvedTaskSpec",
    "RunSummary",
    "SUBMISSION_FIELDS",
    "SUBMISSION_SCHEMA",
    "SpecError",
    "Submission",
    "SubmissionError",
    "TactileCondition",
    "TactileStream",
    "TaskSpec",
    "TruthRecorder",
    "aggregate_run",
    "aggregate_subtask_funnel",
    "apply_tactile_perturbation",
    "available_tasks",
    "build_generalization_catalog",
    "build_leaderboard",
    "cluster_bootstrap_ci",
    "delta_paired",
    "env_seed",
    "find_submission_manifest",
    "generalization_markdown",
    "judge",
    "judge_hash",
    "leaderboard_json",
    "load_condition_reports",
    "load_episode",
    "load_generalization_profile",
    "load_resolved_task",
    "load_submission_manifest",
    "load_task_spec",
    "paired_instances",
    "physics_condition",
    "require_suite_version",
    "resolve_profiles",
    "retain_impulse_waveform",
    "retention_ratio",
    "stream_seed",
    "subtask_funnel_from_report",
    "summarize_gate_report",
    "summarize_generalization_runs",
    "summary_markdown",
    "tactile_condition",
    "validate_episode",
    "wilson_ci",
    "write_leaderboard",
    "write_report",
]
