"""``judge(raw_episode, resolved_task_spec)`` —— 纯函数。

三条不可动摇的性质：

1. **只读原始日志**。不依赖录制端在线写入的 success 事件，也不依赖 events.jsonl 里的
   相位标记。录制端说自己成功了不算数。
2. **确定性**。同一份日志 + 同一份规则包 = 逐位相同的 report。规则改版可以对历史
   episode 重打分，边界见 ``not_rescorable``。
3. **可解释**。每条判据都回带 ``evidence_indices``，人工抽检时能直接跳到那一帧。
"""

from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass, field
from typing import Any

from . import checkers as ck
from . import diagnostics as dx
from . import episode as ep
from . import metrics as mx
from . import scoring as sc

#: judge 实现版本。改判定逻辑（不只是阈值）必须 bump 它，否则历史 report 会被误认为同口径。
JUDGE_VERSION = "0.1.9"

#: BBT 判定的本地源码闭包；哈希直接读文件字节，不能只靠人工记得 bump 版本号。
JUDGE_SOURCE_FILES = (
    "judge.py",
    "checkers.py",
    "diagnostics.py",
    "episode.py",
    "metrics.py",
    "scoring.py",
    "geometry.py",
    "spec.py",
    "submission.py",
)


def _judge_source_sha256() -> str:
    root = pathlib.Path(__file__).parent
    return hashlib.sha256(
        b"".join((root / name).read_bytes() for name in JUDGE_SOURCE_FILES)
    ).hexdigest()


class JudgeError(RuntimeError):
    """日志不满足判分前提。"""


@dataclass
class JudgeResult:
    episode_uuid: str
    task_id: str
    success: bool
    progress: float
    progress_peak: float
    quality: float | None
    grade: str
    score: float | None
    primary_failure: str | None
    all_failures: list[dict[str, Any]]
    checker_results: list[dict[str, Any]]
    per_object: dict[str, Any]
    metrics: dict[str, Any]
    safety_coverage: dict[str, Any]
    violations: list[dict[str, Any]]
    judge_hash: str
    judge_version: str
    rule_version: str
    spec_sha256: str
    leaderboard_eligible: bool
    n_policy_faults: int
    n_platform_faults: int
    outcome: str | None = None
    protocol_fault: dict[str, Any] | None = None
    attempt_index: int = 0
    retry_count: int = 0
    request_sha256: str | None = None
    platform_fault_attempts: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)
    scorecard: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        outcome = self.outcome or (
            "platform_fault" if self.n_platform_faults else "success" if self.success else "failure"
        )
        undetermined = outcome in ("platform_fault", "insufficient_evidence", "stopped")
        return {
            "episode_uuid": self.episode_uuid,
            "task_id": self.task_id,
            "S": 1 if self.success else 0,
            "P": self.progress,
            "P_peak": self.progress_peak,
            "Q": self.quality,
            "G": self.grade,
            "score": self.score,
            "outcome": outcome,
            "primary_failure": self.primary_failure,
            # 与五场景报告同形的统一结论，由 S / primary_failure 派生，不是新判据。
            "verdict": {
                "passed": None if undetermined else bool(self.success),
                "status": "passed" if outcome == "success" else "failed" if outcome == "failure" else outcome,
                "reason": None if self.success and not undetermined else self.primary_failure,
            },
            "all_failures": self.all_failures,
            "checker_evidence": self.checker_results,
            "per_object_attempts": self.per_object,
            "metrics": self.metrics,
            "safety_coverage": self.safety_coverage,
            "violations": self.violations,
            "judge_hash": self.judge_hash,
            "judge_version": self.judge_version,
            "rule_version": self.rule_version,
            "spec_sha256": self.spec_sha256,
            "leaderboard_eligible": self.leaderboard_eligible,
            "n_policy_faults": self.n_policy_faults,
            "n_platform_faults": self.n_platform_faults,
            "protocol_fault": self.protocol_fault,
            "attempt_index": self.attempt_index,
            "retry_count": self.retry_count,
            "request_sha256": self.request_sha256,
            "platform_fault_attempts": self.platform_fault_attempts,
            "diagnostics": self.diagnostics,
            "scorecard": self.scorecard,
            "notes": self.notes,
        }


def judge_hash(spec: Any) -> str:
    """报告文件名。判定源码、完整规格或规则版本任一变化都会换名字。"""

    payload = (
        f"{JUDGE_VERSION}|{_judge_source_sha256()}|{spec.spec_sha256}|{spec.rules.version}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


#: 一个持续阈值至少要跨这么多个物理步，判据才算被真正分辨出来。
MIN_INTERVALS_FOR_RESOLUTION = 3

#: 需要检查时间分辨率的硬门槛阈值。
_RESOLUTION_CRITICAL = (
    "hard_violations.penetration.hold_s",
    "hard_violations.self_penetration.hold_s",
    "hard_violations.object_force.hold_s",
    "hard_violations.forbidden_collision.hold_s",
    "contact.activate_hold_s",
)


def timing_resolution_notes(spec: Any) -> list[str]:
    """物理步长不够细时，短持续阈值会被系统性地漏判。

    ``penetration.hold_s = 0.025`` 在 240 Hz 下是 6 个区间，在 60 Hz 下只有 2 个：
    一次 0.03 s 的穿透在前者判违规、在后者判通过。这不是判据不确定，是采样分辨率
    不够。与其静默漏掉，不如在 report 里写清楚哪些阈值在这条 profile 上不可分辨。
    """

    notes: list[str] = []
    for dotted in _RESOLUTION_CRITICAL:
        tau = spec.rules.number(dotted)
        if tau <= 0.0:
            continue
        if spec.runtime.steps(tau) < MIN_INTERVALS_FOR_RESOLUTION:
            notes.append(f"timing_resolution_coarse:{dotted}:{tau}s@{spec.runtime.physics_hz}Hz")
    return notes


def _policy_fault_result(record, spec, attempt):
    """协议已判定模型失败时，不再让缺失的物理证据把这次失败改写成证据不足。"""
    fault = next(
        (event.get("fault") for event in reversed(record.events)
         if event.get("name") == "policy_fault" and isinstance(event.get("fault"), dict)),
        None,
    )
    reason = (fault or {}).get("reason") or "policy_fault"
    eligible = (spec.task.release_ready and spec.runtime.lockstep
                and spec.scene.hidden_source_verified)
    return JudgeResult(
        episode_uuid=record.episode_uuid, task_id=spec.task.task_id,
        success=False, progress=0.0, progress_peak=0.0, quality=None,
        grade=sc.G_UNVERIFIED, score=0.0, primary_failure=reason,
        all_failures=[{"kind": "policy_fault", "reason": reason}],
        checker_results=[], per_object={}, metrics={},
        safety_coverage={"verified": False, "notes": ["policy_fault_before_safety_assessment"]},
        violations=[], judge_hash=judge_hash(spec), judge_version=JUDGE_VERSION,
        rule_version=spec.rules.version, spec_sha256=spec.spec_sha256,
        leaderboard_eligible=eligible, n_policy_faults=1, n_platform_faults=0,
        outcome="policy_fault", protocol_fault=fault,
        attempt_index=attempt.get("attempt_index", 0), retry_count=attempt.get("retry_count", 0),
        request_sha256=attempt.get("request_sha256"),
        platform_fault_attempts=attempt.get("platform_fault_attempts", 0),
        scorecard={"value": 0.0, "status": "policy_fault"},
        notes=["policy_fault_scored_without_physical_evidence"]
        + (["hidden_source_unverified:pipeline-smoke"] if not spec.scene.hidden_source_verified else []),
    )


def judge(record: ep.EpisodeRecord, spec: Any, *, strict: bool = True,
          attempt: dict[str, Any] | None = None) -> JudgeResult:
    """判一集。``strict`` 时 schema 错误直接抛，非 strict 只记 note（给诊断用）。"""

    from .scenes.catalog import SceneTask

    attempt = attempt or {}
    if isinstance(spec, SceneTask):
        from .scenes.judge import judge_scene

        return judge_scene(record, spec, attempt=attempt)
    if record.status == "policy_fault":
        return _policy_fault_result(record, spec, attempt)

    errors = ep.validate_episode(record, spec)
    notes: list[str] = []
    if errors:
        if strict:
            raise JudgeError("benchmark_episode_invalid:" + ";".join(errors))
        notes.extend(f"schema:{item}" for item in errors)

    context = ck.build_context(record, spec)
    machine = ck.AttemptMachine(context)
    outcome = machine.run()
    outcome.checker_results.extend(ck.run_task_checkers(context, outcome))

    success_result = next(
        (r for r in outcome.checker_results if r.name == spec.task.success_checker), None
    )
    success = bool(success_result.passed) if success_result is not None else False

    violations = sc.hard_violations(context, outcome)
    coverage = sc.safety_coverage(context)
    grade = sc.resolve_grade(violations, coverage)
    if grade == sc.G_VIOLATED:
        success = False

    progress = sc.retained_progress(context, outcome)
    quality = sc.quality(context, outcome, success=success)
    penalties = sc.operation_penalties(violations, spec)
    score = sc.episode_score(
        success, progress.progress, quality.quality, grade, spec,
        safety_deduction=penalties["deduction"],
    )

    platform_fault, platform_reason = ep.has_platform_fault(record)
    failure, all_failures = sc.primary_failure(
        context,
        outcome,
        violations,
        success=success,
        platform_fault=platform_reason if platform_fault else None,
    )

    metrics = mx.compute_metrics(context, outcome, progress, success=success)

    notes.extend(timing_resolution_notes(spec))
    if not spec.scene.hidden_source_verified:
        # 遮挡还没审核过：这一集只能作链路 smoke / 诊断，不能支撑任何触觉结论。
        notes.append("hidden_source_unverified:pipeline-smoke")
    if spec.sensor.tactile_source == "proxy":
        notes.append("tactile_source_proxy:not_eligible_for_certification")
    if not spec.runtime.lockstep:
        notes.append("runtime_not_lockstep:diagnostic_board_only")
    if record.meta.get("runtime", {}).get("tactile_masked"):
        # 交付给策略的触觉读数被清零：这一集是触觉对照，不代表模型的正常成绩。
        notes.append("tactile_masked:ablation_only")
    condition = record.meta.get("runtime", {}).get("tactile_condition")
    if condition not in (None, "intact", "masked"):
        # 交付给策略的触觉读数被扰动（噪声 / 延迟 / 丢帧等）：触觉鲁棒对照，同样不代表正常成绩。
        notes.append(f"tactile_condition:{condition}:robustness_only")
    distribution = record.meta.get("runtime", {}).get("distribution")
    if distribution not in (None, "id"):
        # 场景按分布外因素采样：泛化对照，与分布内成绩分开统计。
        notes.append(f"distribution:{distribution}:generalization_only")
    if not spec.task.release_ready:
        notes.append("task_not_release_ready")

    eligible = (
        grade in (sc.G_VERIFIED, sc.G_VIOLATED)
        and not platform_fault
        and spec.task.release_ready
        and spec.runtime.lockstep
        and spec.scene.hidden_source_verified
        and not errors
    )

    return JudgeResult(
        episode_uuid=record.episode_uuid,
        task_id=spec.task.task_id,
        success=success,
        progress=progress.progress,
        progress_peak=progress.progress_peak,
        quality=quality.quality,
        grade=grade,
        score=score,
        primary_failure=failure,
        all_failures=all_failures,
        checker_results=[r.as_dict() for r in outcome.checker_results],
        per_object={
            uid: {
                **entry,
                "quality": quality.per_object.get(uid),
            }
            for uid, entry in progress.per_object.items()
        },
        metrics=metrics,
        safety_coverage=coverage,
        violations=[v.as_dict(context.dt) for v in violations],
        judge_hash=judge_hash(spec),
        judge_version=JUDGE_VERSION,
        rule_version=spec.rules.version,
        spec_sha256=spec.spec_sha256,
        leaderboard_eligible=eligible,
        n_policy_faults=1 if record.status == "aborted" else 0,
        n_platform_faults=1 if platform_fault else 0,
        protocol_fault=None,
        attempt_index=attempt.get("attempt_index", 0), retry_count=attempt.get("retry_count", 0),
        request_sha256=attempt.get("request_sha256"),
        platform_fault_attempts=attempt.get("platform_fault_attempts", 0),
        diagnostics=dx.build_diagnostics(context, outcome, metrics),
        scorecard=sc.scorecard(
            context, outcome, progress, quality, success=success, grade=grade, eligible=eligible,
            violations=violations,
        ),
        notes=notes,
    )
