"""``TruthRecorder``：引擎无关的录制接口（交付计划 §7.2）。

引擎进程**只录不判**。所有判定离线做，所以这里唯一的职责是把三股流按契约落盘：

- ``truth``：逐物理步的位姿、速度、逐点接触。裁判私有。
- ``obs``：真正交付给策略的字节。白名单之外的东西一律不许进来。
- ``act``：策略实际下发的指令，不是"计划下发"的。

录制端唯一必须自己判断的是"这一集要不要落盘"，答案永远是要：**任何已经产生机器人
运动之后的退出都必须 ``end_episode(status="aborted")``**，不能 ``continue`` 丢弃，
否则难例会被系统性地从分母里去掉。
"""

from __future__ import annotations

import json
import pathlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .episode import (
    ARRAYS_FILE,
    DIGEST_FILE,
    EPISODE_SCHEMA,
    EVENTS_FILE,
    FORBIDDEN_OBS_KEYS,
    FRAMES_FILE,
    MANIFEST_FILE,
    META_FILE,
    SCENE_MANIFEST_SCHEMA,
    STATUSES,
    TRUTH_FILE,
    content_digest,
)


class RecorderError(RuntimeError):
    """录制契约被破坏。宁可当场失败，也不要落一份判不了的日志。"""


@dataclass
class ContactBatch:
    """一个物理步内的逐点接触。双侧回调必须在上游去重，这里不再去重。"""

    actor_a: np.ndarray
    actor_b: np.ndarray
    point_w: np.ndarray
    normal_a_to_b: np.ndarray
    normal_impulse_ns: np.ndarray
    separation_m: np.ndarray
    shape_a: np.ndarray | None = None
    shape_b: np.ndarray | None = None
    overflow: bool = False

    def __post_init__(self) -> None:
        n = int(np.asarray(self.actor_a).shape[0])
        for name in ("actor_b", "normal_impulse_ns", "separation_m"):
            if int(np.asarray(getattr(self, name)).shape[0]) != n:
                raise RecorderError(f"benchmark_contact_batch_length:{name}")
        for name in ("point_w", "normal_a_to_b"):
            array = np.asarray(getattr(self, name))
            if array.shape != (n, 3):
                raise RecorderError(f"benchmark_contact_batch_shape:{name}:{array.shape}")
        if self.shape_a is None:
            self.shape_a = np.zeros(n, dtype=np.int32)
        if self.shape_b is None:
            self.shape_b = np.zeros(n, dtype=np.int32)

    @property
    def size(self) -> int:
        return int(np.asarray(self.actor_a).shape[0])


@dataclass
class TruthRecorder:
    """一个 episode 一个实例。写完 ``end_episode`` 就不要再用。"""

    out_dir: pathlib.Path
    spec: Any
    runtime_meta: dict[str, Any]
    actor_table: list[dict[str, Any]]
    body_table: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.out_dir = pathlib.Path(self.out_dir)
        self._validate_actor_table()
        self._reset_buffers()
        self._episode_dir: pathlib.Path | None = None
        self._episode_uuid: str | None = None
        self._scenario: dict[str, Any] = {}
        self._policy_seed: int | None = None
        self._last_tick: int | None = None

    # ---- 生命周期 -----------------------------------------------------

    def begin_episode(
        self,
        episode_uuid: str | None = None,
        scenario: dict[str, Any] | None = None,
        policy_seed: int = 0,
    ) -> pathlib.Path:
        self._reset_buffers()
        self._episode_uuid = episode_uuid or uuid.uuid4().hex
        self._episode_dir = self.out_dir / f"episode_{self._episode_uuid}"
        self._episode_dir.mkdir(parents=True, exist_ok=True)
        self._scenario = dict(scenario or {})
        self._policy_seed = int(policy_seed)
        self._last_tick = None
        return self._episode_dir

    def record_truth_step(
        self,
        tick: int,
        pose: np.ndarray,
        linear_velocity: np.ndarray,
        angular_velocity: np.ndarray,
        contacts: ContactBatch,
        physics_health: bool = True,
        visibility: dict[str, Any] | None = None,
    ) -> None:
        """逐**物理步**调用一次，不是逐控制 tick。

        挂在控制块上会让 0.025 s 级的持续判据失去分辨率，安全峰值也会被平均掉。
        """

        self._require_open()
        if self._last_tick is not None and tick != self._last_tick + 1:
            raise RecorderError(f"benchmark_truth_tick_gap:{self._last_tick}:{tick}")
        self._last_tick = int(tick)

        pose = np.asarray(pose, dtype=np.float32)
        if pose.ndim != 2 or pose.shape[1] != 7:
            raise RecorderError(f"benchmark_truth_pose_shape:{pose.shape}")

        self._ticks.append(int(tick))
        self._pose.append(pose)
        self._linear.append(np.asarray(linear_velocity, dtype=np.float32))
        self._angular.append(np.asarray(angular_velocity, dtype=np.float32))
        self._health.append(bool(physics_health))
        self._overflow.append(bool(contacts.overflow))

        self._contact_actor_a.append(np.asarray(contacts.actor_a, dtype=np.int32))
        self._contact_actor_b.append(np.asarray(contacts.actor_b, dtype=np.int32))
        self._contact_shape_a.append(np.asarray(contacts.shape_a, dtype=np.int32))
        self._contact_shape_b.append(np.asarray(contacts.shape_b, dtype=np.int32))
        self._contact_point.append(np.asarray(contacts.point_w, dtype=np.float32))
        self._contact_normal.append(np.asarray(contacts.normal_a_to_b, dtype=np.float32))
        self._contact_impulse.append(np.asarray(contacts.normal_impulse_ns, dtype=np.float32))
        self._contact_separation.append(np.asarray(contacts.separation_m, dtype=np.float32))
        self._offsets.append(self._offsets[-1] + contacts.size)

        separation = np.asarray(contacts.separation_m, dtype=np.float64)
        depth = float(np.maximum(0.0, -separation).max()) if separation.size else 0.0
        self._penetration.append(depth)
        if visibility:
            self._visibility.append({"tick": int(tick), **visibility})

    def record_obs(
        self,
        capture_tick: int,
        delivered_tick: int,
        q_rad: np.ndarray,
        tactile_counts: np.ndarray,
        qd_rad: np.ndarray | None = None,
        transport_valid: bool = True,
        image_refs: dict[str, Any] | None = None,
        arrival_tick: int | None = None,
    ) -> int:
        """记一份**已经交付给策略**的观测包，返回 packet id。

        触觉必须是响应后的 counts（uint8）。``contract.py`` 里的 ``normal_force_n``
        是响应前的 captured force，``valid`` 依赖接触点计数，两者都不许进这里。
        """

        self._require_open()
        counts = np.asarray(tactile_counts)
        if counts.dtype != np.uint8:
            raise RecorderError(f"benchmark_obs_tactile_dtype:{counts.dtype}")
        expected = tuple(self.spec.sensor.taxel_shape)
        if tuple(counts.shape) != expected:
            raise RecorderError(f"benchmark_obs_tactile_shape:{counts.shape}:{expected}")

        packet_id = len(self._obs_capture)
        self._obs_capture.append(int(capture_tick))
        self._obs_arrival.append(int(capture_tick if arrival_tick is None else arrival_tick))
        self._obs_delivered.append(int(delivered_tick))
        self._obs_valid.append(bool(transport_valid))
        self._obs_q.append(np.asarray(q_rad, dtype=np.float32))
        self._obs_qd.append(
            np.zeros_like(np.asarray(q_rad, dtype=np.float32))
            if qd_rad is None
            else np.asarray(qd_rad, dtype=np.float32)
        )
        self._obs_tactile.append(counts)
        self._frames.append(
            {
                "packet_id": packet_id,
                "capture_tick": int(capture_tick),
                "images": dict(image_refs or {}),
            }
        )
        return packet_id

    def record_act(
        self,
        obs_packet_id: int,
        requested_q: np.ndarray,
        accepted_q: np.ndarray,
        applied_tick: int,
        mode: str = "joint_position_abs",
        clipping_flags: np.ndarray | None = None,
        request_wall_time_s: float | None = None,
        response_wall_time_s: float | None = None,
    ) -> None:
        """记一条**真实下发**的指令。计划下发但被中止门拦掉的不算。"""

        self._require_open()
        if not 0 <= obs_packet_id < len(self._obs_capture):
            raise RecorderError(f"benchmark_act_unknown_packet:{obs_packet_id}")
        if mode != self._mode and self._acts_recorded:
            raise RecorderError(f"benchmark_act_mode_changed:{self._mode}:{mode}")
        self._mode = mode
        self._acts_recorded = True

        requested = np.asarray(requested_q, dtype=np.float32)
        self._act_packet.append(int(obs_packet_id))
        self._act_requested.append(requested)
        self._act_accepted.append(np.asarray(accepted_q, dtype=np.float32))
        self._act_applied.append(int(applied_tick))
        self._act_clipping.append(
            np.zeros(requested.shape, dtype=bool)
            if clipping_flags is None
            else np.asarray(clipping_flags, dtype=bool)
        )
        self._act_request_time.append(float(request_wall_time_s or 0.0))
        self._act_response_time.append(float(response_wall_time_s or 0.0))

    def event(self, tick: int, name: str, **data: Any) -> None:
        """生命周期与故障事件。**不是评分依据**，只用于人工追溯。"""

        self._require_open()
        self._events.append({"tick": int(tick), "name": str(name), **data})

    def end_episode(self, status: str, primary_reason: str | None = None) -> pathlib.Path:
        """落盘。``status`` 必须如实：aborted 也是数据，丢掉才是错误。"""

        self._require_open()
        if status not in STATUSES:
            raise RecorderError(f"benchmark_episode_status_invalid:{status}")
        assert self._episode_dir is not None

        directory = self._episode_dir
        np.savez_compressed(directory / TRUTH_FILE, **self._truth_arrays())
        np.savez_compressed(directory / ARRAYS_FILE, **self._obs_act_arrays())

        (directory / EVENTS_FILE).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self._events),
            encoding="utf-8",
        )
        (directory / FRAMES_FILE).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self._frames),
            encoding="utf-8",
        )
        (directory / MANIFEST_FILE).write_text(
            json.dumps(self._scene_manifest(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (directory / META_FILE).write_text(
            json.dumps(
                self._meta(status, primary_reason), ensure_ascii=False, indent=2, sort_keys=True
            )
            + "\n",
            encoding="utf-8",
        )

        digests = content_digest(directory)
        (directory / DIGEST_FILE).write_text(
            "".join(f"{value}  {key}\n" for key, value in sorted(digests.items())), encoding="utf-8"
        )

        self._episode_dir = None
        return directory

    # ---- 内部 ---------------------------------------------------------

    def _require_open(self) -> None:
        if self._episode_dir is None:
            raise RecorderError("benchmark_recorder_no_open_episode")

    def _validate_actor_table(self) -> None:
        ids = [int(entry["actor_id"]) for entry in self.actor_table]
        if len(set(ids)) != len(ids):
            raise RecorderError("benchmark_actor_id_duplicate")
        for entry in self.actor_table:
            if "role" not in entry:
                raise RecorderError(f"benchmark_actor_role_missing:{entry.get('actor_id')}")

    def _reset_buffers(self) -> None:
        self._ticks: list[int] = []
        self._pose: list[np.ndarray] = []
        self._linear: list[np.ndarray] = []
        self._angular: list[np.ndarray] = []
        self._health: list[bool] = []
        self._overflow: list[bool] = []
        self._penetration: list[float] = []
        self._visibility: list[dict[str, Any]] = []

        self._offsets: list[int] = [0]
        self._contact_actor_a: list[np.ndarray] = []
        self._contact_actor_b: list[np.ndarray] = []
        self._contact_shape_a: list[np.ndarray] = []
        self._contact_shape_b: list[np.ndarray] = []
        self._contact_point: list[np.ndarray] = []
        self._contact_normal: list[np.ndarray] = []
        self._contact_impulse: list[np.ndarray] = []
        self._contact_separation: list[np.ndarray] = []

        self._obs_capture: list[int] = []
        self._obs_arrival: list[int] = []
        self._obs_delivered: list[int] = []
        self._obs_valid: list[bool] = []
        self._obs_q: list[np.ndarray] = []
        self._obs_qd: list[np.ndarray] = []
        self._obs_tactile: list[np.ndarray] = []

        self._act_packet: list[int] = []
        self._act_requested: list[np.ndarray] = []
        self._act_accepted: list[np.ndarray] = []
        self._act_applied: list[int] = []
        self._act_clipping: list[np.ndarray] = []
        self._act_request_time: list[float] = []
        self._act_response_time: list[float] = []
        self._mode = "joint_position_abs"
        self._acts_recorded = False

        self._events: list[dict[str, Any]] = []
        self._frames: list[dict[str, Any]] = []

    def _truth_arrays(self) -> dict[str, np.ndarray]:
        def _cat(chunks: list[np.ndarray], shape: tuple[int, ...], dtype: Any) -> np.ndarray:
            return np.concatenate(chunks) if chunks else np.zeros(shape, dtype=dtype)

        return {
            "tick": np.asarray(self._ticks, dtype=np.int64),
            "body_pose": np.stack(self._pose)
            if self._pose
            else np.zeros((0, 0, 7), dtype=np.float32),
            "body_linear_velocity": np.stack(self._linear)
            if self._linear
            else np.zeros((0, 0, 3), dtype=np.float32),
            "body_angular_velocity": np.stack(self._angular)
            if self._angular
            else np.zeros((0, 0, 3), dtype=np.float32),
            "contact_offsets": np.asarray(self._offsets, dtype=np.int64),
            "contact_actor_a": _cat(self._contact_actor_a, (0,), np.int32),
            "contact_actor_b": _cat(self._contact_actor_b, (0,), np.int32),
            "contact_shape_a": _cat(self._contact_shape_a, (0,), np.int32),
            "contact_shape_b": _cat(self._contact_shape_b, (0,), np.int32),
            "contact_point_w": _cat(self._contact_point, (0, 3), np.float32),
            "contact_normal_a_to_b": _cat(self._contact_normal, (0, 3), np.float32),
            "contact_normal_impulse_ns": _cat(self._contact_impulse, (0,), np.float32),
            "contact_separation_m": _cat(self._contact_separation, (0,), np.float32),
            "contact_overflow": np.asarray(self._overflow, dtype=bool),
            "physics_health": np.asarray(self._health, dtype=bool),
            "max_penetration_m": np.asarray(self._penetration, dtype=np.float32),
        }

    def _obs_act_arrays(self) -> dict[str, np.ndarray]:
        width = self._obs_q[0].shape[0] if self._obs_q else 0
        arrays = {
            "obs_capture_tick": np.asarray(self._obs_capture, dtype=np.int64),
            "obs_arrival_tick": np.asarray(self._obs_arrival, dtype=np.int64),
            "obs_delivered_tick": np.asarray(self._obs_delivered, dtype=np.int64),
            "obs_transport_valid": np.asarray(self._obs_valid, dtype=bool),
            "obs_sequence_id": np.arange(len(self._obs_capture), dtype=np.int64),
            "obs_q_rad": np.stack(self._obs_q) if self._obs_q else np.zeros((0, width), np.float32),
            "obs_qd_rad": np.stack(self._obs_qd)
            if self._obs_qd
            else np.zeros((0, width), np.float32),
            "obs_tactile_counts": np.stack(self._obs_tactile)
            if self._obs_tactile
            else np.zeros((0, *self.spec.sensor.taxel_shape), np.uint8),
            "act_obs_packet_id": np.asarray(self._act_packet, dtype=np.int64),
            "act_requested_q": np.stack(self._act_requested)
            if self._act_requested
            else np.zeros((0, width), np.float32),
            "act_accepted_q": np.stack(self._act_accepted)
            if self._act_accepted
            else np.zeros((0, width), np.float32),
            "act_applied_tick": np.asarray(self._act_applied, dtype=np.int64),
            "act_clipping_flags": np.stack(self._act_clipping)
            if self._act_clipping
            else np.zeros((0, width), bool),
            "act_request_wall_time_s": np.asarray(self._act_request_time, dtype=np.float64),
            "act_response_wall_time_s": np.asarray(self._act_response_time, dtype=np.float64),
        }
        offending = sorted(key for key in arrays if key.removeprefix("obs_") in FORBIDDEN_OBS_KEYS)
        if offending:
            raise RecorderError(f"benchmark_obs_contains_truth_key:{','.join(offending)}")
        return arrays

    def _scene_manifest(self) -> dict[str, Any]:
        manifest = {"scene_manifest_schema": SCENE_MANIFEST_SCHEMA, **self._scenario}
        for key in ("objects", "boxes"):
            if key not in manifest:
                raise RecorderError(f"benchmark_scene_manifest_missing:{key}")
        return manifest

    def _meta(self, status: str, primary_reason: str | None) -> dict[str, Any]:
        runtime = {
            "runtime_profile_id": self.spec.runtime.profile_id,
            "physics_hz": self.spec.runtime.physics_hz,
            "control_decimation": self.spec.runtime.control_decimation,
            "obs_period_ticks": self.spec.runtime.obs_period_ticks,
            "lockstep": self.spec.runtime.lockstep,
            "box_dynamic": self.spec.runtime.box_dynamic,
            "tactile_source": self.spec.sensor.tactile_source,
            "collision_coverage": dict(self.spec.runtime.collision_coverage),
            **self.runtime_meta,
        }
        return {
            "episode_schema": EPISODE_SCHEMA,
            "episode_uuid": self._episode_uuid,
            "task_id": self.spec.task.task_id,
            "task_schema": self.spec.task.data.get("task_schema"),
            "suite_version": self.spec.task.suite_version,
            "rule_version": self.spec.rules.version,
            "spec_sha256": self.spec.spec_sha256,
            "instruction": self.spec.task.instruction,
            "required_objects": self.spec.task.required_objects,
            "policy_seed": self._policy_seed,
            "status": status,
            "abort_reason": primary_reason,
            "runtime": runtime,
            "actors": list(self.actor_table),
            "bodies": list(self.body_table),
            "action": {
                "mode": self._mode,
                "hand_joint_indices": self.runtime_meta.get("hand_joint_indices", {}),
            },
            "policy_inputs": self.runtime_meta.get("policy_inputs", []),
        }


def build_actor_table(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """给录制端的小工具：补齐 actor_id 并校验角色词表。"""

    allowed = {
        "object",
        "pad",
        "palm",
        "hand_link",
        "robot_link",
        "box_part",
        "support",
        "overlay",
        "unknown",
    }
    table: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        role = str(entry.get("role", "unknown"))
        if role not in allowed:
            raise RecorderError(f"benchmark_actor_role_unknown:{role}")
        table.append({"actor_id": int(entry.get("actor_id", index)), **entry, "role": role})
    return table
