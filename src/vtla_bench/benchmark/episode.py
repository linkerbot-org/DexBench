"""Episode 记录的读取、结构校验与派生量。

判定的唯一输入。三分纪律在这里落成文件边界：``arrays.npz`` 只放真正交付给策略的
观测与它实际下发的动作，``truth.npz`` 只放裁判私有的物理真值，两个键集不允许有交集
（``validate_episode`` 会检查）。

接触是变长的，按 CSR 存：``contact_offsets[k] .. contact_offsets[k+1]`` 是第 k 个物理步
的全部接触点。**不允许 top-k 截断后再算安全峰值**——峰值恰恰藏在被截掉的那部分里，
所以 overflow 的 episode 不可正式判分。
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import spec as sp

EPISODE_SCHEMA = "evolabs.vtla_bench.episode.v0"
SCENE_MANIFEST_SCHEMA = "evolabs.vtla_bench.scene_manifest.v0"

TRUTH_FILE = "truth.npz"
ARRAYS_FILE = "arrays.npz"
META_FILE = "meta.json"
MANIFEST_FILE = "scene_manifest.json"
EVENTS_FILE = "events.jsonl"
FRAMES_FILE = "frames.jsonl"
DIGEST_FILE = "manifest.sha256"

#: episode 的合法终止状态。``aborted`` 覆盖"机器人已经动过之后的任何退出"——
#: 归位发散、残差过大、扫掠碰球、中止门，一律落盘，不允许 continue 丢弃。
STATUSES = ("completed", "aborted", "policy_fault", "platform_fault")

_TRUTH_REQUIRED = (
    "tick",
    "body_pose",
    "body_linear_velocity",
    "body_angular_velocity",
    "contact_offsets",
    "contact_actor_a",
    "contact_actor_b",
    "contact_normal_impulse_ns",
    "contact_separation_m",
    "contact_overflow",
    "physics_health",
    "max_penetration_m",
)

_OBS_REQUIRED = (
    "obs_capture_tick",
    "obs_delivered_tick",
    "obs_q_rad",
    "obs_tactile_counts",
)

_ACT_REQUIRED = (
    "act_obs_packet_id",
    "act_requested_q",
    "act_accepted_q",
    "act_applied_tick",
)

#: 这些是真值口径的名字；出现在 arrays.npz 里就是观测污染，直接判不合法。
FORBIDDEN_OBS_KEYS = (
    "normal_force_n",
    "captured_force_n",
    "contact_point_count",
    "capture_ratio",
    "centre_of_pressure_m",
    "contact_mask_taxels",
    "max_plane_offset_mm",
    "total_contact_force_n",
    "object_pose",
    "obj_poses",
    "body_pose",
    "contact_forces",
    "target_uid",
    "env_seed",
)


class EpisodeSchemaError(RuntimeError):
    """episode 目录结构或数组形状不合法。"""


@dataclass(frozen=True)
class ContactsCSR:
    """逐物理步的变长接触点。

    ``actor_a``/``actor_b`` 是 actor 表里的整型 id；同一对 actor 的双侧回调在录制端
    已经去重，这里不再去重。
    """

    offsets: np.ndarray
    actor_a: np.ndarray
    actor_b: np.ndarray
    shape_a: np.ndarray
    shape_b: np.ndarray
    point_w: np.ndarray
    normal_a_to_b: np.ndarray
    normal_impulse_ns: np.ndarray
    separation_m: np.ndarray
    overflow: np.ndarray

    @property
    def n_steps(self) -> int:
        return int(self.offsets.shape[0]) - 1

    @property
    def n_points(self) -> int:
        return int(self.actor_a.shape[0])

    def step(self, index: int) -> slice:
        return slice(int(self.offsets[index]), int(self.offsets[index + 1]))

    def step_of_point(self) -> np.ndarray:
        """每个接触点属于哪个物理步，用于向量化按步聚合。"""

        counts = np.diff(self.offsets).astype(np.int64)
        return np.repeat(np.arange(self.n_steps, dtype=np.int64), counts)

    def normal_force_n(self, dt: float) -> np.ndarray:
        """逐点法向力 = max(0, 法向冲量) / dt。

        注意 dt 必须是**物理步长**，不是控制块时长。dexgen 现状把块时长
        （DT * DECIM）传进 taxel_counts，逐点力因此低估 8 倍；那条路径同时是 truth
        来源和触觉 counts 的生成路径，两处都要改。
        """

        return np.maximum(self.normal_impulse_ns, 0.0) / float(dt)

    def force_by_step(
        self,
        dt: float,
        actors_a: Iterable[int] | None = None,
        actors_b: Iterable[int] | None = None,
    ) -> np.ndarray:
        """按步汇总满足 (a in actors_a and b in actors_b) 的接触法向力标量和。

        两个方向都算：PhysX 的 a/b 顺序不保证，所以 (a,b) 与 (b,a) 都要匹配。
        返回的是标量和，不是净合力——净合力会把互相抵消的接触抹掉，安全判定不能用。
        """

        force = self.normal_force_n(dt)
        mask = self._pair_mask(actors_a, actors_b)
        if not mask.any():
            return np.zeros(self.n_steps, dtype=np.float64)
        steps = self.step_of_point()
        return np.bincount(steps[mask], weights=force[mask], minlength=self.n_steps).astype(
            np.float64
        )

    def impulse_by_step(
        self,
        actors_a: Iterable[int] | None = None,
        actors_b: Iterable[int] | None = None,
    ) -> np.ndarray:
        mask = self._pair_mask(actors_a, actors_b)
        if not mask.any():
            return np.zeros(self.n_steps, dtype=np.float64)
        steps = self.step_of_point()
        impulse = np.maximum(self.normal_impulse_ns, 0.0)
        return np.bincount(steps[mask], weights=impulse[mask], minlength=self.n_steps).astype(
            np.float64
        )

    def min_separation_by_step(
        self,
        actors_a: Iterable[int] | None = None,
        actors_b: Iterable[int] | None = None,
        *,
        fill: float = np.inf,
    ) -> np.ndarray:
        """按步取匹配接触对的最小 separation。没有匹配接触的步填 ``fill``。

        Retreat 的"间隙 ≥ 0.02 m"只能用它近似：PhysX 只在接触偏移内报点，
        报不出来的步认为间隙足够大。这个近似写在 report 的 caveat 里。
        """

        mask = self._pair_mask(actors_a, actors_b)
        out = np.full(self.n_steps, fill, dtype=np.float64)
        if not mask.any():
            return out
        steps = self.step_of_point()[mask]
        values = self.separation_m[mask].astype(np.float64)
        np.minimum.at(out, steps, values)
        return out

    def _pair_mask(
        self,
        actors_a: Iterable[int] | None,
        actors_b: Iterable[int] | None,
    ) -> np.ndarray:
        if self.n_points == 0:
            return np.zeros(0, dtype=bool)
        set_a = (
            None
            if actors_a is None
            else np.asarray(sorted({int(x) for x in actors_a}), dtype=np.int64)
        )
        set_b = (
            None
            if actors_b is None
            else np.asarray(sorted({int(x) for x in actors_b}), dtype=np.int64)
        )
        if set_a is not None and set_a.size == 0:
            return np.zeros(self.n_points, dtype=bool)
        if set_b is not None and set_b.size == 0:
            return np.zeros(self.n_points, dtype=bool)

        def _in(values: np.ndarray, allowed: np.ndarray | None) -> np.ndarray:
            if allowed is None:
                return np.ones(values.shape[0], dtype=bool)
            return np.isin(values, allowed)

        forward = _in(self.actor_a, set_a) & _in(self.actor_b, set_b)
        backward = _in(self.actor_b, set_a) & _in(self.actor_a, set_b)
        return forward | backward


@dataclass
class EpisodeRecord:
    """一集的全部原始日志。judge 只读，不写。"""

    path: pathlib.Path
    meta: dict[str, Any]
    manifest: dict[str, Any]
    truth: dict[str, np.ndarray]
    arrays: dict[str, np.ndarray]
    events: list[dict[str, Any]] = field(default_factory=list)
    frames: list[dict[str, Any]] = field(default_factory=list)
    _contacts: ContactsCSR | None = field(default=None, repr=False)

    # ---- 基本量 -------------------------------------------------------

    @property
    def n_steps(self) -> int:
        return int(self.truth["tick"].shape[0])

    @property
    def dt(self) -> float:
        return 1.0 / float(self.meta["runtime"]["physics_hz"])

    @property
    def duration_s(self) -> float:
        return self.n_steps * self.dt

    @property
    def status(self) -> str:
        return str(self.meta.get("status", "completed"))

    @property
    def episode_uuid(self) -> str:
        return str(self.meta.get("episode_uuid", self.path.name))

    def time_s(self) -> np.ndarray:
        return self.truth["tick"].astype(np.float64) * self.dt

    @property
    def contacts(self) -> ContactsCSR:
        if self._contacts is None:
            self._contacts = ContactsCSR(
                offsets=self.truth["contact_offsets"],
                actor_a=self.truth["contact_actor_a"],
                actor_b=self.truth["contact_actor_b"],
                shape_a=self.truth.get(
                    "contact_shape_a", np.zeros_like(self.truth["contact_actor_a"])
                ),
                shape_b=self.truth.get(
                    "contact_shape_b", np.zeros_like(self.truth["contact_actor_b"])
                ),
                point_w=self.truth.get(
                    "contact_point_w",
                    np.zeros((self.truth["contact_actor_a"].shape[0], 3), dtype=np.float32),
                ),
                normal_a_to_b=self.truth.get(
                    "contact_normal_a_to_b",
                    np.zeros((self.truth["contact_actor_a"].shape[0], 3), dtype=np.float32),
                ),
                normal_impulse_ns=self.truth["contact_normal_impulse_ns"].astype(np.float64),
                separation_m=self.truth["contact_separation_m"].astype(np.float64),
                overflow=self.truth["contact_overflow"].astype(bool),
            )
        return self._contacts

    # ---- actor / body 索引 --------------------------------------------

    def actor_table(self) -> list[dict[str, Any]]:
        return list(self.meta.get("actors", []))

    def actors_where(self, **criteria: Any) -> tuple[int, ...]:
        """按 actor 表字段挑 actor id，例如 ``actors_where(role="pad", hand_uid="right")``。"""

        out: list[int] = []
        for entry in self.actor_table():
            if all(entry.get(key) == value for key, value in criteria.items()):
                out.append(int(entry["actor_id"]))
        return tuple(out)

    def actor_ids_by_pad(self) -> dict[str, int]:
        return {
            str(entry["pad_uid"]): int(entry["actor_id"])
            for entry in self.actor_table()
            if entry.get("role") == "pad"
        }

    def object_actor(self, object_uid: str) -> int:
        for entry in self.actor_table():
            if entry.get("role") == "object" and entry.get("object_uid") == object_uid:
                return int(entry["actor_id"])
        raise EpisodeSchemaError(f"benchmark_episode_unknown_object:{object_uid}")

    def body_index(self, name: str) -> int:
        for entry in self.meta.get("bodies", []):
            if entry.get("name") == name:
                return int(entry["index"])
        raise EpisodeSchemaError(f"benchmark_episode_unknown_body:{name}")

    def body_pose(self, index: int) -> np.ndarray:
        return self.truth["body_pose"][:, index, :]

    def body_position(self, index: int) -> np.ndarray:
        return self.truth["body_pose"][:, index, 0:3].astype(np.float64)

    def body_quaternion(self, index: int) -> np.ndarray:
        return self.truth["body_pose"][:, index, 3:7].astype(np.float64)

    def body_linear_speed(self, index: int) -> np.ndarray:
        return np.linalg.norm(
            self.truth["body_linear_velocity"][:, index, :].astype(np.float64), axis=1
        )

    def body_angular_speed(self, index: int) -> np.ndarray:
        return np.linalg.norm(
            self.truth["body_angular_velocity"][:, index, :].astype(np.float64), axis=1
        )

    # ---- 场景 manifest 便捷访问 ----------------------------------------

    def object_uids(self) -> tuple[str, ...]:
        return tuple(self.manifest.get("objects", {}).keys())

    def object_entry(self, object_uid: str) -> dict[str, Any]:
        entry = self.manifest.get("objects", {}).get(object_uid)
        if entry is None:
            raise EpisodeSchemaError(f"benchmark_episode_unknown_object:{object_uid}")
        return entry

    def box_entry(self, box_uid: str) -> dict[str, Any]:
        entry = self.manifest.get("boxes", {}).get(box_uid)
        if entry is None:
            raise EpisodeSchemaError(f"benchmark_episode_unknown_box:{box_uid}")
        return entry

    def robot_actors(self, hand: str | None = None) -> tuple[int, ...]:
        out: list[int] = []
        for entry in self.actor_table():
            if entry.get("role") not in ("pad", "robot_link", "palm", "hand_link"):
                continue
            if hand is not None and entry.get("hand_uid") != hand:
                continue
            out.append(int(entry["actor_id"]))
        return tuple(out)

    def support_actors(self) -> tuple[int, ...]:
        """非机器人支撑物：盒壁/盒底/台面/罩体。LiftClear 要求这些接触力接近零。"""

        return tuple(
            int(entry["actor_id"])
            for entry in self.actor_table()
            if entry.get("role") in ("box_part", "support", "overlay")
        )


def _load_npz(path: pathlib.Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise EpisodeSchemaError(f"benchmark_episode_missing_file:{path.name}")
    # allow_pickle=False 是硬要求：NPZ 禁 pickle，否则一份 episode 就是任意代码执行。
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_episode(directory: pathlib.Path | str) -> EpisodeRecord:
    """读一集。只做能读出来的最小校验，语义校验在 ``validate_episode``。"""

    directory = pathlib.Path(directory)
    if not directory.is_dir():
        raise EpisodeSchemaError(f"benchmark_episode_not_a_directory:{directory}")

    meta_path = directory / META_FILE
    if not meta_path.is_file():
        raise EpisodeSchemaError(f"benchmark_episode_missing_file:{META_FILE}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("episode_schema") != EPISODE_SCHEMA:
        raise EpisodeSchemaError(
            f"benchmark_episode_schema_mismatch:{meta.get('episode_schema')}:{EPISODE_SCHEMA}"
        )

    manifest_path = directory / MANIFEST_FILE
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )

    return EpisodeRecord(
        path=directory,
        meta=meta,
        manifest=manifest,
        truth=_load_npz(directory / TRUTH_FILE),
        arrays=_load_npz(directory / ARRAYS_FILE),
        events=_load_jsonl(directory / EVENTS_FILE),
        frames=_load_jsonl(directory / FRAMES_FILE),
    )


def is_episode_dir(directory: pathlib.Path | str) -> bool:
    """目录的 ``meta.json`` 声明了本契约的 ``episode_schema`` 才算 episode。

    同一 run 目录里还有 eval 简单判据的 ``episodes/eval_*/meta.json``，它们不是 benchmark episode。
    """

    meta_path = pathlib.Path(directory) / META_FILE
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and meta.get("episode_schema") == EPISODE_SCHEMA


def find_episode_dirs(root: pathlib.Path | str) -> list[pathlib.Path]:
    """``root`` 本身带 ``meta.json`` 就只判它；否则递归发现其下全部 episode 目录。

    合成批次是 ``<batch>/b*/benchmark/episode_*``，锁步运行是 ``<run>/result/benchmark/episode_*``，
    不按目录名猜层级，只认 ``is_episode_dir``。

    递归时跳过判分证据副本：数据集导出（LeRobot 的 ``evaluation/``）会把 meta、truth、events 和 ``reports/``
    拷一份随数据走，但不带 ``arrays.npz``。它不是录制，当成 episode 会让同一集被数两次、并在读数组时报错。
    没有数组也没有报告的目录仍然算 episode：那是坏掉的录制，要在判分时报出来，不能静默跳过。
    """

    root = pathlib.Path(root)
    if (root / META_FILE).is_file():
        return [root]
    return sorted(
        path.parent for path in root.rglob(META_FILE)
        if is_episode_dir(path.parent) and not _is_evidence_copy(path.parent)
    )


def _is_evidence_copy(directory: pathlib.Path) -> bool:
    return not (directory / ARRAYS_FILE).is_file() and (directory / "reports").is_dir()


def content_digest(directory: pathlib.Path) -> dict[str, str]:
    """对原始输入逐文件算 sha256。判定不看它，重打分与追溯看它。"""

    digests: dict[str, str] = {}
    for name in (META_FILE, MANIFEST_FILE, TRUTH_FILE, ARRAYS_FILE, EVENTS_FILE, FRAMES_FILE):
        path = directory / name
        if path.is_file():
            digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def validate_episode(record: EpisodeRecord, spec: Any | None = None) -> list[str]:
    """结构与契约校验。返回错误列表，空列表表示可以判分。

    ``spec`` 给出时额外校验 runtime 节拍是否与 profile 一致——错一步就是错的因果链，
    判出来的分没有意义。
    """

    errors: list[str] = []
    truth, arrays = record.truth, record.arrays

    for key in _TRUTH_REQUIRED:
        if key not in truth:
            errors.append(f"truth_missing_key:{key}")
    for key in _OBS_REQUIRED + _ACT_REQUIRED:
        if key not in arrays:
            errors.append(f"arrays_missing_key:{key}")
    if errors:
        return errors

    # obs/truth 键集不得有交集：一个键同时出现在两边，说明真值走了观测通道。
    overlap = sorted(set(truth) & set(arrays))
    if overlap:
        errors.append(f"obs_truth_key_overlap:{','.join(overlap)}")
    forbidden = sorted(key for key in arrays if key.removeprefix("obs_") in FORBIDDEN_OBS_KEYS)
    forbidden += sorted(key for key in arrays if key in FORBIDDEN_OBS_KEYS)
    if forbidden:
        errors.append(f"obs_contains_truth_key:{','.join(sorted(set(forbidden)))}")

    n = int(truth["tick"].shape[0])
    if n == 0:
        errors.append("truth_empty")
        return errors

    ticks = truth["tick"].astype(np.int64)
    if not np.array_equal(np.diff(ticks), np.ones(n - 1, dtype=np.int64)):
        errors.append("truth_tick_not_contiguous")

    for key, expected_rank in (
        ("body_pose", 3),
        ("body_linear_velocity", 3),
        ("body_angular_velocity", 3),
    ):
        if truth[key].ndim != expected_rank or truth[key].shape[0] != n:
            errors.append(f"truth_shape_invalid:{key}:{truth[key].shape}")
    if truth["body_pose"].ndim == 3 and truth["body_pose"].shape[2] != 7:
        errors.append("truth_pose_not_xyz_wxyz")

    offsets = truth["contact_offsets"].astype(np.int64)
    if offsets.shape[0] != n + 1:
        errors.append(f"contact_offsets_length:{offsets.shape[0]}:{n + 1}")
    elif offsets[0] != 0 or np.any(np.diff(offsets) < 0):
        errors.append("contact_offsets_not_monotonic")
    else:
        m = int(offsets[-1])
        for key in (
            "contact_actor_a",
            "contact_actor_b",
            "contact_normal_impulse_ns",
            "contact_separation_m",
        ):
            if truth[key].shape[0] != m:
                errors.append(f"contact_array_length:{key}:{truth[key].shape[0]}:{m}")

    known_actors = {int(entry["actor_id"]) for entry in record.actor_table()}
    if known_actors:
        used = set(np.unique(truth["contact_actor_a"]).tolist()) | set(
            np.unique(truth["contact_actor_b"]).tolist()
        )
        unknown = sorted(int(a) for a in used - known_actors)
        if unknown:
            errors.append(f"contact_actor_not_in_table:{unknown[:8]}")

    if truth["contact_overflow"].shape[0] != n:
        errors.append("contact_overflow_length")
    if truth["physics_health"].shape[0] != n:
        errors.append("physics_health_length")

    capture = arrays["obs_capture_tick"].astype(np.int64)
    if capture.size and np.any(np.diff(capture) <= 0):
        errors.append("obs_capture_tick_not_increasing")
    if capture.size and (capture[0] < 0 or capture[-1] > ticks[-1]):
        errors.append("obs_capture_tick_out_of_range")

    applied = arrays["act_applied_tick"].astype(np.int64)
    packet = arrays["act_obs_packet_id"].astype(np.int64)
    if packet.size != applied.size:
        errors.append("act_length_mismatch")
    elif packet.size:
        if np.any(packet < 0) or np.any(packet >= capture.size):
            errors.append("act_obs_packet_id_out_of_range")
        else:
            # 因果链固定为 obs_j -> act_j -> state_{j+1}：动作从观测所在物理步的
            # 下一步开始施加。错位一步就是把未来的状态喂给了过去的动作。
            expected = capture[packet] + 1
            if not np.array_equal(applied, expected):
                errors.append("act_applied_tick_not_after_capture")

    if arrays["obs_q_rad"].shape[0] != capture.size:
        errors.append("obs_q_rad_length")
    if arrays["obs_tactile_counts"].shape[0] != capture.size:
        errors.append("obs_tactile_counts_length")
    if arrays["obs_tactile_counts"].dtype != np.uint8:
        errors.append(f"obs_tactile_counts_dtype:{arrays['obs_tactile_counts'].dtype}")

    status = record.meta.get("status")
    if status not in STATUSES:
        errors.append(f"meta_status_invalid:{status}")

    runtime = record.meta.get("runtime", {})
    for key in ("physics_hz", "control_decimation", "obs_period_ticks", "runtime_profile_id"):
        if key not in runtime:
            errors.append(f"meta_runtime_missing:{key}")

    if spec is not None and not errors:
        errors.extend(_validate_against_spec(record, spec))

    return errors


def _validate_against_spec(record: EpisodeRecord, spec: Any) -> list[str]:
    errors: list[str] = []
    runtime = record.meta.get("runtime", {})
    if int(runtime.get("physics_hz", -1)) != spec.runtime.physics_hz:
        errors.append(
            f"runtime_physics_hz_mismatch:{runtime.get('physics_hz')}:{spec.runtime.physics_hz}"
        )
    if int(runtime.get("control_decimation", -1)) != spec.runtime.control_decimation:
        errors.append("runtime_control_decimation_mismatch")
    period = int(runtime.get("obs_period_ticks", -1))
    if period != spec.runtime.obs_period_ticks:
        errors.append("runtime_obs_period_mismatch")
    elif period > 0:
        capture = record.arrays["obs_capture_tick"].astype(np.int64)
        if capture.size and np.any(capture % period != 0):
            errors.append("obs_capture_tick_off_grid")

    applied = record.arrays["act_applied_tick"].astype(np.int64)
    if applied.size > 1:
        stride = np.unique(np.diff(applied))
        if stride.size != 1 or int(stride[0]) != spec.runtime.control_decimation:
            errors.append(f"act_stride_mismatch:{stride.tolist()}")

    meta_task_id = record.meta.get("task_id")
    if sp.canonical_bbt_task_id(meta_task_id) != sp.canonical_bbt_task_id(spec.task.task_id):
        errors.append(f"meta_task_mismatch:{meta_task_id}:{spec.task.task_id}")

    manifest_objects = record.manifest.get("objects", {})
    if len(manifest_objects) < spec.task.required_objects:
        errors.append(
            f"manifest_objects_fewer_than_required:{len(manifest_objects)}:{spec.task.required_objects}"
        )
    for box_uid in (spec.task.source_box, spec.task.target_box):
        if box_uid not in record.manifest.get("boxes", {}):
            errors.append(f"manifest_missing_box:{box_uid}")

    return errors


def has_platform_fault(record: EpisodeRecord) -> tuple[bool, str | None]:
    """平台完整性故障：接触 buffer 截断、物理健康位掉了、状态标成 platform_fault。

    这类集暂无分、冻结日志，不进分母，与"策略失败"严格分账。
    """

    if record.status == "platform_fault":
        return True, str(record.meta.get("abort_reason") or "platform_fault")
    if bool(record.truth["contact_overflow"].any()):
        return True, "contact_buffer_overflow"
    if not bool(record.truth["physics_health"].all()):
        return True, "physics_health_degraded"
    return False, None
