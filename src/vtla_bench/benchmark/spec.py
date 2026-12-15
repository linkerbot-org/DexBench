"""任务规格与 profile 解析。

一个 ``ResolvedTaskSpec`` = 任务 YAML + 四个 profile（rules / runtime / sensor / scene）。
judge 的每一个阈值都从这里取，代码里不写死数字：改规则只改 YAML 并换 ``rule_version``，
历史 report 因此始终能说清自己是按哪一版判的。

``release_ready: false`` 的任务可以judge、可以出诊断报告，但 ``require_release_ready``
会拒绝它进正式榜——第二阶段的四个任务阈值都还没过自验证。
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any

import yaml

TASK_SCHEMA = "evolabs.vtla_bench.task.v0"
RULE_SCHEMA = "evolabs.vtla_bench.rules.v0"
RUNTIME_SCHEMA = "evolabs.vtla_bench.runtime.v0"
SENSOR_SCHEMA = "evolabs.vtla_bench.sensor.v0"
SCENE_SCHEMA = "evolabs.vtla_bench.scene.v0"

CONFIG_DIR = pathlib.Path(__file__).parent / "config"
TASK_DIR = CONFIG_DIR / "tasks"
PROFILE_DIR = CONFIG_DIR / "profiles"

#: judge 认识的 checker 名字。任务 YAML 里出现别的名字直接拒绝，避免"写了但没人跑"。
KNOWN_CHECKERS = (
    "reach_inside",
    "touch",
    "caged",
    "held",
    "lift_clear",
    "above_target",
    "deposited",
    "release_in",
    "settled_in",
    "retreat",
    "commit",
    "exact_count",
    "hand_sequence",
    "force_budget",
    "gentle_release",
    "retain_challenge",
    "all_done",
)

#: 计入保留进度的里程碑及其顺序（权重在 rules 里）。
MILESTONES = ("touch", "lift_clear", "above_target", "release_in", "settled_in", "commit")

#: W4 黄球随机布局任务的同源评测别名映射（供严格契约校验、CLI 与目录单源共享）。
W4_CANONICAL_TASK_ID = "yellow_ball_asset_random_v2"
W4_TASK_ALIASES = (
    "yellow_ball_asset_random_v2_rc1",
    "yellow_ball_ballrand_y_v1_visible_gen",
)
TASK_ALIASES: dict[str, str] = {alias_id: W4_CANONICAL_TASK_ID for alias_id in W4_TASK_ALIASES}


def canonical_bbt_task_id(task_id: Any) -> Any:
    if not isinstance(task_id, str):
        return task_id
    return TASK_ALIASES.get(task_id, task_id)


class SpecError(RuntimeError):
    """任务规格或 profile 不合法。"""


def _load_yaml(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise SpecError(f"benchmark_spec_missing:{path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SpecError(f"benchmark_spec_not_mapping:{path}")
    return data


def _require_schema(data: dict[str, Any], key: str, expected: str, path: pathlib.Path) -> None:
    actual = data.get(key)
    if actual != expected:
        raise SpecError(f"benchmark_spec_schema_mismatch:{path.name}:{actual}:{expected}")


def _require(data: dict[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise SpecError(f"benchmark_spec_missing_key:{where}:{key}")
    return data[key]


@dataclass(frozen=True)
class RuleBundle:
    """判定规则包。阈值一律按点路径取，取不到就报错，不做静默默认值。"""

    version: str
    data: dict[str, Any]
    source: str = ""

    def value(self, dotted: str) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                raise SpecError(f"benchmark_rule_missing:{self.version}:{dotted}")
            node = node[part]
        return node

    def number(self, dotted: str) -> float:
        raw = self.value(dotted)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise SpecError(f"benchmark_rule_not_number:{self.version}:{dotted}")
        return float(raw)

    def integer(self, dotted: str) -> int:
        raw = self.value(dotted)
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise SpecError(f"benchmark_rule_not_integer:{self.version}:{dotted}")
        return int(raw)


@dataclass(frozen=True)
class RuntimeProfile:
    """物理/控制节拍。时长阈值靠它换算成物理步数。"""

    profile_id: str
    engine: str
    physics_hz: int
    control_decimation: int
    obs_period_ticks: int
    lockstep: bool
    box_dynamic: bool
    collision_coverage: dict[str, str] = field(default_factory=dict)

    @property
    def physics_dt(self) -> float:
        return 1.0 / float(self.physics_hz)

    @property
    def control_hz(self) -> float:
        return float(self.physics_hz) / float(self.control_decimation)

    def steps(self, seconds: float) -> int:
        """把秒换算成"持续谓词需要成立的完整物理步数"，向上取整。

        ``D_tau[p](k)`` 要求最近 ``ceil(tau/dt)`` 个完整区间都成立；tau=0 表示只看当步。
        """

        if seconds < 0.0:
            raise SpecError(f"benchmark_runtime_negative_duration:{seconds}")
        return math.ceil(seconds * float(self.physics_hz) - 1e-9)


@dataclass(frozen=True)
class SensorProfile:
    profile_id: str
    tactile_source: str
    tactile_self_contact: str
    taxel_shape: tuple[int, ...]
    counts_per_newton: float
    trigger_deadband_n: float
    saturation_counts: int
    observation_forbidden: tuple[str, ...]
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneProfile:
    profile_id: str
    gravity_mps2: float
    object_radius_m: float
    object_mass_kg: float
    hands: dict[str, dict[str, Any]]
    boxes: dict[str, dict[str, Any]]
    table_z_top_m: float
    allowed_self_contact_pairs: tuple[tuple[str, str], ...]
    hidden_source_verified: bool
    data: dict[str, Any] = field(default_factory=dict)

    def pads(self, hand: str) -> tuple[str, ...]:
        entry = self.hands.get(hand)
        if entry is None:
            raise SpecError(f"benchmark_scene_unknown_hand:{hand}")
        return tuple(entry["pads"])

    def palm(self, hand: str) -> str:
        entry = self.hands.get(hand)
        if entry is None:
            raise SpecError(f"benchmark_scene_unknown_hand:{hand}")
        return str(entry["palm"])


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    suite: str
    suite_version: str
    board: str
    release_ready: bool
    instruction: str
    required_objects: int
    allowed_hands: tuple[str, ...]
    source_box: str
    target_box: str
    timeout_s: float
    checkers: tuple[str, ...]
    success_checker: str
    profile_ids: dict[str, str]
    variants: tuple[dict[str, Any], ...]
    force_budget_n: float | None
    hand_sequence: tuple[str, ...]
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedTaskSpec:
    """judge 的唯一输入规格。``spec_sha256`` 覆盖任务与四个 profile 的全部内容。"""

    task: TaskSpec
    rules: RuleBundle
    runtime: RuntimeProfile
    sensor: SensorProfile
    scene: SceneProfile
    spec_sha256: str

    @property
    def task_id(self) -> str:
        return self.task.task_id

    @property
    def dt(self) -> float:
        return self.runtime.physics_dt

    def steps(self, seconds: float) -> int:
        return self.runtime.steps(seconds)

    def require_release_ready(self) -> None:
        if not self.task.release_ready:
            raise SpecError(f"benchmark_task_not_release_ready:{self.task.task_id}")


def load_rule_bundle(version: str, profiles_dir: pathlib.Path | None = None) -> RuleBundle:
    directory = profiles_dir or PROFILE_DIR
    path = directory / f"rules_{version}.yaml"
    data = _load_yaml(path)
    _require_schema(data, "rule_schema", RULE_SCHEMA, path)
    declared = str(_require(data, "rule_version", path.name))
    if declared != version:
        raise SpecError(f"benchmark_rule_version_mismatch:{declared}:{version}")
    return RuleBundle(version=declared, data=data, source=path.name)


def load_rule_bundle_file(path: pathlib.Path | str) -> RuleBundle:
    """按文件路径载入规则包（编排方传路径而不是 id）。版本以文件内 ``rule_version`` 为准。"""

    path = pathlib.Path(path)
    data = _load_yaml(path)
    _require_schema(data, "rule_schema", RULE_SCHEMA, path)
    declared = str(_require(data, "rule_version", path.name))
    return RuleBundle(version=declared, data=data, source=path.name)


def rule_bundle_catalog(profiles_dir: pathlib.Path | None = None) -> list[dict[str, Any]]:
    """可选规则包清单：id 就是 ``--rules`` / ``--rules-bundle`` 能接受的版本号。

    五场景任务的规则由 scene suite 目录定版，不能在判分时替换，所以不在这里列出。
    """

    directory = profiles_dir or PROFILE_DIR
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("rules_*.yaml")):
        bundle = load_rule_bundle(path.stem.removeprefix("rules_"), directory)
        rows.append(
            {
                "id": bundle.version,
                "version": bundle.version,
                "path": str(path.resolve()),
                "draft": bundle.version.endswith("-draft"),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return rows


def load_runtime_profile(
    profile_id: str, profiles_dir: pathlib.Path | None = None
) -> RuntimeProfile:
    directory = profiles_dir or PROFILE_DIR
    path = directory / f"runtime_{profile_id}.yaml"
    data = _load_yaml(path)
    _require_schema(data, "runtime_schema", RUNTIME_SCHEMA, path)
    physics_hz = int(_require(data, "physics_hz", path.name))
    decimation = int(_require(data, "control_decimation", path.name))
    obs_period = int(data.get("obs_period_ticks", decimation))
    if physics_hz <= 0 or decimation <= 0 or obs_period <= 0:
        raise SpecError(f"benchmark_runtime_nonpositive_rate:{profile_id}")
    if decimation % obs_period != 0:
        # 控制节拍必须是观测节拍的整数倍，否则 act 找不到对齐的 obs 包。
        raise SpecError(f"benchmark_runtime_decimation_not_multiple:{profile_id}")
    return RuntimeProfile(
        profile_id=str(_require(data, "runtime_profile_id", path.name)),
        engine=str(data.get("engine", "unknown")),
        physics_hz=physics_hz,
        control_decimation=decimation,
        obs_period_ticks=obs_period,
        lockstep=bool(data.get("lockstep", True)),
        box_dynamic=bool(data.get("box_dynamic", False)),
        collision_coverage=dict(data.get("collision_coverage", {})),
    )


def load_sensor_profile(profile_id: str, profiles_dir: pathlib.Path | None = None) -> SensorProfile:
    directory = profiles_dir or PROFILE_DIR
    path = directory / f"sensor_{profile_id}.yaml"
    data = _load_yaml(path)
    _require_schema(data, "sensor_schema", SENSOR_SCHEMA, path)
    source = str(_require(data, "tactile_source", path.name))
    if source not in ("pipeline", "proxy"):
        raise SpecError(f"benchmark_sensor_unknown_source:{source}")
    return SensorProfile(
        profile_id=str(_require(data, "sensor_profile_id", path.name)),
        tactile_source=source,
        tactile_self_contact=str(data.get("tactile_self_contact", "excluded")),
        taxel_shape=tuple(int(x) for x in _require(data, "taxel_shape", path.name)),
        counts_per_newton=float(data.get("counts_per_newton", 0.0)),
        trigger_deadband_n=float(data.get("trigger_deadband_n", 0.0)),
        saturation_counts=int(data.get("saturation_counts", 255)),
        observation_forbidden=tuple(str(x) for x in data.get("observation_forbidden", ())),
        data=data,
    )


def load_scene_profile(profile_id: str, profiles_dir: pathlib.Path | None = None) -> SceneProfile:
    directory = profiles_dir or PROFILE_DIR
    path = directory / f"scene_{profile_id}.yaml"
    data = _load_yaml(path)
    _require_schema(data, "scene_schema", SCENE_SCHEMA, path)
    obj = _require(data, "object", path.name)
    hands = dict(_require(data, "hands", path.name))
    for hand, entry in hands.items():
        if "pads" not in entry or "palm" not in entry:
            raise SpecError(f"benchmark_scene_hand_incomplete:{hand}")
        if len(set(entry["pads"])) != len(entry["pads"]):
            raise SpecError(f"benchmark_scene_duplicate_pad:{hand}")
    occlusion = dict(data.get("occlusion", {}))
    return SceneProfile(
        profile_id=str(_require(data, "scene_profile_id", path.name)),
        gravity_mps2=float(data.get("gravity_mps2", 9.81)),
        object_radius_m=float(_require(obj, "radius_m", "object")),
        object_mass_kg=float(_require(obj, "mass_kg", "object")),
        hands=hands,
        boxes=dict(_require(data, "boxes", path.name)),
        table_z_top_m=float(data.get("table", {}).get("z_top_m", 0.0)),
        allowed_self_contact_pairs=tuple(
            (str(a), str(b)) for a, b in data.get("allowed_self_contact_pairs", ())
        ),
        hidden_source_verified=bool(occlusion.get("hidden_source_verified", False)),
        data=data,
    )


def load_task_spec(path: pathlib.Path | str) -> TaskSpec:
    """读一份任务 YAML。只做结构与词表校验，不解析 profile。"""

    raw = str(path)
    candidate = pathlib.Path(path)
    if not candidate.is_file():
        if not candidate.suffix and "/" not in raw and "\\" not in raw:
            canonical_id = str(canonical_bbt_task_id(raw))
            alt = TASK_DIR / f"{canonical_id}.yaml"
            if alt.is_file():
                candidate = alt
        elif candidate.suffix in (".yaml", ".yml"):
            canonical_stem = str(canonical_bbt_task_id(candidate.stem))
            if canonical_stem != candidate.stem:
                alt = candidate.with_name(f"{canonical_stem}{candidate.suffix}")
                if alt.is_file():
                    candidate = alt
    path = candidate
    data = _load_yaml(path)
    _require_schema(data, "task_schema", TASK_SCHEMA, path)

    checkers = tuple(str(name) for name in _require(data, "checkers", path.name))
    unknown = [name for name in checkers if name not in KNOWN_CHECKERS]
    if unknown:
        raise SpecError(f"benchmark_task_unknown_checker:{path.stem}:{','.join(unknown)}")
    if len(set(checkers)) != len(checkers):
        raise SpecError(f"benchmark_task_duplicate_checker:{path.stem}")

    success = str(_require(data, "success_checker", path.name))
    if success not in checkers:
        raise SpecError(f"benchmark_task_success_checker_not_listed:{path.stem}:{success}")

    required = int(_require(data, "required_objects", path.name))
    if required < 1:
        raise SpecError(f"benchmark_task_required_objects_invalid:{path.stem}:{required}")

    hands = tuple(str(h) for h in _require(data, "allowed_hands", path.name))
    if not hands or len(set(hands)) != len(hands):
        raise SpecError(f"benchmark_task_allowed_hands_invalid:{path.stem}")

    sequence = tuple(str(h) for h in data.get("hand_sequence", ()))
    if "hand_sequence" in checkers and not sequence:
        raise SpecError(f"benchmark_task_hand_sequence_missing:{path.stem}")
    for hand in sequence:
        if hand not in hands:
            raise SpecError(f"benchmark_task_hand_sequence_not_allowed:{path.stem}:{hand}")

    budget = data.get("force_budget_n")
    if "force_budget" in checkers and budget is None:
        raise SpecError(f"benchmark_task_force_budget_missing:{path.stem}")

    containment = data.get("target_containment", "full_volume")
    if containment not in ("full_volume", "footprint_on_floor"):
        raise SpecError(f"benchmark_task_target_containment_invalid:{path.stem}:{containment}")

    profiles = dict(_require(data, "profiles", path.name))
    for key in ("rules", "runtime", "sensor", "scene"):
        if key not in profiles:
            raise SpecError(f"benchmark_task_profile_missing:{path.stem}:{key}")

    return TaskSpec(
        task_id=str(_require(data, "task_id", path.name)),
        suite=str(data.get("suite", "O6-BBT")),
        suite_version=str(_require(data, "suite_version", path.name)),
        board=str(_require(data, "board", path.name)),
        release_ready=bool(_require(data, "release_ready", path.name)),
        instruction=str(_require(data, "instruction", path.name)),
        required_objects=required,
        allowed_hands=hands,
        source_box=str(_require(data, "source_box", path.name)),
        target_box=str(_require(data, "target_box", path.name)),
        timeout_s=float(_require(data, "timeout_s", path.name)),
        checkers=checkers,
        success_checker=success,
        profile_ids={key: str(value) for key, value in profiles.items()},
        variants=tuple(dict(v) for v in data.get("variants", ())),
        force_budget_n=None if budget is None else float(budget),
        hand_sequence=sequence,
        data=data,
    )


def spec_sha256(
    task: TaskSpec,
    rules: RuleBundle,
    runtime: RuntimeProfile,
    sensor: SensorProfile,
    scene: SceneProfile,
) -> str:
    """规格内容哈希。任何一处阈值变化都会改这个值，report 因此可以自证口径。"""

    payload = {
        "task": task.data,
        "rules": rules.data,
        "runtime": {
            "runtime_profile_id": runtime.profile_id,
            "engine": runtime.engine,
            "physics_hz": runtime.physics_hz,
            "control_decimation": runtime.control_decimation,
            "obs_period_ticks": runtime.obs_period_ticks,
            "lockstep": runtime.lockstep,
            "box_dynamic": runtime.box_dynamic,
        },
        "sensor": sensor.data,
        "scene": scene.data,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_profiles(
    task: TaskSpec,
    profiles_dir: pathlib.Path | None = None,
    *,
    runtime_override: str | None = None,
    rules_override: RuleBundle | None = None,
) -> ResolvedTaskSpec:
    """把任务引用的四个 profile 载入并算出规格哈希。

    ``runtime_override`` 用于同一任务在不同 runtime profile 下重放（合成矩阵的
    tick_semantics case 就靠它在三个 profile 上跑同一份任务）。``rules_override`` 是已按
    路径载入的规则包；规格哈希只看内容，按路径和按 id 载入同一份规则得到同一个 judge_hash。
    """

    rules = rules_override or load_rule_bundle(task.profile_ids["rules"], profiles_dir)
    runtime = load_runtime_profile(runtime_override or task.profile_ids["runtime"], profiles_dir)
    sensor = load_sensor_profile(task.profile_ids["sensor"], profiles_dir)
    scene = load_scene_profile(task.profile_ids["scene"], profiles_dir)

    for hand in task.allowed_hands:
        if hand not in scene.hands:
            raise SpecError(f"benchmark_task_hand_not_in_scene:{task.task_id}:{hand}")
    for box in (task.source_box, task.target_box):
        if box not in scene.boxes:
            raise SpecError(f"benchmark_task_box_not_in_scene:{task.task_id}:{box}")

    return ResolvedTaskSpec(
        task=task,
        rules=rules,
        runtime=runtime,
        sensor=sensor,
        scene=scene,
        spec_sha256=spec_sha256(task, rules, runtime, sensor, scene),
    )


def load_resolved_task(
    task_id: str,
    *,
    tasks_dir: pathlib.Path | None = None,
    profiles_dir: pathlib.Path | None = None,
    runtime_override: str | None = None,
) -> ResolvedTaskSpec:
    directory = tasks_dir or TASK_DIR
    target_path = directory / f"{task_id}.yaml"
    if not target_path.is_file():
        canonical_id = str(canonical_bbt_task_id(task_id))
        if canonical_id != task_id:
            target_path = directory / f"{canonical_id}.yaml"
    return resolve_profiles(
        load_task_spec(target_path),
        profiles_dir,
        runtime_override=runtime_override,
    )


def available_tasks(tasks_dir: pathlib.Path | None = None) -> tuple[str, ...]:
    directory = tasks_dir or TASK_DIR
    return tuple(sorted(path.stem for path in directory.glob("*.yaml")))
