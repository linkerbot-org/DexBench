"""扰动矩阵的抽样与注入（交付计划 §10 扰动矩阵、§11.2 种子）。

纯 numpy，不 import 任何引擎依赖：物理组只产出 setup/reset 期的参数 patch（写进
``scene_manifest.json`` 的 ``perturbations`` 块），触觉组是对已录制观测数组的纯函数。
所有幅度数字都来自 ``config/profiles/perturbations_*.yaml``，这里不写死。

三条纪律：

- **种子可复现**。``env_seed = uint64(HMAC_SHA256(split_secret, canonical_json(...))[:8])``，
  流种子 ``SHA256(env_seed || stream_name)``。绝不使用进程相关的 ``hash()``。
- **噪声按计数器生成**。每个 tick 用 ``{stream, tick}`` 作为 Philox counter，一帧内的
  cell 顺序固定，因此某个 cell 的取值与生成顺序、与是否生成了别的帧都无关。
- **配对设计**。``env_seed`` 只依赖 ``[suite_version, task_id, instance_index]``，不含
  因子与强度；因子内部的方向选择也只按因子名派生。所以同一 ``instance_index`` 在
  clean/L1/L2 下除该因子外完全一致，L1 与 L2 还是同向放大。
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
import yaml

from .spec import PROFILE_DIR

#: 默认扰动 profile。换数字必须换文件名与 ``perturbation_version``。
DEFAULT_PROFILE_ID = "perturbations_0.1.0-draft"

#: 默认套件版本；进 env_seed 的 canonical payload，改版即换全部实例。
DEFAULT_SUITE_VERSION = "O6-BBT/0.1.0-draft"

#: 触觉阵列形状 [hand, finger, row, col]，与 sensor_o6_tactile_v0.yaml 一致。
TAXEL_SHAPE = (2, 5, 10, 4)

LEVELS = ("clean", "L1", "L2")


class PerturbationError(RuntimeError):
    """扰动配置或输入不合法。消息是稳定的 snake_case reason_code。"""


# --------------------------------------------------------------------------- #
# profile 加载
# --------------------------------------------------------------------------- #


@functools.lru_cache(maxsize=4)
def load_perturbation_profile(profile_id: str = DEFAULT_PROFILE_ID) -> dict[str, Any]:
    """读扰动 profile。返回的 dict 被缓存，调用方不得原地修改。"""

    path = PROFILE_DIR / f"{profile_id}.yaml"
    if not path.is_file():
        raise PerturbationError(f"perturbation_profile_missing:{profile_id}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PerturbationError(f"perturbation_profile_not_mapping:{profile_id}")
    if data.get("perturbation_schema") != "evolabs.vtla_bench.perturbation.v0":
        raise PerturbationError(
            f"perturbation_profile_schema_mismatch:{data.get('perturbation_schema')}"
        )
    return data


def _profile(profile: dict[str, Any] | None) -> dict[str, Any]:
    return load_perturbation_profile() if profile is None else profile


def _check_level(level: str) -> str:
    if level not in LEVELS:
        raise PerturbationError(f"perturbation_level_unknown:{level}")
    return level


def _factor_config(profile: dict[str, Any], group: str, factor: str) -> dict[str, Any]:
    """按组取因子配置；跨组、未实现、未知三种情况给不同 reason_code。"""

    table = profile.get(group) or {}
    if factor in table and factor != "base":
        return dict(table[factor])
    other = "tactile" if group == "physics" else "physics"
    if factor in (profile.get(other) or {}):
        raise PerturbationError(f"perturbation_factor_group_mismatch:{factor}:{group}")
    if factor in (profile.get("deferred") or {}):
        raise PerturbationError(f"perturbation_factor_not_implemented:{factor}")
    raise PerturbationError(f"perturbation_factor_unknown:{factor}")


# --------------------------------------------------------------------------- #
# §11.2 种子
# --------------------------------------------------------------------------- #


def canonical_json(payload: Any) -> bytes:
    """canonical JSON：键排序、无多余空白、UTF-8。种子的唯一序列化口径。"""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def env_seed(
    task_id: str,
    instance_index: int,
    *,
    split_secret: str,
    suite_version: str = DEFAULT_SUITE_VERSION,
) -> int:
    """``uint64(first_8_bytes(HMAC_SHA256(split_secret, canonical_json([...]))))``。

    ``split_secret`` 是私榜隔离密钥：公开榜用公开常量，私榜用未发布密钥，
    因此同一 ``instance_index`` 在两个榜上是不同的环境实例。
    """

    if not split_secret:
        raise PerturbationError("perturbation_split_secret_empty")
    if instance_index < 0:
        raise PerturbationError(f"perturbation_instance_index_negative:{instance_index}")
    payload = canonical_json([suite_version, task_id, int(instance_index)])
    digest = hmac.new(split_secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def stream_seed(env_seed_value: int, stream_name: str) -> int:
    """``SHA256(env_seed || stream_name)``，返回 256 bit 整数。"""

    if not stream_name:
        raise PerturbationError("perturbation_stream_name_empty")
    digest = hashlib.sha256(
        int(env_seed_value).to_bytes(8, "big", signed=False) + stream_name.encode("utf-8")
    ).digest()
    return int.from_bytes(digest, "big", signed=False)


def design_seed(
    task_id: str,
    name: str,
    *,
    split_secret: str,
    suite_version: str = DEFAULT_SUITE_VERSION,
) -> int:
    """设计层种子：只依赖 ``[suite_version, task_id, name]``，**不含 instance_index**。

    平衡分配（低/高侧、失效 pad、脉冲方向）必须用它：这些分配要在实例之间平衡，
    所以块内置换必须对整批实例一致，不能随每个实例的 env_seed 变。
    """

    if not split_secret:
        raise PerturbationError("perturbation_split_secret_empty")
    payload = canonical_json([suite_version, task_id, "design", name])
    digest = hmac.new(split_secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _generator(stream_seed_value: int, counter: int = 0) -> np.random.Generator:
    """计数器式 bit generator：key 取流种子低 128 bit，counter 由调用方给。

    Philox 是 counter-based 的，所以 ``(stream, counter)`` 一确定，抽出的序列就确定，
    与调用顺序、与别的流是否抽过无关。
    """

    key = int(stream_seed_value) & ((1 << 128) - 1)
    return np.random.Generator(np.random.Philox(key=key, counter=int(counter)))


def _stream(env_seed_value: int, name: str, counter: int = 0) -> np.random.Generator:
    return _generator(stream_seed(env_seed_value, name), counter)


def _balanced_index(n_options: int, instance_index: int, assignment_seed: int) -> int:
    """按 instance 平衡分配选项：每 ``n_options`` 个连续 instance 恰好覆盖每个选项一次。

    ``assignment_seed`` 必须是设计层种子（对整批实例相同），块内顺序由它决定的置换给出，
    所以既平衡又不可从 instance_index 直接猜出。
    """

    if n_options <= 0:
        raise PerturbationError(f"perturbation_balanced_options_invalid:{n_options}")
    block, position = divmod(int(instance_index), n_options)
    permutation = _generator(assignment_seed, counter=block).permutation(n_options)
    return int(permutation[position])


# --------------------------------------------------------------------------- #
# 物理组：setup / reset 期参数 patch
# --------------------------------------------------------------------------- #


def _side_index(
    factor: str, instance_index: int, *, task_id: str, split_secret: str, suite_version: str
) -> int:
    """两侧（低/高）方向的平衡选择。只依赖因子名，不依赖强度 → L1/L2 同向。"""

    assignment = design_seed(
        task_id, f"physics/{factor}/side", split_secret=split_secret, suite_version=suite_version
    )
    return _balanced_index(2, instance_index, assignment)


def _unit_offsets(env_seed_value: int, factor: str, size: int) -> np.ndarray:
    """连续因子的方向系数 u∈[-1,1]，每个实例只抽一次，各强度按幅度缩放。"""

    generator = _stream(env_seed_value, f"physics/{factor}/offset")
    return generator.uniform(-1.0, 1.0, size=size)


def physics_condition(
    task_id: str,
    factor: str,
    level: str,
    instance_index: int,
    *,
    split_secret: str,
    suite_version: str = DEFAULT_SUITE_VERSION,
    n_joints: int = 6,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """返回一个物理扰动实例的 manifest 块。

    ``patch`` 可以直接合进 ``scene_manifest.json`` 的 ``perturbations``；
    ``provenance`` 保留标称值与本次的倍率/偏置，供复现与审计。

    ``n_joints`` 是 ``initial_joint`` 用的关节数，默认 6（AR5-08 单臂 DOF）；
    工作台实际 DOF 与之不同时必须显式传入。
    """

    prof = _profile(profile)
    _check_level(level)
    config = _factor_config(prof, "physics", factor)
    seed_value = env_seed(
        task_id, instance_index, split_secret=split_secret, suite_version=suite_version
    )
    kind = str(config.get("kind"))

    if kind == "multiplier":
        options = [float(x) for x in config[level]]
        side = _side_index(
            factor,
            instance_index,
            task_id=task_id,
            split_secret=split_secret,
            suite_version=suite_version,
        )
        multiplier = options[side] if len(options) > 1 else options[0]
        if factor == "object_mass":
            nominal = float(config["nominal_kg"])
            patch = {"object": {"mass_kg": nominal * multiplier}}
            provenance = {"nominal_kg": nominal, "multiplier": multiplier, "side": side}
        elif factor == "friction":
            # combine_mode=max：接触对的有效系数是两侧材质的较大值，只缩放一种材质
            # 会被另一种的较大值掩盖，所以倍率必须逐材质地作用于全部参与接触的材质。
            nominal = dict(config["nominal"])
            materials = dict(nominal["materials"])
            patch = {
                "materials": {
                    name: {
                        "static_friction": float(values["static_friction"]) * multiplier,
                        "dynamic_friction": float(values["dynamic_friction"]) * multiplier,
                    }
                    for name, values in materials.items()
                },
                "combine_mode": nominal["combine_mode"],
            }
            provenance = {"nominal": nominal, "multiplier": multiplier, "side": side}
        else:  # pragma: no cover - profile 新增 multiplier 因子时必须显式补一支
            raise PerturbationError(f"perturbation_factor_not_implemented:{factor}")

    elif kind == "absolute":
        options = [float(x) for x in config[level]]
        side = _side_index(
            factor,
            instance_index,
            task_id=task_id,
            split_secret=split_secret,
            suite_version=suite_version,
        )
        value = options[side] if len(options) > 1 else options[0]
        patch = {"object": {"diameter_m": value, "radius_m": value / 2.0}}
        provenance = {"nominal_m": float(config["nominal_m"]), "side": side}
        if config.get("mass_fixed"):
            provenance["mass_fixed"] = True

    elif kind == "uniform_offset" and factor == "box_layout":
        amplitude = dict(config[level])
        targets = [str(t).split(".")[-1] for t in config["target"]]
        unit = _unit_offsets(seed_value, factor, 3 * len(targets)).reshape(len(targets), 3)
        boxes: dict[str, Any] = {}
        for index, name in enumerate(targets):
            boxes[name] = {
                "dxy_m": [
                    float(unit[index, 0] * float(amplitude["xy_m"])),
                    float(unit[index, 1] * float(amplitude["xy_m"])),
                ],
                "dyaw_deg": float(unit[index, 2] * float(amplitude["yaw_deg"])),
            }
        patch = {"boxes": boxes}
        provenance = {"amplitude": amplitude, "unit_offsets": unit.tolist()}

    elif kind == "uniform_offset" and factor == "initial_joint":
        amplitude_deg = float(dict(config[level])["deg"])
        unit = _unit_offsets(seed_value, factor, int(n_joints))
        patch = {"joints": {"offsets_deg": [float(u * amplitude_deg) for u in unit]}}
        provenance = {"amplitude_deg": amplitude_deg, "unit_offsets": unit.tolist()}

    else:  # pragma: no cover
        raise PerturbationError(f"perturbation_kind_unknown:{factor}:{kind}")

    return {
        "perturbation_schema": prof["perturbation_schema"],
        "perturbation_version": prof["perturbation_version"],
        "suite_version": suite_version,
        "task_id": task_id,
        "instance_index": int(instance_index),
        "group": "physics",
        "factor": factor,
        "level": level,
        "injection": config.get("injection"),
        "env_seed": seed_value,
        "paired_group": f"{suite_version}|{task_id}|{int(instance_index)}",
        "patch": patch,
        "provenance": provenance,
    }


# --------------------------------------------------------------------------- #
# 触觉组
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TactileSensorProfile:
    """响应链的名义参数（与 sensor_o6_tactile_v0.yaml 同源）。"""

    counts_per_newton: float = 12.75
    trigger_deadband_n: float = 0.5
    noise_sigma_counts: float = 1.0
    saturation_counts: int = 255

    @classmethod
    def from_profile(cls, profile: dict[str, Any] | None = None) -> TactileSensorProfile:
        base = dict(_profile(profile)["tactile"]["base"])
        return cls(
            counts_per_newton=float(base["counts_per_newton"]),
            trigger_deadband_n=float(base["trigger_deadband_n"]),
            noise_sigma_counts=float(base["noise_sigma_counts"]),
            saturation_counts=int(base["saturation_counts"]),
        )


@dataclass(frozen=True)
class TactileCondition:
    """一条触觉条件：只有被扰动的那个因子取 L1/L2，其余保持 clean。"""

    factor: str
    level: str
    noise_sigma_counts: float
    gain_scale: float
    bias_amplitude_counts: float
    failure_mode: str
    failure_cell_fraction: float
    delay_frames: int
    dropout_p: float
    dropout_max_run: int
    deadband_n: float


def tactile_condition(
    factor: str,
    level: str,
    *,
    instance_index: int = 0,
    assignment_seed: int = 0,
    profile: dict[str, Any] | None = None,
) -> TactileCondition:
    """构造触觉条件。

    ``gain`` 因子的高/低侧按 instance 平衡分配。``assignment_seed`` 必须是设计层种子
    （见 ``design_seed``），对整批实例相同；默认 0 是"只有一批"的退化情形，
    平衡性仍然成立，但不同任务之间的分配不解耦，批量生成一律走 manifest 层。
    """

    prof = _profile(profile)
    _check_level(level)
    config = _factor_config(prof, "tactile", factor)
    table = prof["tactile"]
    base = TactileSensorProfile.from_profile(prof)

    values = {
        "noise_sigma_counts": float(table["noise"]["clean"]),
        "gain_scale": float(table["gain"]["clean"][0]),
        "bias_amplitude_counts": float(table["bias"]["clean"]),
        "failure_mode": str(table["failure"]["clean"]["mode"]),
        "failure_cell_fraction": 0.0,
        "delay_frames": int(table["delay"]["clean"]),
        "dropout_p": float(table["dropout"]["clean"]),
        "dropout_max_run": int(table["dropout"]["max_consecutive_frames"]),
        "deadband_n": float(base.trigger_deadband_n),
    }

    if level != "clean":
        if factor == "noise":
            values["noise_sigma_counts"] = float(config[level])
        elif factor == "gain":
            options = [float(x) for x in config[level]]
            side = _balanced_index(2, instance_index, assignment_seed)
            values["gain_scale"] = options[side] if len(options) > 1 else options[0]
        elif factor == "bias":
            values["bias_amplitude_counts"] = float(config[level])
        elif factor == "failure":
            spec = dict(config[level])
            values["failure_mode"] = str(spec["mode"])
            values["failure_cell_fraction"] = float(spec.get("cell_fraction", 0.0))
        elif factor == "delay":
            values["delay_frames"] = int(config[level])
        elif factor == "dropout":
            values["dropout_p"] = float(config[level])
        elif factor == "deadband":
            values["deadband_n"] = float(config[level])
        else:  # pragma: no cover
            raise PerturbationError(f"perturbation_factor_not_implemented:{factor}")

    return TactileCondition(factor=factor, level=level, **values)


@dataclass(frozen=True)
class TactileEpisodeDraw:
    """整集固定的触觉扰动实现：每 pad 偏置与 stuck-at-zero 掩码。"""

    bias_counts: np.ndarray  # [2, 5] float，counts
    stuck_mask: np.ndarray  # [2, 5, 10, 4] bool，True 表示恒零
    failed_pad: tuple[int, int] | None


def tactile_episode_draw(
    condition: TactileCondition,
    *,
    env_seed_value: int,
    instance_index: int,
    assignment_seed: int = 0,
    shape: Sequence[int] = TAXEL_SHAPE,
) -> TactileEpisodeDraw:
    """抽这一集的偏置与失效布局。整集固定，与 tick 无关。

    ``assignment_seed`` 只用于 ``pad_row`` 失效 pad 的跨实例平衡轮转，含义同
    ``tactile_condition``；per-pad 偏置与 cell 级 stuck 位置仍由本集的 ``env_seed`` 决定。
    """

    hands, fingers, rows, cols = (int(x) for x in shape)
    n_pads = hands * fingers

    bias = np.zeros((hands, fingers), dtype=np.float64)
    if condition.bias_amplitude_counts != 0.0:
        # 符号在 pad 上平衡：一半 +、一半 −，避免整只手系统性偏高。
        signs = np.array([1.0] * (n_pads // 2) + [-1.0] * (n_pads - n_pads // 2))
        signs = _stream(env_seed_value, "tactile/bias/sign").permutation(signs)
        bias = (signs * condition.bias_amplitude_counts).reshape(hands, fingers)

    stuck = np.zeros((hands, fingers, rows, cols), dtype=bool)
    failed_pad: tuple[int, int] | None = None
    if condition.failure_mode == "cells":
        # 每 pad 分到同样多的 stuck cell（5% × 400 = 20 → 每 pad 2 个），行不重复。
        total = round(condition.failure_cell_fraction * hands * fingers * rows * cols)
        per_pad = total // n_pads
        if per_pad <= 0:
            raise PerturbationError(
                f"perturbation_failure_fraction_too_small:{condition.failure_cell_fraction}"
            )
        for hand in range(hands):
            for finger in range(fingers):
                generator = _stream(env_seed_value, f"tactile/failure/cells/{hand}/{finger}")
                chosen_rows = generator.permutation(rows)[:per_pad]
                chosen_cols = generator.integers(0, cols, size=per_pad)
                stuck[hand, finger, chosen_rows, chosen_cols] = True
    elif condition.failure_mode == "pad_row":
        # "单 pad 整行"：整个 pad 的 taxel 全部失效，失效 pad 在实例之间平衡轮转。
        index = _balanced_index(n_pads, instance_index, assignment_seed)
        failed_pad = (index // fingers, index % fingers)
        stuck[failed_pad[0], failed_pad[1], :, :] = True
    elif condition.failure_mode != "none":  # pragma: no cover
        raise PerturbationError(f"perturbation_failure_mode_unknown:{condition.failure_mode}")

    return TactileEpisodeDraw(bias_counts=bias, stuck_mask=stuck, failed_pad=failed_pad)


def tactile_noise_counts(
    ticks: Sequence[int] | np.ndarray,
    *,
    env_seed_value: int,
    sigma_counts: float,
    shape: Sequence[int] = TAXEL_SHAPE,
    stream_name: str = "tactile/noise",
) -> np.ndarray:
    """按 ``{stream, tick, cell}`` 计数器生成高斯噪声 [T, *shape]（单位 counts）。

    每个 tick 用自己的 Philox counter，一帧内 cell 按固定索引顺序取值，因此
    某个 cell 的噪声只由 ``(stream, tick, cell)`` 决定；σ 只做线性缩放，
    所以 σ 单调时同一 cell 的噪声也同向单调。
    """

    seed_value = stream_seed(env_seed_value, stream_name)
    cells = int(np.prod(shape))
    out = np.empty((len(ticks), *[int(x) for x in shape]), dtype=np.float64)
    for index, tick in enumerate(ticks):
        draw = _generator(seed_value, counter=int(tick)).standard_normal(cells)
        out[index] = draw.reshape([int(x) for x in shape])
    return out * float(sigma_counts)


def dropout_transport_valid(
    ticks: Sequence[int] | np.ndarray,
    *,
    env_seed_value: int,
    p: float,
    max_run: int = 3,
    base_valid: np.ndarray | None = None,
) -> np.ndarray:
    """丢包掩码：Bernoulli(p) 丢帧，并把任何连续丢包截断到 ``max_run`` 帧。

    截断是"第 4 帧起强制放行"，不是重抽，所以结果仍然是 tick 的纯函数。
    """

    if not 0.0 <= p <= 1.0:
        raise PerturbationError(f"perturbation_dropout_p_out_of_range:{p}")
    if max_run < 1:
        raise PerturbationError(f"perturbation_dropout_max_run_invalid:{max_run}")
    seed_value = stream_seed(env_seed_value, "tactile/dropout")
    valid = (
        np.ones(len(ticks), dtype=bool)
        if base_valid is None
        else np.asarray(base_valid, dtype=bool).copy()
    )
    run = 0
    for index, tick in enumerate(ticks):
        if p <= 0.0:
            continue
        draw = float(_generator(seed_value, counter=int(tick)).random())
        if draw < p and run < max_run:
            valid[index] = False
            run += 1
        else:
            run = 0
    return valid


@dataclass(frozen=True)
class TactileStream:
    """扰动后的策略可见触觉流。``counts`` 是唯一可透传给策略的量。"""

    counts: np.ndarray  # [T, 2, 5, 10, 4] uint8
    capture_tick: np.ndarray  # [T] int64，不受延迟影响
    arrival_tick: np.ndarray  # [T] int64
    transport_valid: np.ndarray  # [T] bool
    draw: TactileEpisodeDraw


def counts_to_force_n(counts: np.ndarray, sensor: TactileSensorProfile) -> np.ndarray:
    """把已量化的 counts 反解成 taxel 法向力（N）。

    死区是门控不是减法（见 ``tactile/response.py``），所以 ``counts > 0`` 时
    ``f = counts / gain``，**不再加回阈值**；``counts == 0`` 时真实力落在阈值以下，
    信息已经丢失，只能取 0。从 counts 出发再抬高阈值只能更严，不能恢复被门掉的力。
    """

    counts_f = np.asarray(counts, dtype=np.float64)
    force = np.zeros_like(counts_f)
    active = counts_f > 0.0
    force[active] = counts_f[active] / sensor.counts_per_newton
    return force


def sensed_increment(
    condition: TactileCondition, sensor: TactileSensorProfile
) -> TactileCondition:
    """对**已经过名义传感器链**的读数再施扰动时，只叠加相对名义链的增量。

    已量化的读数里已经有名义噪声（σ = ``sensor.noise_sigma_counts``）和名义死区，
    再走一遍完整响应链会把它们叠两次：clean 档本该是恒等，L1 的实际噪声也不再是标称值。
    所以噪声补足到目标 σ（加独立噪声 ``sqrt(σ² − σ_base²)``），死区只在抬高时重新门控；
    其余因子（增益、偏置、失效、延迟、丢帧）本来就是相对名义链的变化，原样保留。
    这样 clean 档对读数是恒等变换，每个条件与触觉正常只差被扰动的那一个因子。
    """

    base_sigma = float(sensor.noise_sigma_counts)
    sigma = math.sqrt(max(float(condition.noise_sigma_counts) ** 2 - base_sigma**2, 0.0))
    deadband = (
        float(condition.deadband_n)
        if condition.deadband_n > sensor.trigger_deadband_n
        else 0.0
    )
    return replace(condition, noise_sigma_counts=sigma, deadband_n=deadband)


def _frame_period(capture_tick: np.ndarray) -> int:
    if capture_tick.size < 2:
        return 1
    period = int(np.median(np.diff(capture_tick)))
    return max(1, period)


def apply_tactile_perturbation(
    force_n: np.ndarray,
    capture_tick: Sequence[int] | np.ndarray,
    *,
    condition: TactileCondition,
    env_seed_value: int,
    instance_index: int = 0,
    assignment_seed: int = 0,
    sensor: TactileSensorProfile | None = None,
    arrival_tick: Sequence[int] | np.ndarray | None = None,
    transport_valid: Sequence[bool] | np.ndarray | None = None,
    ticks_per_frame: int | None = None,
) -> TactileStream:
    """对每 taxel 法向力施加触觉扰动，产出策略可见的 counts 流。

    响应链顺序（与 profile 的 ``tactile.base`` 注释一致）::

        counts = where(f_n < deadband, 0, f_n * gain * gain_scale)
              -> + bias(每 pad 固定) -> + noise(σ counts)
              -> clip[0, saturation] -> round -> uint8 -> stuck-at-zero
              -> where(f_n < deadband, 0, counts)

    死区是最终输出的**门控**：低于阈值严格归零，偏置和噪声不能重新产生读数；
    等于或高于阈值按原力换算、不减去阈值，保留偏置和噪声。这与传感器模型
    ``tactile/response.py`` 的 ``trigger_force_n`` 一致。

    延迟只后移 ``arrival_tick``；丢包只写 ``transport_valid``，两者都不改 counts 本身。
    """

    sensor = TactileSensorProfile.from_profile() if sensor is None else sensor
    force = np.asarray(force_n, dtype=np.float64)
    if force.ndim != 5 or tuple(force.shape[1:]) != TAXEL_SHAPE:
        raise PerturbationError(f"perturbation_tactile_shape_invalid:{tuple(force.shape)}")
    ticks = np.asarray(capture_tick, dtype=np.int64)
    if ticks.shape != (force.shape[0],):
        raise PerturbationError(f"perturbation_capture_tick_shape_invalid:{tuple(ticks.shape)}")

    draw = tactile_episode_draw(
        condition,
        env_seed_value=env_seed_value,
        instance_index=instance_index,
        assignment_seed=assignment_seed,
    )

    # 没有力的 cell 一律门掉：死区为 0（只叠增量、见 sensed_increment）时也不让偏置和噪声凭空产生读数
    below = (force < condition.deadband_n) | (force <= 0.0)
    gated = np.where(below, 0.0, force)
    counts = gated * sensor.counts_per_newton * condition.gain_scale
    counts = counts + draw.bias_counts[None, :, :, None, None]
    if condition.noise_sigma_counts > 0.0:
        counts = counts + tactile_noise_counts(
            ticks, env_seed_value=env_seed_value, sigma_counts=condition.noise_sigma_counts
        )
    counts = np.clip(np.rint(counts), 0.0, float(sensor.saturation_counts)).astype(np.uint8)
    counts[:, draw.stuck_mask] = 0
    counts[below] = 0

    period = _frame_period(ticks) if ticks_per_frame is None else int(ticks_per_frame)
    base_arrival = ticks if arrival_tick is None else np.asarray(arrival_tick, dtype=np.int64)
    if base_arrival.shape != ticks.shape:
        raise PerturbationError(
            f"perturbation_arrival_tick_shape_invalid:{tuple(base_arrival.shape)}"
        )
    delayed = base_arrival + np.int64(condition.delay_frames * period)

    valid = dropout_transport_valid(
        ticks,
        env_seed_value=env_seed_value,
        p=condition.dropout_p,
        max_run=condition.dropout_max_run,
        base_valid=None if transport_valid is None else np.asarray(transport_valid, dtype=bool),
    )

    return TactileStream(
        counts=counts,
        capture_tick=ticks,
        arrival_tick=delayed,
        transport_valid=valid,
        draw=draw,
    )


def perturb_recorded_counts(
    counts: np.ndarray,
    capture_tick: Sequence[int] | np.ndarray,
    *,
    condition: TactileCondition,
    env_seed_value: int,
    instance_index: int = 0,
    assignment_seed: int = 0,
    sensor: TactileSensorProfile | None = None,
    arrival_tick: Sequence[int] | np.ndarray | None = None,
    transport_valid: Sequence[bool] | np.ndarray | None = None,
) -> TactileStream:
    """对已录制的 ``[T,2,5,10,4] uint8`` 观测再施扰动（先反解成力，再走响应链）。

    只在原始力已经不可得时使用；触发阈以下的信息无法恢复，见 ``counts_to_force_n``。
    读数已经过名义传感器链，只叠加相对它的增量（见 :func:`sensed_increment`），clean 档是恒等。
    """

    array = np.asarray(counts)
    if array.dtype != np.uint8:
        raise PerturbationError(f"perturbation_counts_dtype_invalid:{array.dtype}")
    sensor = TactileSensorProfile.from_profile() if sensor is None else sensor
    return apply_tactile_perturbation(
        counts_to_force_n(array, sensor),
        capture_tick,
        condition=sensed_increment(condition, sensor),
        env_seed_value=env_seed_value,
        instance_index=instance_index,
        assignment_seed=assignment_seed,
        sensor=sensor,
        arrival_tick=arrival_tick,
        transport_valid=transport_valid,
    )


class TactileFrame(NamedTuple):
    """单帧交付结果。按 ``(counts, arrival_tick, transport_valid)`` 解包。"""

    counts: np.ndarray  # [*shape] uint8，策略可见的那一份
    arrival_tick: int
    transport_valid: bool


class TactileConditionRunner:
    """按帧增量施加触觉条件，与 :func:`apply_tactile_perturbation` **逐位一致**。

    在线录制拿不到整集数组，只能一帧一帧地扰动，所以这里把批量实现的响应链拆成单帧。
    噪声、偏置、失效、增益、死区都是 ``{stream_seed, tick, cell}`` 的纯函数，与调用顺序
    无关；唯一的跨帧状态是丢包的连续长度计数，而批量实现同样是顺序扫描，因此只要喂进来
    的 tick 顺序与批量一致，两边的 counts / arrival_tick / transport_valid 都逐位相同。

    ``ticks_per_frame`` 是观测周期（物理 tick 数）。批量实现从 ``capture_tick`` 的中位
    差分反推它；在线只有当前这一帧，所以必须显式给，否则延迟会被按 1 个物理步换算。
    """

    def __init__(
        self,
        condition: TactileCondition,
        *,
        env_seed_value: int,
        instance_index: int = 0,
        assignment_seed: int = 0,
        sensor: TactileSensorProfile | None = None,
        ticks_per_frame: int = 1,
        shape: Sequence[int] = TAXEL_SHAPE,
    ) -> None:
        if int(ticks_per_frame) < 1:
            raise PerturbationError(f"perturbation_ticks_per_frame_invalid:{ticks_per_frame}")
        if not 0.0 <= condition.dropout_p <= 1.0:
            raise PerturbationError(f"perturbation_dropout_p_out_of_range:{condition.dropout_p}")
        if condition.dropout_max_run < 1:
            raise PerturbationError(
                f"perturbation_dropout_max_run_invalid:{condition.dropout_max_run}"
            )
        self.condition = condition
        self.env_seed_value = int(env_seed_value)
        self.instance_index = int(instance_index)
        self.assignment_seed = int(assignment_seed)
        self.sensor = TactileSensorProfile.from_profile() if sensor is None else sensor
        self._sensed = sensed_increment(condition, self.sensor)
        self.shape = tuple(int(x) for x in shape)
        self.ticks_per_frame = int(ticks_per_frame)
        self.draw = tactile_episode_draw(
            condition,
            env_seed_value=self.env_seed_value,
            instance_index=self.instance_index,
            assignment_seed=self.assignment_seed,
            shape=self.shape,
        )
        self._noise_seed = stream_seed(self.env_seed_value, "tactile/noise")
        self._dropout_seed = stream_seed(self.env_seed_value, "tactile/dropout")
        self._cells = int(np.prod(self.shape))
        self._run = 0

    @classmethod
    def from_manifest(
        cls,
        instance: Mapping[str, Any],
        *,
        ticks_per_frame: int = 1,
        sensor: TactileSensorProfile | None = None,
        shape: Sequence[int] = TAXEL_SHAPE,
    ) -> TactileConditionRunner:
        """从 ``python -m vtla_bench.benchmark perturb`` 生成的实例块构造。

        实例块里的 ``condition`` 就是 :class:`TactileCondition` 的字段全集，所以这里
        不重新抽样，直接复原——manifest 落盘的条件与运行时施加的条件必须是同一份。
        """

        if str(instance.get("group")) != "tactile":
            raise PerturbationError(f"perturbation_instance_group_mismatch:{instance.get('group')}")
        condition = tactile_condition_from_manifest(instance)
        return cls(
            condition,
            env_seed_value=int(instance["env_seed"]),
            instance_index=int(instance.get("instance_index", 0)),
            assignment_seed=int(instance.get("assignment_seed", 0)),
            sensor=sensor,
            ticks_per_frame=ticks_per_frame,
            shape=shape,
        )

    @property
    def delay_ticks(self) -> int:
        """延迟折算成物理 tick：``delay_frames × ticks_per_frame``。"""

        return int(self.condition.delay_frames) * self.ticks_per_frame

    def reset(self) -> None:
        """回到集首状态。只清丢包的连续长度计数——其余都是 tick 的纯函数。"""

        self._run = 0

    def step_force(self, force_n: np.ndarray, capture_tick: int) -> TactileFrame:
        """一帧 taxel 法向力 → 策略可见的 counts。语义同批量实现的响应链。"""

        return self._respond(force_n, capture_tick, self.condition)

    def _respond(
        self, force_n: np.ndarray, capture_tick: int, condition: TactileCondition
    ) -> TactileFrame:
        force = np.asarray(force_n, dtype=np.float64)
        if tuple(force.shape) != self.shape:
            raise PerturbationError(f"perturbation_tactile_shape_invalid:{tuple(force.shape)}")
        tick = int(capture_tick)

        below = (force < condition.deadband_n) | (force <= 0.0)
        gated = np.where(below, 0.0, force)
        counts = gated * self.sensor.counts_per_newton * condition.gain_scale
        counts = counts + self.draw.bias_counts[:, :, None, None]
        if condition.noise_sigma_counts > 0.0:
            noise = _generator(self._noise_seed, counter=tick).standard_normal(self._cells)
            counts = counts + noise.reshape(self.shape) * float(condition.noise_sigma_counts)
        counts = np.clip(np.rint(counts), 0.0, float(self.sensor.saturation_counts)).astype(
            np.uint8
        )
        counts[self.draw.stuck_mask] = 0
        counts[below] = 0

        return TactileFrame(
            counts=counts,
            arrival_tick=tick + self.delay_ticks,
            transport_valid=self._dropout_step(tick),
        )

    def step(self, counts_uint8: np.ndarray, capture_tick: int) -> TactileFrame:
        """一帧**已量化**的 counts → 策略可见的 counts（先反解成力再走响应链）。

        与 :func:`perturb_recorded_counts` 同口径：死区以下的信息已经丢了，恢复不了；
        读数已经过名义传感器链，只叠加相对它的增量，clean 档是恒等。
        """

        array = np.asarray(counts_uint8)
        if array.dtype != np.uint8:
            raise PerturbationError(f"perturbation_counts_dtype_invalid:{array.dtype}")
        return self._respond(counts_to_force_n(array, self.sensor), capture_tick, self._sensed)

    def _dropout_step(self, tick: int) -> bool:
        """Bernoulli(p) 丢帧 + 连续丢包截断，逐帧复刻 ``dropout_transport_valid``。"""

        if self.condition.dropout_p <= 0.0:
            return True
        draw = float(_generator(self._dropout_seed, counter=int(tick)).random())
        if draw < self.condition.dropout_p and self._run < self.condition.dropout_max_run:
            self._run += 1
            return False
        self._run = 0
        return True


def tactile_condition_from_manifest(instance: Mapping[str, Any]) -> TactileCondition:
    """manifest 实例块 → :class:`TactileCondition`。缺字段直接报错，不补默认值。"""

    values = instance.get("condition")
    if not isinstance(values, Mapping):
        raise PerturbationError("perturbation_instance_condition_missing")
    try:
        return TactileCondition(
            factor=str(instance["factor"]),
            level=_check_level(str(instance["level"])),
            noise_sigma_counts=float(values["noise_sigma_counts"]),
            gain_scale=float(values["gain_scale"]),
            bias_amplitude_counts=float(values["bias_amplitude_counts"]),
            failure_mode=str(values["failure_mode"]),
            failure_cell_fraction=float(values["failure_cell_fraction"]),
            delay_frames=int(values["delay_frames"]),
            dropout_p=float(values["dropout_p"]),
            dropout_max_run=int(values["dropout_max_run"]),
            deadband_n=float(values["deadband_n"]),
        )
    except KeyError as error:
        raise PerturbationError(
            f"perturbation_instance_condition_key_missing:{error.args[0]}"
        ) from error


def tactile_condition_manifest(
    task_id: str,
    factor: str,
    level: str,
    instance_index: int,
    *,
    split_secret: str,
    suite_version: str = DEFAULT_SUITE_VERSION,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """触觉条件的 manifest 块：条件参数 + 这一集实际抽到的偏置与失效布局。"""

    prof = _profile(profile)
    seed_value = env_seed(
        task_id, instance_index, split_secret=split_secret, suite_version=suite_version
    )
    assignment = design_seed(
        task_id,
        f"tactile/{factor}/assignment",
        split_secret=split_secret,
        suite_version=suite_version,
    )
    condition = tactile_condition(
        factor, level, instance_index=instance_index, assignment_seed=assignment, profile=prof
    )
    draw = tactile_episode_draw(
        condition,
        env_seed_value=seed_value,
        instance_index=instance_index,
        assignment_seed=assignment,
    )
    stuck = np.argwhere(draw.stuck_mask)
    return {
        "perturbation_schema": prof["perturbation_schema"],
        "perturbation_version": prof["perturbation_version"],
        "suite_version": suite_version,
        "task_id": task_id,
        "instance_index": int(instance_index),
        "group": "tactile",
        "factor": factor,
        "level": level,
        "injection": _factor_config(prof, "tactile", factor).get("injection"),
        "env_seed": seed_value,
        "assignment_seed": assignment,
        "paired_group": f"{suite_version}|{task_id}|{int(instance_index)}",
        "condition": {
            "noise_sigma_counts": condition.noise_sigma_counts,
            "gain_scale": condition.gain_scale,
            "bias_amplitude_counts": condition.bias_amplitude_counts,
            "failure_mode": condition.failure_mode,
            "failure_cell_fraction": condition.failure_cell_fraction,
            "delay_frames": condition.delay_frames,
            "dropout_p": condition.dropout_p,
            "dropout_max_run": condition.dropout_max_run,
            "deadband_n": condition.deadband_n,
        },
        "draw": {
            "bias_counts": draw.bias_counts.tolist(),
            "failed_pad": list(draw.failed_pad) if draw.failed_pad else None,
            "stuck_cells": stuck.tolist(),
        },
    }


# --------------------------------------------------------------------------- #
# 组合条件与 bbt_retain 脉冲
# --------------------------------------------------------------------------- #


def combination_condition(name: str, *, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """取三个预注册组合压力条件之一。未实现的组合直接报错，不做部分降级。"""

    prof = _profile(profile)
    table = prof.get("combinations") or {}
    if name not in table:
        raise PerturbationError(f"perturbation_combination_unknown:{name}")
    entry = dict(table[name])
    if not entry.get("implemented", False):
        raise PerturbationError(f"perturbation_combination_not_implemented:{name}")
    return entry


def retain_impulse_waveform(
    task_id: str,
    instance_index: int,
    *,
    split_secret: str,
    mass_kg: float,
    suite_version: str = DEFAULT_SUITE_VERSION,
    challenge_start_s: float = 0.0,
    dt_s: float | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``bbt_retain`` 的保留挑战脉冲波形（setup 期生成）。

    首次挑战窗内 ``U[0.25,0.75] s`` 后横向恒力 ``0.10 s``，冲量 ``J = m * 0.5 m/s``，
    四个水平方向按 instance 平衡抽样。给了 ``dt_s`` 就一并返回离散采样波形。
    """

    prof = _profile(profile)
    config = prof["retain_impulse"]
    if mass_kg <= 0.0:
        raise PerturbationError(f"perturbation_impulse_mass_invalid:{mass_kg}")
    seed_value = env_seed(
        task_id, instance_index, split_secret=split_secret, suite_version=suite_version
    )
    low, high = (float(x) for x in config["onset_s"])
    onset = float(_stream(seed_value, "retain_impulse/onset").uniform(low, high))
    directions = list(config["directions"])
    index = _balanced_index(
        len(directions),
        instance_index,
        design_seed(
            task_id,
            "retain_impulse/direction",
            split_secret=split_secret,
            suite_version=suite_version,
        ),
    )
    direction = directions[index]
    duration = float(config["duration_s"])
    impulse = float(mass_kg) * float(config["delta_v_mps"])
    magnitude = impulse / duration
    axis = np.asarray(direction["xyz"], dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))

    result: dict[str, Any] = {
        "perturbation_schema": prof["perturbation_schema"],
        "perturbation_version": prof["perturbation_version"],
        "suite_version": suite_version,
        "task_id": task_id,
        "instance_index": int(instance_index),
        "group": "retain_impulse",
        "env_seed": seed_value,
        "onset_s": challenge_start_s + onset,
        "onset_offset_s": onset,
        "duration_s": duration,
        "direction": direction["name"],
        "direction_xyz": axis.tolist(),
        "impulse_ns": impulse,
        "force_n": magnitude,
        "force_xyz_n": (axis * magnitude).tolist(),
    }
    if dt_s is not None:
        if dt_s <= 0.0:
            raise PerturbationError(f"perturbation_impulse_dt_invalid:{dt_s}")
        n_samples = max(1, math.floor(duration / dt_s + 1e-9))
        result["samples_force_xyz_n"] = np.tile(axis * magnitude, (n_samples, 1)).tolist()
        result["sample_dt_s"] = float(dt_s)
    return result


# --------------------------------------------------------------------------- #
# 配对实例批量生成
# --------------------------------------------------------------------------- #


def condition_manifest(
    task_id: str,
    factor: str,
    level: str,
    instance_index: int,
    *,
    split_secret: str,
    suite_version: str = DEFAULT_SUITE_VERSION,
    profile: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """按因子所属的组分派到物理或触觉 manifest 生成器。"""

    prof = _profile(profile)
    if factor in (prof.get("physics") or {}):
        return physics_condition(
            task_id,
            factor,
            level,
            instance_index,
            split_secret=split_secret,
            suite_version=suite_version,
            profile=prof,
            **kwargs,
        )
    if factor in (prof.get("tactile") or {}) and factor != "base":
        return tactile_condition_manifest(
            task_id,
            factor,
            level,
            instance_index,
            split_secret=split_secret,
            suite_version=suite_version,
            profile=prof,
        )
    if factor in (prof.get("deferred") or {}):
        raise PerturbationError(f"perturbation_factor_not_implemented:{factor}")
    raise PerturbationError(f"perturbation_factor_unknown:{factor}")


def paired_instances(
    task_id: str,
    factor: str,
    level: str,
    count: int,
    *,
    split_secret: str,
    suite_version: str = DEFAULT_SUITE_VERSION,
    start_index: int = 0,
    profile: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """生成 ``count`` 个配对实例的 manifest。同 ``instance_index`` 跨强度可直接配对。"""

    if count <= 0:
        raise PerturbationError(f"perturbation_instance_count_invalid:{count}")
    return [
        condition_manifest(
            task_id,
            factor,
            level,
            index,
            split_secret=split_secret,
            suite_version=suite_version,
            profile=profile,
            **kwargs,
        )
        for index in range(int(start_index), int(start_index) + int(count))
    ]


def available_factors(profile: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """列出已实现的因子，按组分类。CLI 的 ``--factor`` 帮助文本用它。"""

    prof = _profile(profile)
    return {
        "physics": sorted(prof.get("physics") or {}),
        "tactile": sorted(k for k in (prof.get("tactile") or {}) if k != "base"),
    }
