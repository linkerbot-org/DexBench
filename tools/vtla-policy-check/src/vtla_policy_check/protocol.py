"""VTLA 打榜容器推理协议 v1 的纯校验逻辑。

协议规范见仓库根目录 ``docs/spec.zh-CN.md``。relay、预检和参赛者本地
自检工具共用这一份实现：metadata、观测、动作、图像缩放与故障归因只在这里定义，避免两边各写
一套、对同一个镜像给出不同结论。

本模块不做网络、不依赖 Isaac 或 OpenCV，只依赖 numpy 与本体合同加载器。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from .contracts import Embodiment, load

SCHEMA = "evolabs.vtla.policy.v1"
#: 与示教合成、评测渲染同名的七路相机。
CAMERAS = ("chest_left", "chest_right", "head_left", "head_right", "wrist_left", "wrist_right", "overview")
#: 相机始终按标定合同以 1280×720 渲染，缩放只在 relay 里做。
NATIVE_SIZE = (720, 1280)
MIN_IMAGE_SIDE = 64
MAX_ACTION_HORIZON = 1000
MAX_MODEL_NAME = 128
MAX_INFO_BYTES = 4096
STATE_KEY = "observation.state"
PROMPT_KEY = "prompt"
IMAGE_PREFIX = "observation.images."
TACTILE_PREFIX = "observation.tactile."
EPISODE_KEY = "vtla.episode_id"
STEP_KEY = "vtla.step"
REQUIRED_FIELDS = frozenset({"schema", "embodiment", "observation_keys", "image_layout", "action_horizon",
                             "model_name"})
#: 未知字段一律拒绝（草案推荐值）：协议演进时显式升级 schema，而不是悄悄多读一个字段。
OPTIONAL_FIELDS = frozenset({"image_size", "image_resize", "model_version", "paper_url", "code_url"})
RESIZE_MODES = ("stretch", "letterbox")
#: openPI ``WebsocketPolicyServer`` 自己会在动作旁边附带的计时字段，不算违反协议。
SERVER_TIMING_KEYS = frozenset({"server_timing", "policy_timing"})

POLICY_FAULT = "policy_fault"
PLATFORM_FAULT = "platform_fault"
EPISODE = "episode"
JOB = "job"


class ProtocolFault(Exception):
    """带归因的协议故障。

    ``category`` 决定计不计分：``policy_fault`` 是模型的错，当集计失败（``scope=episode``）或整个
    作业拒绝（``scope=job``）；``platform_fault`` 是平台的错，不进分母、由平台重跑。
    ``reason`` 是稳定的 snake_case 原因码，报告和榜单按它匹配。
    """

    def __init__(self, category, scope, reason, detail=None):
        if category not in (POLICY_FAULT, PLATFORM_FAULT) or scope not in (EPISODE, JOB):
            raise ValueError("protocol_fault_classification_invalid")
        super().__init__(reason)
        self.category, self.scope, self.reason, self.detail = category, scope, reason, detail

    def as_dict(self):
        return {"category": self.category, "scope": self.scope, "reason": self.reason,
                "detail": None if self.detail is None else str(self.detail)[:200]}


def policy_fault(reason, detail=None, *, scope=EPISODE):
    return ProtocolFault(POLICY_FAULT, scope, reason, detail)


def platform_fault(reason, detail=None):
    return ProtocolFault(PLATFORM_FAULT, EPISODE, reason, detail)


@dataclass(frozen=True)
class PolicySpec:
    """一份通过校验的 metadata。``cameras`` 与 ``tactile_sides`` 按 ``observation_keys`` 的声明顺序。"""

    embodiment: Embodiment
    observation_keys: tuple[str, ...]
    cameras: tuple[str, ...]
    tactile_sides: tuple[str, ...]
    image_layout: str
    action_horizon: int
    image_size: tuple[int, int] | None
    image_resize: str
    model_name: str

    @property
    def wants_state(self):
        return STATE_KEY in self.observation_keys

    @property
    def wants_prompt(self):
        return PROMPT_KEY in self.observation_keys


def metadata_digest(raw):
    """metadata 帧原始字节的 sha256。首次验收钉住它，之后每次连接逐字节比对。"""
    if not isinstance(raw, (bytes, bytearray)):
        raise policy_fault("policy_metadata_not_binary", scope=JOB)
    return hashlib.sha256(raw).hexdigest()


def _job_fault(reason, detail=None):
    return policy_fault(reason, detail, scope=JOB)


def _observation_key(key, contract):
    if key in (STATE_KEY, PROMPT_KEY):
        return True
    if key.startswith(IMAGE_PREFIX):
        return key[len(IMAGE_PREFIX):] in CAMERAS
    if key.startswith(TACTILE_PREFIX):
        return key[len(TACTILE_PREFIX):] in contract.tactile_sides
    return False


def parse_metadata(metadata, embodiment_id):
    """校验镜像连接后发来的第一帧 metadata；``embodiment_id`` 是平台注入的 ``VTLA_EMBODIMENT``。

    任何不合格都是 ``policy_fault``、作业级：metadata 有问题的镜像一集也不跑。
    """
    if not isinstance(metadata, dict) or not all(isinstance(key, str) for key in metadata):
        raise _job_fault("policy_metadata_not_mapping")
    try:
        json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError):
        raise _job_fault("policy_metadata_not_json") from None
    missing, unknown = REQUIRED_FIELDS - set(metadata), set(metadata) - REQUIRED_FIELDS - OPTIONAL_FIELDS
    if missing:
        raise _job_fault("policy_metadata_missing_field", sorted(missing))
    if unknown:
        raise _job_fault("policy_metadata_unknown_field", sorted(unknown))
    if metadata["schema"] != SCHEMA:
        raise _job_fault("policy_metadata_schema_unsupported", metadata["schema"])
    if metadata["embodiment"] != embodiment_id:
        raise _job_fault("policy_embodiment_mismatch", metadata["embodiment"])
    try:
        contract = load(embodiment_id)
    except ValueError as error:
        raise platform_fault("platform_embodiment_unavailable", error) from None

    keys = metadata["observation_keys"]
    if (not isinstance(keys, list) or not keys or len(set(keys)) != len(keys)
            or not all(isinstance(key, str) and _observation_key(key, contract) for key in keys)):
        raise _job_fault("policy_observation_keys_invalid")
    if metadata["image_layout"] not in ("HWC", "CHW"):
        raise _job_fault("policy_image_layout_invalid")
    horizon = metadata["action_horizon"]
    if type(horizon) is not int or not 1 <= horizon <= MAX_ACTION_HORIZON:
        raise _job_fault("policy_action_horizon_invalid")
    name = metadata["model_name"]
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_MODEL_NAME:
        raise _job_fault("policy_model_name_invalid")
    for field in ("model_version", "paper_url", "code_url"):
        if field in metadata and not isinstance(metadata[field], str):
            raise _job_fault("policy_metadata_field_invalid", field)

    size = metadata.get("image_size")
    if size is not None:
        if (not isinstance(size, list) or len(size) != 2 or not all(type(n) is int for n in size)
                or not MIN_IMAGE_SIDE <= size[0] <= NATIVE_SIZE[0]
                or not MIN_IMAGE_SIDE <= size[1] <= NATIVE_SIZE[1]):
            raise _job_fault("policy_image_size_invalid")
        size = (size[0], size[1])
    resize = metadata.get("image_resize", "stretch")
    if resize not in RESIZE_MODES or ("image_resize" in metadata and size is None):
        raise _job_fault("policy_image_resize_invalid")

    return PolicySpec(
        embodiment=contract, observation_keys=tuple(keys),
        cameras=tuple(key[len(IMAGE_PREFIX):] for key in keys if key.startswith(IMAGE_PREFIX)),
        tactile_sides=tuple(key[len(TACTILE_PREFIX):] for key in keys if key.startswith(TACTILE_PREFIX)),
        image_layout=metadata["image_layout"], action_horizon=horizon, image_size=size,
        image_resize=resize, model_name=name,
    )


def check_blind_cameras(spec, blind_cameras):
    """盲任务只允许 ``contract.blind_cameras`` 里的相机；要了其他相机就在提交时拒绝。"""
    if blind_cameras is None:
        return
    extra = [name for name in spec.cameras if name not in blind_cameras]
    if extra:
        raise _job_fault("blind_view_leak", extra)


@cache
def _area_matrix(source, target):
    """一维面积重采样矩阵 ``(target, source)``：每个输出像素取它覆盖的源像素区间的加权平均。

    与 OpenCV ``INTER_AREA`` 缩小的定义相同：输出像素 ``i`` 覆盖源坐标 ``[i·s, (i+1)·s)``，
    ``s = source / target``，权重是每个源像素落在该区间内的长度除以 ``s``。
    """
    scale = source / target
    edges = np.arange(target + 1) * scale
    pixels = np.arange(source)
    overlap = (np.minimum(edges[1:, None], pixels[None, :] + 1)
               - np.maximum(edges[:-1, None], pixels[None, :]))
    matrix = np.clip(overlap, 0.0, None) / scale
    matrix.setflags(write=False)
    return matrix


def area_resize(image, height, width):
    """uint8 HWC 图像按面积加权缩小到 ``(height, width)``，四舍五入回 uint8。只允许缩小。"""
    source_h, source_w = image.shape[:2]
    if not (0 < height <= source_h and 0 < width <= source_w):
        raise ValueError("area_resize_upscale_not_supported")
    if (height, width) == (source_h, source_w):
        return image.copy()
    rows, cols = _area_matrix(source_h, height), _area_matrix(source_w, width)
    out = np.einsum("ij,jkc,lk->ilc", rows, image.astype(np.float64), cols, optimize=True)
    # 半数向上取整，与 OpenCV 整数倍缩小的 (sum + area/2) / area 一致；rint 的半数取偶会差 1。
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)


def resize_image(image, size, mode):
    """平台统一缩放：``stretch`` 直接缩放到 ``size``；``letterbox`` 等比缩小后居中补黑边。"""
    if size is None:
        return image
    height, width = size
    if mode == "stretch":
        return area_resize(image, height, width)
    scale = min(height / image.shape[0], width / image.shape[1])
    inner_h = min(height, max(1, round(image.shape[0] * scale)))
    inner_w = min(width, max(1, round(image.shape[1] * scale)))
    canvas = np.zeros((height, width, image.shape[2]), dtype=np.uint8)
    top, left = (height - inner_h) // 2, (width - inner_w) // 2
    canvas[top:top + inner_h, left:left + inner_w] = area_resize(image, inner_h, inner_w)
    return canvas


def build_observation(spec, *, state, images, tactile, prompt, episode_id, step):
    """按 metadata 声明组装一帧观测，外加 ``vtla.*`` 保留键；不声明的观测一概不发。

    输入来自平台自己的 rollout，形状不对是平台的错（``platform_fault``），不算到模型头上。
    """
    contract = spec.embodiment
    state = np.asarray(state)
    if state.shape != (contract.dims,) or not np.isfinite(state).all():
        raise platform_fault("platform_state_invalid")
    if not isinstance(episode_id, str) or not episode_id or type(step) is not int or step < 0:
        raise platform_fault("platform_episode_clock_invalid")
    observation = {}
    for key in spec.observation_keys:
        if key == STATE_KEY:
            observation[key] = state.astype(np.float32)
        elif key == PROMPT_KEY:
            if not isinstance(prompt, str) or not prompt:
                raise platform_fault("platform_prompt_missing")
            observation[key] = prompt
        elif key.startswith(IMAGE_PREFIX):
            name = key[len(IMAGE_PREFIX):]
            image = images.get(name)
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.shape != (*NATIVE_SIZE, 3)):
                raise platform_fault("platform_image_invalid", name)
            image = resize_image(image, spec.image_size, spec.image_resize)
            observation[key] = np.ascontiguousarray(image.transpose(2, 0, 1)) if spec.image_layout == "CHW" else image
        else:
            side = key[len(TACTILE_PREFIX):]
            matrix = tactile.get(side)
            if (not isinstance(matrix, np.ndarray) or matrix.dtype != np.uint8
                    or matrix.shape != contract.tactile_shapes[side]):
                raise platform_fault("platform_tactile_invalid", side)
            observation[key] = matrix
    observation[EPISODE_KEY] = episode_id
    observation[STEP_KEY] = step
    return observation


def _contains_non_numeric(value) -> bool:
    if isinstance(value, (np.ndarray, np.generic)):
        return value.dtype.kind not in ("f", "i", "u") or value.dtype.hasobject
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_non_numeric(item) for item in value)
    return True


def parse_actions(result, spec):
    """校验一次推理的返回，给出本次要执行的前 ``action_horizon`` 行和可选的 ``info``。

    动作或 ``info`` 不合格都是 ``policy_fault``、当集计失败。
    """
    if not isinstance(result, dict) or "actions" not in result:
        raise policy_fault("policy_response_invalid")
    unknown = set(result) - {"actions", "info"} - SERVER_TIMING_KEYS
    if unknown:
        raise policy_fault("policy_response_unknown_field", sorted(map(str, unknown)))
    if _contains_non_numeric(result["actions"]):
        raise policy_fault("policy_action_not_numeric")
    try:
        raw_actions = np.asarray(result["actions"])
    except (TypeError, ValueError):
        raise policy_fault("policy_action_not_numeric") from None
    if raw_actions.dtype.kind not in ("f", "i", "u") or raw_actions.dtype.hasobject:
        raise policy_fault("policy_action_not_numeric")
    actions = np.asarray(raw_actions, dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[None, :]
    dims = spec.embodiment.dims
    if actions.ndim != 2 or actions.shape[1] != dims:
        raise policy_fault("policy_action_shape_invalid", list(np.shape(result["actions"])))
    if len(actions) < spec.action_horizon:
        raise policy_fault("policy_action_horizon_short", len(actions))
    if not np.isfinite(actions).all():
        raise policy_fault("policy_action_not_finite")
    info = result.get("info")
    if info is not None:
        try:
            encoded = json.dumps(info, allow_nan=False).encode()
        except (TypeError, ValueError):
            raise policy_fault("policy_info_invalid") from None
        if not isinstance(info, dict) or len(encoded) > MAX_INFO_BYTES:
            raise policy_fault("policy_info_invalid")
    return actions[:spec.action_horizon].copy(), info


def latency_summary(seconds):
    """逐次推理时延（秒）→ 报告里的 p50 / p95 / max（毫秒）；没有样本时为 None。"""
    values = np.asarray([value for value in seconds if math.isfinite(value)], dtype=float)
    if not values.size:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {"count": int(values.size), "p50_ms": round(float(p50) * 1000, 3),
            "p95_ms": round(float(p95) * 1000, 3), "max_ms": round(float(values.max()) * 1000, 3)}
