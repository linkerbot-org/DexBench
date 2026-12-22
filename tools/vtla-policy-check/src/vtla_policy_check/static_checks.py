"""不占 GPU 的 OCI/Docker 镜像静态检查。"""

from __future__ import annotations

from collections.abc import Sequence
import math

from .limits import MAX_IMAGE_BYTES
from .protocol import JOB, ProtocolFault

LABEL_PREFIX = "org.evolabs.vtla."


def _static_fault(reason, detail=None):
    return ProtocolFault("policy_fault", JOB, reason, detail)


def _gpu_count(labels):
    raw = labels.get(LABEL_PREFIX + "gpu-count", "1")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise _static_fault("image_gpu_count_invalid", raw) from None
    if str(raw).strip() != str(value) or value < 0:
        raise _static_fault("image_gpu_count_invalid", raw)
    return value


def _gpu_memory(labels):
    raw = labels.get(LABEL_PREFIX + "gpu-memory-gb")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise _static_fault("image_gpu_memory_invalid", raw) from None
    if not math.isfinite(value) or value <= 0:
        raise _static_fault("image_gpu_memory_invalid", raw)
    return value


def _network_mode(labels):
    raw = labels.get(LABEL_PREFIX + "network")
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val not in ("offline", "internet"):
        raise _static_fault("image_network_label_invalid", raw)
    return val


_ADAPTATION_ALIASES = {
    "zero-shot": "zero-shot",
    "zeroshot": "zero-shot",
    "finetuned": "finetuned",
    "fine-tuned": "finetuned",
    "in-domain": "finetuned",
    "rl": "rl",
    "rl-adapted": "rl",
    "rl-trained": "rl",
}


def _adaptation(labels):
    raw = labels.get(LABEL_PREFIX + "adaptation")
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val not in _ADAPTATION_ALIASES:
        raise _static_fault("image_adaptation_label_invalid", raw)
    return _ADAPTATION_ALIASES[val]


def validate_image(document, contract_id: str | Sequence[str]):
    """校验 ``docker image inspect`` 的单条 JSON；输入不可信，缺字段一律 fail closed。"""
    try:
        config = document["Config"]
        labels = config.get("Labels") or {}
        architecture, os_name = document["Architecture"], document["Os"]
        size = document["Size"]
        user = config.get("User") or ""
        entrypoint, cmd = config.get("Entrypoint"), config.get("Cmd")
    except (KeyError, TypeError, AttributeError) as error:
        raise _static_fault("image_inspect_invalid", str(error)) from None
    if (architecture, os_name) != ("amd64", "linux"):
        raise _static_fault("image_platform_invalid", f"{os_name}/{architecture}")
    if type(size) is not int or size < 0:
        raise _static_fault("image_inspect_invalid", "Size")
    if size > MAX_IMAGE_BYTES:
        raise _static_fault("image_too_large", size)
    if not isinstance(labels, dict):
        raise _static_fault("image_inspect_invalid", "Labels")
    if labels.get(LABEL_PREFIX + "protocol") != "1":
        raise _static_fault("image_protocol_label_missing")
    allowed_contracts = (
        (contract_id,) if isinstance(contract_id, str) else tuple(contract_id)
    )
    embodiment = labels.get(LABEL_PREFIX + "embodiment")
    if embodiment not in allowed_contracts:
        raise _static_fault("image_embodiment_mismatch", embodiment)
    if user in ("", "0", "root", "0:0", "root:root"):
        raise _static_fault("image_user_required", user)
    if not entrypoint and not cmd:
        raise _static_fault("image_entrypoint_required")
    gpu_count, gpu_memory = _gpu_count(labels), _gpu_memory(labels)
    network_mode = _network_mode(labels)
    adaptation = _adaptation(labels)
    return {
        "image_id": document.get("Id"),
        "repo_digests": document.get("RepoDigests") or [],
        "size_bytes": size,
        "user": user,
        "embodiment": embodiment,
        "gpu_count": gpu_count,
        "gpu_memory_gb": gpu_memory,
        "network_mode": network_mode,
        "adaptation": adaptation,
    }


def validate_image_list(documents, contract_id):
    if not isinstance(documents, list) or len(documents) != 1:
        raise _static_fault("image_inspect_invalid", "expected one image")
    return validate_image(documents[0], contract_id)


__all__ = ["validate_image", "validate_image_list"]
