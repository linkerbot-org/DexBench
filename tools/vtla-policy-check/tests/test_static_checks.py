from __future__ import annotations

import copy

import pytest

from vtla_policy_check.limits import MAX_IMAGE_BYTES
from vtla_policy_check.protocol import ProtocolFault
from vtla_policy_check.static_checks import validate_image

RIGHT = "ar508_o6_right.v1"


def image_document():
    return {
        "Id": "sha256:" + "a" * 64,
        "RepoDigests": [],
        "Architecture": "amd64",
        "Os": "linux",
        "Size": 1024,
        "Config": {
            "User": "65532:65532",
            "Entrypoint": ["python", "-m", "policy"],
            "Cmd": None,
            "Labels": {
                "org.evolabs.vtla.protocol": "1",
                "org.evolabs.vtla.embodiment": RIGHT,
                "org.evolabs.vtla.gpu-count": "0",
            },
        },
    }


def test_valid_cpu_image():
    result = validate_image(image_document(), RIGHT)
    assert result["gpu_count"] == 0 and result["user"] == "65532:65532"
    assert result["image_id"].startswith("sha256:")


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("Architecture",), "arm64", "image_platform_invalid"),
    (("Size",), MAX_IMAGE_BYTES + 1, "image_too_large"),
    (("Config", "Labels", "org.evolabs.vtla.protocol"), None, "image_protocol_label_missing"),
    (("Config", "Labels", "org.evolabs.vtla.embodiment"), "ar508_l20_right.v1",
     "image_embodiment_mismatch"),
    (("Config", "User"), "root", "image_user_required"),
    (("Config", "Entrypoint"), None, "image_entrypoint_required"),
    (("Config", "Labels", "org.evolabs.vtla.gpu-count"), "-1", "image_gpu_count_invalid"),
    (("Config", "Labels", "org.evolabs.vtla.gpu-memory-gb"), "nan", "image_gpu_memory_invalid"),
    (("Config", "Labels", "org.evolabs.vtla.network"), "vpn", "image_network_label_invalid"),
    (("Config", "Labels", "org.evolabs.vtla.adaptation"), "prompted", "image_adaptation_label_invalid"),
])
def test_static_reason_codes(path, value, reason):
    document = copy.deepcopy(image_document())
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ProtocolFault) as caught:
        validate_image(document, RIGHT)
    assert caught.value.reason == reason
    assert (caught.value.category, caught.value.scope) == ("policy_fault", "job")


def test_default_gpu_count_is_one():
    document = image_document()
    del document["Config"]["Labels"]["org.evolabs.vtla.gpu-count"]
    assert validate_image(document, RIGHT)["gpu_count"] == 1


@pytest.mark.parametrize(("raw", "expected"), [
    (None, None),
    ("offline", "offline"),
    ("INTERNET", "internet"),
])
def test_network_label_modes(raw, expected):
    document = image_document()
    if raw is not None:
        document["Config"]["Labels"]["org.evolabs.vtla.network"] = raw
    assert validate_image(document, RIGHT)["network_mode"] == expected


@pytest.mark.parametrize(("raw", "expected"), [
    (None, None),
    ("zero-shot", "zero-shot"),
    ("ZeroShot", "zero-shot"),
    ("finetuned", "finetuned"),
    ("fine-tuned", "finetuned"),
    ("in-domain", "finetuned"),
    ("RL", "rl"),
    ("rl-adapted", "rl"),
    ("rl-trained", "rl"),
])
def test_adaptation_label_values(raw, expected):
    document = image_document()
    if raw is not None:
        document["Config"]["Labels"]["org.evolabs.vtla.adaptation"] = raw
    assert validate_image(document, RIGHT)["adaptation"] == expected


def test_multi_contract_embodiment_allowlist():
    document = image_document()
    document["Config"]["Labels"]["org.evolabs.vtla.embodiment"] = "ar508_o6_bimanual.v1"
    res = validate_image(
        document, ("ar508_l20_bimanual.v1", "ar508_o6_bimanual.v1")
    )
    assert res["embodiment"] == "ar508_o6_bimanual.v1"
