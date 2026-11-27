from __future__ import annotations

import hashlib
import json

import pytest

from sandbox.identity import (
    confirm_repo_digest,
    registry_reference,
    validate_manifest,
    verify_local_config_id,
    verify_registry_reference,
)
from vtla_policy_check.protocol import ProtocolFault

DIGEST = "sha256:" + "a" * 64
REFERENCE = "127.0.0.1:5000/vtla/e2@" + DIGEST


def manifest():
    identity = {
        "image_digest": DIGEST,
        "contract_version": "ar508_o6_right.v1",
        "suite_version": "local@sandbox",
        "judge_hash": "b" * 64,
    }
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False)
    return {"schema": "evolabs.vtla.submission-manifest.v1", **identity,
            "submission_identity": hashlib.sha256(canonical.encode()).hexdigest()}


def test_local_config_mode_is_explicit_and_binds_config_id():
    expected = verify_local_config_id(manifest(), "ar508_o6_right.v1", "local:image", DIGEST)
    assert expected["digest_mode"] == "local-config-id"
    assert expected["offline_only"] is True
    assert expected["image_reference"] == DIGEST


def test_registry_mode_binds_reference_and_repo_digest():
    expected = verify_registry_reference(manifest(), "ar508_o6_right.v1", REFERENCE)
    assert expected["digest_mode"] == "registry"
    assert expected["offline_only"] is False
    confirmed = confirm_repo_digest(expected, [REFERENCE])
    assert confirmed["matched_repo_digest"] == REFERENCE


def test_local_config_digest_mismatch_is_stable_and_fail_closed():
    with pytest.raises(ProtocolFault) as caught:
        verify_local_config_id(manifest(), "ar508_o6_right.v1", "local:image",
                               "sha256:" + "c" * 64)
    assert caught.value.reason == "sandbox_image_digest_mismatch"
    assert caught.value.scope == "job"


def test_registry_reference_and_repo_digest_mismatches_are_rejected():
    with pytest.raises(ProtocolFault) as caught:
        verify_registry_reference(manifest(), "ar508_o6_right.v1",
                                  "registry.local/vtla@sha256:" + "c" * 64)
    assert caught.value.reason == "sandbox_image_digest_mismatch"
    expected = verify_registry_reference(manifest(), "ar508_o6_right.v1", REFERENCE)
    with pytest.raises(ProtocolFault) as caught:
        confirm_repo_digest(expected, ["registry.local/other@sha256:" + "c" * 64])
    assert caught.value.reason == "sandbox_image_digest_mismatch"


def test_default_registry_rejects_local_tag_and_tagged_digest_reference():
    with pytest.raises(ProtocolFault) as caught:
        registry_reference("local:image")
    assert caught.value.reason == "sandbox_registry_reference_required"
    with pytest.raises(ProtocolFault) as caught:
        registry_reference("registry.local/vtla:tag@" + DIGEST)
    assert caught.value.reason == "sandbox_registry_reference_required"


def test_local_mode_rejects_registry_reference_instead_of_silent_fallback():
    with pytest.raises(ProtocolFault) as caught:
        verify_local_config_id(manifest(), "ar508_o6_right.v1", REFERENCE, DIGEST)
    assert caught.value.reason == "sandbox_local_mode_registry_reference"


def test_submission_identity_is_recomputed_not_trusted():
    document = manifest()
    document["submission_identity"] = "0" * 64
    with pytest.raises(ProtocolFault) as caught:
        validate_manifest(document, "ar508_o6_right.v1")
    assert caught.value.reason == "sandbox_submission_identity_mismatch"


def test_contract_and_digest_format_are_validated():
    document = manifest()
    with pytest.raises(ProtocolFault) as caught:
        validate_manifest(document, "ar508_l20_right.v1")
    assert caught.value.reason == "sandbox_contract_mismatch"
    document["image_digest"] = "vtla-base-lerobot:random-cpu"
    with pytest.raises(ProtocolFault) as caught:
        validate_manifest(document, "ar508_o6_right.v1")
    assert caught.value.reason == "sandbox_submission_manifest_invalid"
