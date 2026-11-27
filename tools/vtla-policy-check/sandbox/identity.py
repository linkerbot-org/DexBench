"""E5 registry manifest digest 门；本地 config Id 仅在显式离线模式使用。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from vtla_policy_check.protocol import JOB, policy_fault

SCHEMA = "evolabs.vtla.submission-manifest.v1"
IDENTITY_FIELDS = ("image_digest", "contract_version", "suite_version", "judge_hash")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
REGISTRY = "registry"
LOCAL_CONFIG_ID = "local-config-id"


def _invalid(detail):
    return policy_fault("sandbox_submission_manifest_invalid", detail, scope=JOB)


def _mismatch(expected, actual):
    detail = json.dumps({"expected": expected, "actual": actual}, separators=(",", ":"))
    return policy_fault("sandbox_image_digest_mismatch", detail, scope=JOB)


def load_manifest(path):
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise _invalid(type(error).__name__) from None
    if not isinstance(document, dict):
        raise _invalid("manifest_not_mapping")
    return document


def validate_manifest(manifest, contract_id):
    if manifest.get("schema") != SCHEMA:
        raise _invalid("schema")
    identity = {}
    for key in IDENTITY_FIELDS:
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            raise _invalid(key)
        identity[key] = value
    if not DIGEST.fullmatch(identity["image_digest"]):
        raise _invalid("image_digest")
    if identity["contract_version"] != contract_id:
        raise policy_fault("sandbox_contract_mismatch", contract_id, scope=JOB)
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False)
    computed = hashlib.sha256(canonical.encode()).hexdigest()
    if manifest.get("submission_identity") != computed:
        raise policy_fault("sandbox_submission_identity_mismatch", computed, scope=JOB)
    return {"image_digest": identity["image_digest"], "submission_identity": computed}


def registry_reference(reference):
    if not isinstance(reference, str) or "@" not in reference:
        raise policy_fault("sandbox_registry_reference_required", scope=JOB)
    repository, digest = reference.rsplit("@", 1)
    # registry 端口可以有冒号；最后路径段的冒号则是 tag，禁止 tag@digest 混淆身份。
    if (not repository or any(char.isspace() for char in repository)
            or ":" in repository.rsplit("/", 1)[-1] or not DIGEST.fullmatch(digest)):
        raise policy_fault("sandbox_registry_reference_required", reference, scope=JOB)
    return repository, digest


def verify_registry_reference(manifest, contract_id, reference):
    expected = validate_manifest(manifest, contract_id)
    _repository, actual = registry_reference(reference)
    if actual != expected["image_digest"]:
        raise _mismatch(expected["image_digest"], actual)
    return {**expected, "digest_mode": REGISTRY, "image_reference": reference,
            "offline_only": False}


def confirm_repo_digest(identity, repo_digests):
    if not isinstance(repo_digests, list):
        raise _mismatch(identity["image_digest"], repo_digests)
    matches = [value for value in repo_digests
               if isinstance(value, str) and value.endswith("@" + identity["image_digest"])]
    if not matches:
        raise _mismatch(identity["image_digest"], repo_digests)
    return {**identity, "matched_repo_digest": matches[0]}


def verify_local_config_id(manifest, contract_id, reference, actual_digest):
    if "@" in reference:
        raise policy_fault("sandbox_local_mode_registry_reference", reference, scope=JOB)
    expected = validate_manifest(manifest, contract_id)
    if actual_digest != expected["image_digest"]:
        raise _mismatch(expected["image_digest"], actual_digest)
    return {**expected, "digest_mode": LOCAL_CONFIG_ID, "image_reference": actual_digest,
            "config_id": actual_digest, "offline_only": True}
