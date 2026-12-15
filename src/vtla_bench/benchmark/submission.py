"""evaluation_job 生成的提交身份投影：只读校验，不登记、不回写。"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

SUBMISSION_SCHEMA = "evolabs.vtla.submission-manifest.v1"
SUBMISSION_FIELDS = ("image_digest", "contract_version", "suite_version", "judge_hash")


class SubmissionError(ValueError):
    """平台身份投影缺失、损坏或与录制证据不一致。"""


def load_submission_manifest(path: pathlib.Path | str) -> dict[str, Any]:
    path = pathlib.Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema",
        *SUBMISSION_FIELDS,
        "submission_identity",
        "request_sha256",
        "episode_key",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise SubmissionError(f"submission_manifest_invalid:{path}")
    if payload.get("schema") != SUBMISSION_SCHEMA:
        raise SubmissionError(f"submission_manifest_schema:{path}")
    identity = {}
    for key in SUBMISSION_FIELDS:
        value = payload.get(key)
        if not isinstance(value, str) or not value:
            raise SubmissionError(f"submission_identity_field_invalid:{path}:{key}")
        identity[key] = value
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if payload.get("submission_identity") != expected:
        raise SubmissionError(f"submission_identity_mismatch:{path}")
    return payload


def find_submission_manifest(
    episode_dir: pathlib.Path | str, explicit: pathlib.Path | str | None = None
) -> pathlib.Path | None:
    """从 episode 邻近目录找平台投影；显式路径优先，不扫描整棵文件树。"""

    if explicit is not None:
        return pathlib.Path(explicit)
    directory = pathlib.Path(episode_dir)
    for base in (directory, *list(directory.parents)[:3]):
        candidate = base / "submission.json"
        if candidate.is_file():
            return candidate
    return None


def require_suite_version(meta: dict[str, Any], manifest: dict[str, Any]) -> None:
    """周版本必须逐字一致；缺失或 null 也不能由 task spec 兜底。"""

    if meta.get("suite_version") != manifest["suite_version"]:
        raise SubmissionError(f"suite_version_mismatch:{meta.get('episode_uuid', 'unknown')}")
