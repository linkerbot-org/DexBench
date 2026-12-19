#!/usr/bin/env python3
"""VTLA-Bench / Luban Arena Agent API adapter starter (evolabs.vtla.policy.v1).

Features:
- Supports 4-way concurrent evaluation, isolating session context by vtla.episode_id
- Async OpenAI-compatible VLM / Agent HTTP(S) client (httpx.AsyncClient, non-blocking)
- Compresses RGB views to JPEG base64 and summarizes bilateral tactile grids per finger
- Multi-embodiment support across L20 & O6 (bimanual / single-hand)
- Smooth linear trajectory chunk interpolation + safe hold-current-joints fallback on transient API errors
"""
from __future__ import annotations

import asyncio
import base64
import functools
import io
import json
import os
from typing import Any

import httpx
import msgpack
import numpy as np
from PIL import Image
import websockets


def _pack_array(obj: Any):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: Any):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
EMBODIMENT_DOFS = {
    "ar508_l20_bimanual.v1": 46,
    "ar508_l20_bimanual_syn6.v1": 26,
    "ar508_o6_bimanual.v1": 26,
    "ar508_l20_right.v1": 23,
    "ar508_l20_right_syn6.v1": 13,
    "ar508_o6_right.v1": 13,
}


def encode_jpeg_b64(img_hwc: np.ndarray, quality: int = 80) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img_hwc, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def summarize_tactile(tactile_grid: np.ndarray | None) -> dict[str, dict[str, float]]:
    if tactile_grid is None:
        return {}
    arr = np.asarray(tactile_grid, dtype=np.float32)
    return {
        name: {
            "mean": round(float(arr[i].mean()), 2),
            "max": round(float(arr[i].max()), 1),
            "active_taxels": int((arr[i] > 5).sum()),
        }
        for i, name in enumerate(FINGER_NAMES[: arr.shape[0]])
    }


def interpolate_chunk(q_cur: np.ndarray, q_target: np.ndarray, horizon: int) -> np.ndarray:
    """Smoothly interpolate from current joints to target joints over `horizon` steps."""
    alphas = np.linspace(1.0 / horizon, 1.0, horizon, dtype=np.float64)[:, None]
    chunk = (1.0 - alphas) * q_cur[None, :] + alphas * q_target[None, :]
    return np.asarray(chunk, dtype=np.float64)


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract top-level JSON objects using JSONDecoder.raw_decode (handles prose & code fences)."""
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    while idx < len(text):
        start = text.find("{", idx)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        idx = end
    return found


class RemoteAgentPolicy:
    def __init__(self) -> None:
        self.embodiment = os.environ.get("VTLA_EMBODIMENT", "ar508_l20_bimanual.v1").strip()
        if self.embodiment not in EMBODIMENT_DOFS:
            raise ValueError(f"Unsupported VTLA_EMBODIMENT: {self.embodiment}")
        self.dof = EMBODIMENT_DOFS[self.embodiment]
        self.is_bimanual = "bimanual" in self.embodiment

        self.api_base = os.environ.get("AGENT_API_BASE", "https://your-agent-gateway.example.com/v1").rstrip("/")
        self.api_key = os.environ.get("AGENT_API_KEY", "")
        self.model = os.environ.get("AGENT_MODEL", "your-agent-model")
        self.action_horizon = int(os.environ.get("ACTION_HORIZON", "30"))
        self.network_mode = os.environ.get("VTLA_NETWORK_MODE", "internet").strip().lower()
        raw_timeout = float(os.environ.get("AGENT_HTTP_TIMEOUT_S", "35"))
        self.http_timeout_s = min(raw_timeout, 8.0) if self.network_mode == "offline" else raw_timeout
        self.max_retries = int(os.environ.get("AGENT_MAX_RETRIES", "2"))

        obs_keys = [
            "observation.state",
            "prompt",
            "observation.images.head_left",
            "observation.images.wrist_right",
            "observation.tactile.right",
        ]
        if self.is_bimanual:
            obs_keys.insert(3, "observation.images.wrist_left")
            obs_keys.insert(5, "observation.tactile.left")

        # First-frame metadata bytes MUST remain identical across all episode connections.
        self.metadata = {
            "schema": "evolabs.vtla.policy.v1",
            "embodiment": self.embodiment,
            "observation_keys": obs_keys,
            "image_layout": "HWC",
            "image_size": [384, 384],
            "image_resize": "letterbox",
            "action_horizon": self.action_horizon,
            "model_name": os.environ.get("MODEL_NAME", "my-vtla-agent-api"),
            "model_version": os.environ.get("MODEL_VERSION", "0.1.0"),
        }
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.http_timeout_s, connect=min(10.0, self.http_timeout_s)),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            trust_env=os.environ.get("AGENT_TRUST_ENV", "0") == "1",
        )
        self.sessions: dict[str, dict[str, Any]] = {}

    def reset_episode(self, episode_id: str) -> None:
        self.sessions[episode_id] = {"history": []}
        if len(self.sessions) > 64:
            oldest = next(iter(self.sessions))
            if oldest != episode_id:
                self.sessions.pop(oldest, None)

    async def _call_agent_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.api_base}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self.client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as exc:
                last_err = exc
                if 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                    break
                if attempt < self.max_retries:
                    await asyncio.sleep(1.0 * (attempt + 1))
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"agent_api_failed: {last_err}")

    def _parse_action(self, content: Any, q_cur: np.ndarray) -> np.ndarray:
        """Parse {"target_joints": [D floats]} or {"actions": [[D floats], ...]} from Agent JSON output."""
        if isinstance(content, list):
            text = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        else:
            text = str(content or "")
        candidates = _extract_json_objects(text)
        if not candidates:
            raise ValueError("no_json_in_agent_response")
        for data in reversed(candidates):
            try:
                if "actions" in data:
                    arr = np.asarray(data["actions"], dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[1] == self.dof and arr.shape[0] > 0 and np.isfinite(arr).all():
                        if arr.shape[0] >= self.action_horizon:
                            return arr[: self.action_horizon]
                        pad = np.repeat(arr[-1:], self.action_horizon - arr.shape[0], axis=0)
                        return np.concatenate([arr, pad], axis=0)
                if "target_joints" in data:
                    q_tgt = np.asarray(data["target_joints"], dtype=np.float64).reshape(self.dof)
                    if np.isfinite(q_tgt).all():
                        return interpolate_chunk(q_cur, q_tgt, self.action_horizon)
            except (TypeError, ValueError):
                continue
        raise ValueError("invalid_action_shape")

    async def predict(self, obs: dict[str, Any]) -> np.ndarray:
        ep_id = str(obs.get("vtla.episode_id") or "default")
        step = int(obs.get("vtla.step", 0))
        if step == 0 or ep_id not in self.sessions:
            self.reset_episode(ep_id)

        q_cur = np.asarray(obs["observation.state"], dtype=np.float64).reshape(self.dof)
        prompt = str(obs.get("prompt") or "")

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "episode_id": ep_id,
                        "step": step,
                        "embodiment": self.embodiment,
                        "dof": self.dof,
                        "task": prompt,
                        "action_horizon": self.action_horizon,
                        "current_joints_rad": [round(float(x), 4) for x in q_cur],
                        "tactile_left": summarize_tactile(obs.get("observation.tactile.left")),
                        "tactile_right": summarize_tactile(obs.get("observation.tactile.right")),
                    },
                    ensure_ascii=False,
                ),
            }
        ]
        for cam in ("head_left", "wrist_left", "wrist_right"):
            key = f"observation.images.{cam}"
            if key in obs:
                b64 = encode_jpeg_b64(obs[key], quality=80)
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are a dexterous robot controller for {self.embodiment} ({self.dof}-DoF). "
                        f'Return strict JSON only: {{"target_joints": [{self.dof} floats in radians]}} '
                        f'or {{"actions": [[{self.dof} floats], ...]}}.'
                    ),
                },
                {"role": "user", "content": user_content},
            ],
        }

        try:
            resp = await self._call_agent_api(payload)
            content = resp["choices"][0]["message"]["content"]
            return self._parse_action(content, q_cur)
        except Exception as exc:
            print(f"[AgentPolicy] step={step} ep={ep_id} fallback hold: {exc}", flush=True)
            return np.repeat(q_cur[None, :], self.action_horizon, axis=0)


async def main() -> None:
    port = int(os.environ.get("VTLA_PORT", "8000"))
    policy = RemoteAgentPolicy()
    metadata_bytes = packb(policy.metadata)
    print(
        f"[AgentPolicy] Listening on ws://0.0.0.0:{port} "
        f"(embodiment={policy.embodiment}, dof={policy.dof}, network={policy.network_mode})",
        flush=True,
    )

    async def handler(ws):
        await ws.send(metadata_bytes)
        async for raw in ws:
            obs = unpackb(raw)
            actions = await policy.predict(obs)
            await ws.send(packb({"actions": actions}))

    async with websockets.serve(handler, "0.0.0.0", port, compression=None, max_size=64 * 1024 * 1024):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
