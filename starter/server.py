#!/usr/bin/env python3
"""Minimal starter server for VTLA-Bench / Luban Arena (evolabs.vtla.policy.v1).

Protocol summary:
  - Transport: WebSocket on 0.0.0.0:${VTLA_PORT:-8000} (compression=None, max_size=64 MiB)
  - Framing:   openPI msgpack_numpy binary messages
  - Handshake: Server immediately sends one binary msgpack `metadata` frame on every connect.
  - Inference: Client sends observation dict; server returns {"actions": np.ndarray (H, D) float64}.
  - Sandbox:   Runs offline (--network none), read-only rootfs (/tmp writable), non-root UID 65532.

Replace `StarterPolicy.predict()` with your model inference.
"""
from __future__ import annotations

import asyncio
import functools
import os

import msgpack
import numpy as np
import websockets


def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)


EMBODIMENT_SPECS: dict[str, tuple[int, tuple[str, ...]]] = {
    "ar508_l20_bimanual.v1": (46, ("left", "right")),
    "ar508_l20_bimanual_syn6.v1": (26, ("left", "right")),
    "ar508_l20_right.v1": (23, ("right",)),
    "ar508_l20_right_syn6.v1": (13, ("right",)),
    "ar508_o6_bimanual.v1": (26, ("left", "right")),
    "ar508_o6_right.v1": (13, ("right",)),
}


class StarterPolicy:
    """Example policy that holds the current joint posture across all VTLA-Bench embodiments."""

    def __init__(self, embodiment: str = "ar508_l20_bimanual.v1", action_horizon: int = 10) -> None:
        if embodiment not in EMBODIMENT_SPECS:
            raise ValueError(f"Unsupported embodiment {embodiment!r}; expected one of {sorted(EMBODIMENT_SPECS)}")
        self.embodiment = embodiment
        self.dof, tactile_sides = EMBODIMENT_SPECS[embodiment]
        self.action_horizon = action_horizon
        obs_keys = ["observation.state", "prompt", "observation.images.head_left"]
        if "left" in tactile_sides:
            obs_keys.append("observation.images.wrist_left")
        obs_keys.append("observation.images.wrist_right")
        obs_keys.extend(f"observation.tactile.{side}" for side in tactile_sides)
        self.metadata = {
            "schema": "evolabs.vtla.policy.v1",
            "embodiment": self.embodiment,
            "observation_keys": obs_keys,
            "image_layout": "HWC",
            "image_size": [384, 384],
            "image_resize": "letterbox",
            "action_horizon": self.action_horizon,
            "model_name": os.environ.get("MODEL_NAME", "vtla-starter-policy"),
            "model_version": os.environ.get("MODEL_VERSION", "0.1.0"),
        }

    def reset(self, episode_id: str | None) -> None:
        pass

    def predict(self, obs: dict) -> np.ndarray:
        state = np.asarray(obs["observation.state"], dtype=np.float64).reshape(self.dof)
        return np.repeat(state[None, :], self.action_horizon, axis=0)


def build_ws_handler(policy: StarterPolicy):
    metadata_bytes = packb(policy.metadata)

    async def handler(ws):
        await ws.send(metadata_bytes)
        cur_ep = None
        async for raw in ws:
            obs = unpackb(raw)
            ep_id = obs.get("vtla.episode_id")
            if ep_id != cur_ep or obs.get("vtla.step", 0) == 0:
                policy.reset(ep_id)
                cur_ep = ep_id
            await ws.send(packb({"actions": policy.predict(obs)}))

    return handler


async def main() -> None:
    port = int(os.environ.get("VTLA_PORT", "8000"))
    embodiment = os.environ.get("VTLA_EMBODIMENT", "ar508_l20_bimanual.v1")
    policy = StarterPolicy(embodiment=embodiment, action_horizon=int(os.environ.get("ACTION_HORIZON", "10")))
    print(f"[VTLA Starter] Listening on ws://0.0.0.0:{port} ({embodiment})", flush=True)

    async with websockets.serve(
        build_ws_handler(policy), "0.0.0.0", port, compression=None, max_size=64 * 1024 * 1024
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
