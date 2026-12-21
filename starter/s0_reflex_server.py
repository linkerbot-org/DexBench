#!/usr/bin/env python3
"""Minimal camera-free Dex System 0 starter server (100/200 Hz proprio + tactile).

Speaks the existing backward-compatible ``evolabs.vtla.policy.v1`` contract with:
  - NO camera streams requested (zero RTX rendering overhead, decoupled from S1 vision)
  - ``action_horizon = 1`` for true tick-by-tick contact/slip reflex control (5 ms @ 200 Hz)
  - Proprioception (``observation.state``) + piezoresistive tactile arrays only

Run with the public simulator image's high-frequency Dex System 0 track:
  docker run --rm --gpus all --network host -v "$PWD/dex_s0_out:/out" \\
    ghcr.io/luban-arena/vtla-sim:v1.4.0 -m vtla_s1_s7_eval.local_eval \\
    --policy-url ws://127.0.0.1:8000 \\
    --embodiment ar508_o6_bimanual.v1 \\
    --track s0 --control-hz 200 --tasks s1 --episodes 1 --out /out

Note: v1.1 keeps joint position targets (``position_rad``) for backward compatibility.
Optional torque / variable-impedance (kp, kd) command fields are tracked as an RFC extension.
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
    "ar508_o6_bimanual.v1": (26, ("left", "right")),
}


class DexSystem0StarterPolicy:
    """Reference camera-free 200 Hz Dex System 0 controller (holds posture, prints tactile peak)."""

    def __init__(self, embodiment: str = "ar508_o6_bimanual.v1") -> None:
        if embodiment not in EMBODIMENT_SPECS:
            raise ValueError(f"Unsupported embodiment {embodiment!r}; expected one of {sorted(EMBODIMENT_SPECS)}")
        self.embodiment = embodiment
        self.dof, tactile_sides = EMBODIMENT_SPECS[embodiment]
        obs_keys = ["observation.state", "prompt"] + [
            f"observation.tactile.{side}" for side in tactile_sides
        ]
        # Zero cameras declared -> simulator skips RTX rendering and executes pure 100/200 Hz control.
        self.metadata = {
            "schema": "evolabs.vtla.policy.v1",
            "embodiment": self.embodiment,
            "observation_keys": obs_keys,
            "image_layout": "HWC",
            "action_horizon": 1,
            "model_name": os.environ.get("MODEL_NAME", "dex-s0-starter-policy"),
            "model_version": os.environ.get("MODEL_VERSION", "0.1.0"),
        }
        self._episode_id: str | None = None

    def reset(self, episode_id: str | None) -> None:
        self._episode_id = episode_id

    def predict(self, obs: dict) -> np.ndarray:
        """Return (1, D) float64 joint position target for the next 5 ms (@200 Hz) or 10 ms (@100 Hz) tick."""
        ep = obs.get("vtla.episode_id")
        if ep != self._episode_id:
            self.reset(ep)
        state = np.asarray(obs["observation.state"], dtype=np.float64)
        # Replace this hold-position baseline with your proprio+tactile reflex policy (e.g., Residual PPO / admittance).
        return state[None, :].copy()


async def _serve_connection(ws, policy: DexSystem0StarterPolicy) -> None:
    await ws.send(packb(policy.metadata))
    async for raw in ws:
        obs = unpackb(raw)
        actions = policy.predict(obs)
        await ws.send(packb({"actions": np.asarray(actions, dtype=np.float64)}))


async def main() -> None:
    host = os.environ.get("VTLA_HOST", "0.0.0.0")
    port = int(os.environ.get("VTLA_PORT", "8000"))
    embodiment = os.environ.get("VTLA_EMBODIMENT", "ar508_o6_bimanual.v1")
    policy = DexSystem0StarterPolicy(embodiment=embodiment)
    async with websockets.serve(
        lambda ws: _serve_connection(ws, policy),
        host,
        port,
        compression=None,
        max_size=64 * 1024 * 1024,
    ):
        print(
            f"[dex-s0-starter] Listening on ws://{host}:{port} "
            f"(embodiment={embodiment}, dof={policy.dof}, cameras=none, horizon=1)",
            flush=True,
        )
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
