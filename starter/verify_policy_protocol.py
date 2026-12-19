#!/usr/bin/env python3
"""Standalone protocol verifier for VTLA-Bench / Luban Arena (evolabs.vtla.policy.v1).

Usage:
    python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile
    python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --embodiment ar508_o6_bimanual.v1 --expect-tactile
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import time

import msgpack
import numpy as np
import websockets

EXPECTED_SCHEMA = "evolabs.vtla.policy.v1"
EMBODIMENT_SPECS: dict[str, tuple[int, tuple[int, int, int], tuple[str, ...]]] = {
    "ar508_l20_bimanual.v1": (46, (5, 12, 6), ("left", "right")),
    "ar508_l20_bimanual_syn6.v1": (26, (5, 12, 6), ("left", "right")),
    "ar508_l20_right.v1": (23, (5, 12, 6), ("right",)),
    "ar508_l20_right_syn6.v1": (13, (5, 12, 6), ("right",)),
    "ar508_o6_bimanual.v1": (26, (5, 10, 4), ("left", "right")),
    "ar508_o6_right.v1": (13, (5, 10, 4), ("right",)),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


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


async def verify(url: str, expected_embodiment: str | None, expect_tactile: bool | None, steps: int = 3) -> None:
    deadline = time.monotonic() + 120.0
    ws = None
    while time.monotonic() < deadline:
        try:
            ws = await websockets.connect(url, compression=None, max_size=64 * 1024 * 1024, open_timeout=10)
            break
        except (OSError, websockets.exceptions.InvalidMessage, EOFError):
            await asyncio.sleep(1.5)
    if ws is None:
        raise RuntimeError(f"Timed out connecting to {url}")

    try:
        raw_meta = await asyncio.wait_for(ws.recv(), timeout=60.0)
        meta = unpackb(raw_meta)
        _require(isinstance(meta, dict), f"metadata must be dict, got {type(meta)}")
        _require(meta.get("schema") == EXPECTED_SCHEMA, f"schema mismatch: {meta.get('schema')}")
        emb = str(meta.get("embodiment") or "")
        if expected_embodiment is not None:
            _require(emb == expected_embodiment, f"embodiment mismatch: {emb} != {expected_embodiment}")
        _require(emb in EMBODIMENT_SPECS, f"unsupported embodiment {emb!r}; expected {sorted(EMBODIMENT_SPECS)}")
        action_dim, tac_shape, allowed_sides = EMBODIMENT_SPECS[emb]

        obs_keys = list(meta.get("observation_keys") or [])
        horizon = int(meta.get("action_horizon", 0))
        img_h, img_w = meta.get("image_size") or [720, 1280]
        layout = str(meta.get("image_layout", "HWC"))
        _require(horizon >= 1, f"invalid action_horizon={horizon}")
        _require(layout in ("HWC", "CHW"), f"invalid image_layout={layout!r}")
        for k in obs_keys:
            if k.startswith("observation.tactile."):
                side = k.removeprefix("observation.tactile.")
                _require(side in allowed_sides, f"tactile key {k!r} not allowed for {emb}")
        has_tactile = any(k.startswith("observation.tactile.") for k in obs_keys)
        if expect_tactile is not None:
            _require(has_tactile == expect_tactile, f"has_tactile={has_tactile}, expected={expect_tactile}")
        print(
            f"[PASS] Handshake metadata valid: model={meta.get('model_name')}:{meta.get('model_version')} "
            f"embodiment={emb} dof={action_dim} horizon={horizon} image_size={[img_h, img_w]} tactile={has_tactile}",
            flush=True,
        )

        img_shape = (3, int(img_h), int(img_w)) if layout == "CHW" else (int(img_h), int(img_w), 3)
        for step in range(steps):
            obs: dict = {"vtla.episode_id": "protocol-self-test", "vtla.step": step}
            if "observation.state" in obs_keys:
                obs["observation.state"] = np.zeros(action_dim, dtype=np.float32)
            if "prompt" in obs_keys:
                obs["prompt"] = "Grasp the aluminum can gently and arrest slip using tactile feedback."
            for k in obs_keys:
                if k.startswith("observation.images."):
                    obs[k] = np.zeros(img_shape, dtype=np.uint8)
                elif k.startswith("observation.tactile."):
                    obs[k] = np.zeros(tac_shape, dtype=np.uint8)

            t0 = time.perf_counter()
            await ws.send(packb(obs))
            raw_reply = await asyncio.wait_for(ws.recv(), timeout=30.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            reply = unpackb(raw_reply)
            _require(isinstance(reply, dict) and "actions" in reply, f"missing 'actions' in reply: {reply}")
            if "info" in reply and reply["info"] is not None:
                _require(isinstance(reply["info"], dict), "info must be dict")
            raw_actions = reply["actions"]
            arr = np.asarray(raw_actions)
            _require(arr.dtype.kind in ("i", "u", "f"), f"actions must be numeric, got {arr.dtype}")
            actions = arr.astype(np.float64)
            _require(actions.shape == (horizon, action_dim), f"expected {(horizon, action_dim)}, got {actions.shape}")
            _require(bool(np.isfinite(actions).all()), "actions contain NaN or Inf")
            print(f"[PASS] Step {step}: shape={actions.shape} latency={dt_ms:.1f}ms", flush=True)
    finally:
        await ws.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify a VTLA-Bench policy WebSocket container.")
    ap.add_argument("--url", default="ws://127.0.0.1:8000")
    ap.add_argument("--embodiment", default=None, choices=sorted(EMBODIMENT_SPECS))
    ap.add_argument("--expect-tactile", action="store_true", default=None)
    ap.add_argument("--expect-vision-only", action="store_true")
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args(argv)
    expect_tac = False if args.expect_vision_only else args.expect_tactile
    asyncio.run(verify(args.url, args.embodiment, expect_tac, args.steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
