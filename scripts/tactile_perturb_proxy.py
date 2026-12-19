#!/usr/bin/env python3
"""Transparent evolabs.vtla.policy.v1 WebSocket proxy applying exact VTLA-Bench
observation-only masking, 7-channel L1/L2 tactile perturbations (TactileConditionRunner),
and observation-side OOD shifts while leaving physics and truth.npz 100% untouched.

Usage:
    # 1. Start your policy container on port 8001
    # 2. Launch perturbation proxy on port 8000 forwarding to ws://127.0.0.1:8001:
    python3 scripts/tactile_perturb_proxy.py --port 8000 --upstream ws://127.0.0.1:8001 --mode masked
    python3 scripts/tactile_perturb_proxy.py --port 8000 --upstream ws://127.0.0.1:8001 --mode perturb --factor noise --level L2
"""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
from collections.abc import Sequence
import functools
import io
import sys
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import websockets

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir():
    sys.path.insert(0, str(_REPO_SRC))

from vtla_bench.benchmark.perturb import (  # noqa: E402
    TactileCondition,
    TactileConditionRunner,
    tactile_condition,
)


def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
        ).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)


def _transform_encoded_image_bytes(raw: bytes, gain: float, bias: float) -> bytes | None:
    if Image is None:
        raise RuntimeError("Pillow is required to decode compressed observation images")
    with Image.open(io.BytesIO(raw)) as src:
        fmt = src.format or "JPEG"
        arr = np.asarray(src.convert("RGB"), dtype=np.float32)
    if arr.size == 0 or arr.max() <= 0.0:
        return None
    shifted = np.clip(arr * gain + bias, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(shifted, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _perturb_image_value(val: Any, gain: float, bias: float) -> Any:
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw_out = _transform_encoded_image_bytes(bytes(val), gain, bias)
        if raw_out is None:
            return val
        if isinstance(val, bytearray):
            return bytearray(raw_out)
        return memoryview(raw_out) if isinstance(val, memoryview) else raw_out
    if isinstance(val, np.ndarray) and val.ndim == 1 and val.dtype == np.uint8:
        raw_out = _transform_encoded_image_bytes(val.tobytes(), gain, bias)
        return val.copy() if raw_out is None else np.frombuffer(raw_out, dtype=np.uint8).copy()
    im = np.asarray(val, dtype=np.float32)
    if im.size > 0 and im.max() > 0.0:
        return np.clip(im * gain + bias, 0.0, 255.0).astype(np.uint8)
    return val


class EpisodePerturber:
    def __init__(
        self,
        mode: str,
        factor: str,
        level: str,
        seed: int,
        instance_index: int,
        task_id: str,
    ) -> None:
        self.mode = mode
        self.factor = factor
        self.level = level
        self.seed = int(seed)
        self.instance_index = int(instance_index)
        self.task_id = task_id
        self.runner: TactileConditionRunner | None = None
        self._runner_shape: tuple[int, ...] | None = None
        self.delay_frames: int = 0
        self.delay_buf: deque[tuple[np.ndarray, bool]] = deque()
        self.last_valid_tac: np.ndarray | None = None
        self.step_idx: int = 0
        self.last_episode_id: Any = None

    def reset(self) -> None:
        self.delay_buf.clear()
        self.last_valid_tac = None
        self.step_idx = 0
        self.last_episode_id = None
        if self.runner is not None:
            self.runner.reset()

    def _ensure_runner(self, tac_shape: tuple[int, ...]) -> TactileConditionRunner:
        if self.runner is not None and self._runner_shape == tac_shape:
            return self.runner
        if self.mode == "perturb":
            cond = tactile_condition(self.factor, self.level, instance_index=self.instance_index)
            self.delay_frames = int(cond.delay_frames)
        else:
            cond = TactileCondition(
                factor="compound",
                level="L2",
                noise_sigma_counts=1.5,
                gain_scale=0.72,
                bias_amplitude_counts=2.0,
                failure_mode="none",
                failure_cell_fraction=0.0,
                delay_frames=2,
                dropout_p=0.0,
                dropout_max_run=1,
                deadband_n=0.50,
            )
            self.delay_frames = 2
        self.runner = TactileConditionRunner(
            cond,
            env_seed_value=self.seed,
            instance_index=self.instance_index,
            shape=tac_shape,
        )
        self._runner_shape = tac_shape
        self.delay_buf.clear()
        self.last_valid_tac = None
        return self.runner

    def _deliver_tactile(self, out_tac: np.ndarray, transport_valid: bool) -> np.ndarray:
        if self.delay_frames > 0:
            self.delay_buf.append((out_tac, bool(transport_valid)))
            if len(self.delay_buf) <= self.delay_frames:
                return np.zeros_like(out_tac)
            arrived_tac, delivered_valid = self.delay_buf.popleft()
        else:
            arrived_tac, delivered_valid = out_tac, bool(transport_valid)

        if not delivered_valid:
            return (
                self.last_valid_tac.copy()
                if self.last_valid_tac is not None
                else np.zeros_like(arrived_tac)
            )
        self.last_valid_tac = arrived_tac.copy()
        return arrived_tac

    def apply(self, obs: dict) -> dict:
        ep_id = obs.get("vtla.episode_id")
        raw_step = obs.get("vtla.step")
        step_val = None if raw_step is None else int(raw_step)
        if (
            bool(obs.get("vtla.reset"))
            or (ep_id is not None and self.last_episode_id is not None and ep_id != self.last_episode_id)
            or (step_val == 0 and self.step_idx > 0)
        ):
            self.reset()
        if ep_id is not None:
            self.last_episode_id = ep_id

        if self.mode == "intact":
            return obs

        obs = dict(obs)
        has_l = "observation.tactile.left" in obs
        has_r = "observation.tactile.right" in obs

        if self.mode == "masked":
            if has_l:
                obs["observation.tactile.left"] = np.zeros_like(obs["observation.tactile.left"], dtype=np.uint8)
            if has_r:
                obs["observation.tactile.right"] = np.zeros_like(obs["observation.tactile.right"], dtype=np.uint8)
            return obs

        if self.mode in ("perturb", "sens_ood", "ood_mix") and (has_l or has_r):
            ref = np.asarray(obs["observation.tactile.left" if has_l else "observation.tactile.right"], dtype=np.uint8)
            left = np.asarray(obs["observation.tactile.left"], dtype=np.uint8) if has_l else np.zeros(ref.shape, dtype=np.uint8)
            right = np.asarray(obs["observation.tactile.right"], dtype=np.uint8) if has_r else np.zeros(ref.shape, dtype=np.uint8)
            both = np.stack([left, right], axis=0)
            runner = self._ensure_runner(both.shape)
            tick = self.step_idx if step_val is None else step_val
            frame = runner.step(both, capture_tick=tick)
            out_tac = frame.counts.copy()
            if self.mode in ("sens_ood", "ood_mix") and self.task_id == "s7_vbd_blind_ball_grasp":
                out_tac[1, 0, :, :] = 0
            delivered = self._deliver_tactile(out_tac, bool(frame.transport_valid))
            if has_l:
                obs["observation.tactile.left"] = delivered[0]
            if has_r:
                obs["observation.tactile.right"] = delivered[1]
            self.step_idx += 1
            if self.mode != "ood_mix":
                return obs

        if self.mode in ("vis_app", "ood_mix"):
            gain = 0.55 if (self.instance_index % 2 == 0) else 1.45
            bias = -15.0 if (self.instance_index % 2 == 0) else 20.0
            for k in list(obs.keys()):
                if k.startswith("observation.images."):
                    obs[k] = _perturb_image_value(obs[k], gain, bias)
            return obs

        if self.mode == "sem_ood":
            if self.task_id == "s7_vbd_blind_ball_grasp":
                obs["prompt"] = (
                    "Sweep inside the swapped opaque source bin without pre-closing fingers, "
                    "transfer ONLY the coral deformable therapy ball to the sorting tray."
                )
            elif self.task_id == "s1_grasp_slip_recovery":
                obs["prompt"] = (
                    "Select and gently grasp the alternate aluminum can on the worktable, "
                    "arrest downward slip using tactile feedback, and place it on the target zone."
                )
            elif self.task_id == "s6_vbd_cup_stack":
                obs["prompt"] = (
                    "Stabilize the plain base craft cup with the left hand while gently nesting "
                    "the upper deformable cup without crushing."
                )
            return obs

        return obs


async def run_proxy(args: argparse.Namespace) -> None:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    conn_counter = {"n": 0}

    async def handle_client(client_ws):
        ep_idx = conn_counter["n"]
        conn_counter["n"] += 1
        seed = seeds[ep_idx % len(seeds)] if seeds else (1 + ep_idx)
        pert = EpisodePerturber(
            mode=args.mode,
            factor=args.factor,
            level=args.level,
            seed=seed,
            instance_index=ep_idx,
            task_id=args.task_id,
        )
        async with websockets.connect(
            args.upstream, compression=None, max_size=64 * 1024 * 1024
        ) as up_ws:
            meta_raw = await up_ws.recv()
            await client_ws.send(meta_raw)
            async for raw_obs in client_ws:
                if args.mode == "intact":
                    await up_ws.send(raw_obs)
                else:
                    obs = unpackb(raw_obs)
                    await up_ws.send(packb(pert.apply(obs)))
                raw_act = await up_ws.recv()
                await client_ws.send(raw_act)

    async with websockets.serve(
        handle_client, "127.0.0.1", args.port, compression=None, max_size=64 * 1024 * 1024
    ):
        print(
            f"[PerturbProxy] listening on ws://127.0.0.1:{args.port} -> {args.upstream} "
            f"(mode={args.mode}, factor={args.factor}, level={args.level}, task={args.task_id})",
            flush=True,
        )
        await asyncio.Future()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transparent VTLA-Bench observation perturbation WebSocket proxy.")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--upstream", required=True)
    p.add_argument(
        "--mode",
        choices=("intact", "masked", "perturb", "sens_ood", "vis_app", "sem_ood", "ood_mix"),
        required=True,
    )
    p.add_argument("--factor", default="noise")
    p.add_argument("--level", default="L1")
    p.add_argument("--seeds", default="1,2,3,4,5")
    p.add_argument("--task-id", default="s7_vbd_blind_ball_grasp")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    asyncio.run(run_proxy(build_arg_parser().parse_args(argv)))


if __name__ == "__main__":
    main()
