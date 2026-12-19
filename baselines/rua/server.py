#!/usr/bin/env python3
"""Unified VTLA-Bench Hybrid / Pure / No-LLM RUA WebSocket Server (ar508_o6).

Implements evolabs.vtla.policy.v1 with:
  - Byte-identical handshake metadata across 4-way concurrent Arena connections
  - Strict per-episode state isolation (vtla.episode_id)
  - Event-driven async VLM RUA Brain (or No-LLM ablation scheduler)
  - 30 Hz local cerebellum: dual-arm pure-NumPy FK/IK + 6 task-agnostic skills
    + optional in-process frozen ACT-Touch (or disabled in pure_rua 0-GPU mode)
  - Complete per-episode JSON audit telemetry (tokens, cost, latency, trace)
"""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
import functools
import os
from pathlib import Path
import sys
import time
from typing import Any

import msgpack
import numpy as np
import websockets

from gemini_brain import EpisodeBrainSession, RUABrain
from kinematics import DualArmO6Kinematics
from skills import EpisodeCerebellum


def _pack_array(obj: Any):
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


def _check_dtype(dtype: np.dtype) -> np.dtype:
    if dtype.kind in ("V", "O", "c") or dtype.hasobject:
        raise ValueError(f"Unsupported msgpack_numpy dtype: {dtype}")
    return dtype


def _unpack_array(obj: Any):
    if b"__ndarray__" in obj:
        data = obj.get(b"data")
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError("Invalid __ndarray__ data buffer")
        dtype = _check_dtype(np.dtype(obj[b"dtype"]))
        return np.ndarray(buffer=data, dtype=dtype, shape=tuple(obj[b"shape"])).copy()
    if b"__npgeneric__" in obj:
        dtype = _check_dtype(np.dtype(obj[b"dtype"]))
        return dtype.type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)


class LocalACTBackend:
    """In-process frozen ACT-Touch loader reusing baselines/act/act_policy_server.py."""

    def __init__(self, checkpoint_path: Path, device_str: str, up_horizon: int = 10) -> None:
        act_dir = str(Path(__file__).resolve().parents[1] / "act")
        for candidate in (act_dir, "/app"):
            if candidate not in sys.path and Path(candidate).is_dir():
                sys.path.insert(0, candidate)
        import torch
        from act_policy_server import ACTArenaModel, ChunkSmoother

        self._ChunkSmoother = ChunkSmoother
        dev = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.model = ACTArenaModel(checkpoint_path, dev)
        self.up_horizon = int(up_horizon)
        self.lock = asyncio.Lock()

        # Warmup once on startup
        tac_grid = (5, 10, 4) if "o6" in self.model.embodiment else (5, 12, 6)
        dummy_obs = {
            "observation.state": np.zeros(self.model.state_dim_raw, dtype=np.float32),
            "prompt": "",
            "observation.images.head_left": np.zeros((self.model.image_size, self.model.image_size, 3), dtype=np.uint8),
            "observation.images.wrist_left": np.zeros((self.model.image_size, self.model.image_size, 3), dtype=np.uint8),
            "observation.images.wrist_right": np.zeros((self.model.image_size, self.model.image_size, 3), dtype=np.uint8),
            "observation.tactile.left": np.zeros(tac_grid, dtype=np.uint8),
            "observation.tactile.right": np.zeros(tac_grid, dtype=np.uint8),
        }
        ring_stride = max(1, round(getattr(self.model, "tactile_stride", 1) / max(1, self.up_horizon)))
        self._ring_cap = (self.model.tactile_history - 1) * ring_stride + 1
        _ = self.model.infer(dummy_obs, deque(maxlen=self._ring_cap), action_horizon=self.up_horizon)
        print(
            f"[LocalACTBackend] Loaded frozen ACT-Touch ({checkpoint_path}) on {dev}, "
            f"image_size={self.model.image_size}, H={self.up_horizon}",
            flush=True,
        )

    def new_state(self) -> tuple[deque[np.ndarray], Any]:
        tac_ring: deque[np.ndarray] = deque(maxlen=self._ring_cap)
        smoother = self._ChunkSmoother(
            action_horizon=self.up_horizon,
            chunk_size=self.model.chunk_size,
            action_dim=self.model.action_dim,
        )
        return tac_ring, smoother

    async def infer_chunk(self, obs: dict[str, Any], tac_ring: deque[np.ndarray], smoother: Any) -> np.ndarray:
        async with self.lock:
            raw_chunk = self.model.infer(obs, tac_ring, action_horizon=self.up_horizon)
            return smoother.step_chunk(raw_chunk, obs["observation.state"])


class EpisodeRuntime:
    """Isolated runtime state for one episode (safe under 4-way Arena concurrency)."""

    def __init__(
        self,
        episode_id: str,
        task_prompt: str,
        kin: DualArmO6Kinematics,
        brain: RUABrain,
        act_backend: LocalACTBackend | None,
        up_horizon: int,
    ) -> None:
        self.episode_id = episode_id
        self.cerebellum = EpisodeCerebellum(kin, up_horizon=up_horizon)
        self.brain_sess: EpisodeBrainSession = brain.new_session(episode_id, task_prompt)
        self.pending_receipt: dict[str, Any] | None = None
        self.act_tac_ring, self.act_smoother = act_backend.new_state() if act_backend is not None else (None, None)
        self.telemetry_flushed: bool = False


async def run_server(args: argparse.Namespace) -> None:
    port = int(args.port)
    mode = str(args.mode)
    up_horizon = int(args.act_horizon)
    kin = DualArmO6Kinematics()

    act_backend: LocalACTBackend | None = None
    if mode != "pure_rua" and args.act_backend == "local":
        act_backend = LocalACTBackend(
            checkpoint_path=Path(args.checkpoint),
            device_str=args.device,
            up_horizon=up_horizon,
        )

    telemetry_dir = Path(args.telemetry_dir) if args.telemetry_dir else None
    brain = RUABrain(
        mode=mode,
        model=args.gemini_model,
        api_format=args.api_format,
        api_key=os.environ.get("RUA_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        api_base=args.gemini_api_base,
        thinking_level=args.thinking_level,
        media_resolution=args.media_resolution,
        max_llm_calls=args.max_llm_calls,
        http_timeout_s=args.http_timeout_s,
        telemetry_dir=telemetry_dir,
    )

    # Exact byte-identical metadata handshake matching ar508_o6_bimanual.v1 & act-touch image preprocessing
    metadata = {
        "schema": "evolabs.vtla.policy.v1",
        "embodiment": "ar508_o6_bimanual.v1",
        "observation_keys": [
            "observation.state",
            "prompt",
            "observation.images.head_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
            "observation.tactile.left",
            "observation.tactile.right",
        ],
        "image_layout": "HWC",
        "image_size": [384, 384],
        "image_resize": "stretch",
        "action_horizon": 1,
        "model_name": args.model_name,
        "model_version": args.model_version,
    }
    metadata_bytes = packb(metadata)

    # Shared session registry keyed by vtla.episode_id for multi-connection safety
    sessions: dict[str, EpisodeRuntime] = {}

    async def handler(ws):
        await ws.send(metadata_bytes)
        cur_rt: EpisodeRuntime | None = None
        try:
            async for raw in ws:
                t_step0 = time.monotonic()
                obs = unpackb(raw)
                ep_id = str(obs.get("vtla.episode_id") or f"conn-{id(ws)}")
                step = int(obs.get("vtla.step", 0))
                prompt = str(obs.get("prompt") or "")

                if cur_rt is None or cur_rt.episode_id != ep_id or step == 0:
                    if cur_rt is not None and not cur_rt.telemetry_flushed and cur_rt.brain_sess.step_count > 0:
                        brain.save_telemetry(cur_rt.brain_sess)
                        cur_rt.telemetry_flushed = True
                    cur_rt = EpisodeRuntime(ep_id, prompt, kin, brain, act_backend, up_horizon)
                    sessions[ep_id] = cur_rt
                    if len(sessions) > 64:
                        oldest = next(iter(sessions))
                        if oldest != ep_id:
                            sessions.pop(oldest, None)

                cer = cur_rt.cerebellum
                state_summary = cer.observe(step, obs)

                # RTX first-frame warmup guard: on step < 3, if head_left is still much darker than
                # wrist_right (un-warmed first RTX accumulation frame), hold initial pose briefly (~0.07s).
                head_img = obs.get("observation.images.head_left")
                wr_img = obs.get("observation.images.wrist_right")
                if (
                    cer.active_skill is None
                    and step < 3
                    and cur_rt.brain_sess.llm_calls == 0
                    and head_img is not None
                    and float(np.asarray(head_img, dtype=np.float32).mean()) < 25.0
                    and (wr_img is None or float(np.asarray(wr_img, dtype=np.float32).mean()) > 30.0)
                ):
                    q_cmd = state_summary["q"].copy()
                    cer.q_last_cmd = q_cmd.copy()
                    step_ms = (time.monotonic() - t_step0) * 1000.0
                    cur_rt.brain_sess.step_count += 1
                    cur_rt.brain_sess.step_ms_sum += step_ms
                    await ws.send(packb({"actions": np.asarray(q_cmd, dtype=np.float64)[None, :]}))
                    continue

                # Event-driven Brain invocation ONLY when no active skill is running
                if cer.active_skill is None:
                    tool_name, tool_args = await brain.decide(
                        cur_rt.brain_sess, obs, state_summary, cur_rt.pending_receipt
                    )
                    cur_rt.pending_receipt = None
                    # On transition into run_frozen_policy, clear any stale pre-contact buffered steps
                    if tool_name == "run_frozen_policy":
                        cer.act_chunk_buf.clear()
                    cer.start_skill(tool_name, tool_args, state_summary["q"])

                # Maintain frozen ACT-Touch on its exact native 10-step cadence when active/tracking
                act_action: np.ndarray | None = None
                if act_backend is not None and cer.active_skill is not None:
                    if cer.active_skill.name in ("run_frozen_policy", "tactile_search"):
                        if not cer.act_chunk_buf:
                            chunk = await act_backend.infer_chunk(obs, cur_rt.act_tac_ring, cur_rt.act_smoother)
                            for row in chunk[:up_horizon]:
                                cer.act_chunk_buf.append(np.asarray(row, dtype=np.float64).copy())
                            cer.act_upstream_calls += 1
                        act_action = cer.act_chunk_buf.popleft()

                q_cmd, receipt = cer.step_active_skill(state_summary, act_action)
                if receipt is not None:
                    cur_rt.pending_receipt = receipt

                step_ms = (time.monotonic() - t_step0) * 1000.0
                cur_rt.brain_sess.step_count += 1
                cur_rt.brain_sess.step_ms_sum += step_ms

                await ws.send(packb({"actions": np.asarray(q_cmd, dtype=np.float64)[None, :]}))
        finally:
            if cur_rt is not None and not cur_rt.telemetry_flushed and cur_rt.brain_sess.step_count > 0:
                brain.save_telemetry(cur_rt.brain_sess)
                cur_rt.telemetry_flushed = True

    print(
        f"[VTLA-RUA] mode={mode} api_format={args.api_format} model={args.gemini_model} "
        f"api_base={args.gemini_api_base} listen=ws://0.0.0.0:{port} "
        f"act_backend={args.act_backend} max_llm_calls={args.max_llm_calls}",
        flush=True,
    )
    async with websockets.serve(
        handler, "0.0.0.0", port, compression=None, max_size=64 * 1024 * 1024
    ):
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hybrid_rua", "pure_rua", "no_llm_ablation"), default=os.environ.get("RUA_MODE", "hybrid_rua"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VTLA_PORT", "8000")))
    ap.add_argument("--device", default=os.environ.get("VTLA_DEVICE", "cuda:0"))
    ap.add_argument("--act-backend", choices=("local", "none"), default=os.environ.get("RUA_ACT_BACKEND", "local"))
    ap.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT_PATH", "/opt/models/best.pt"))
    ap.add_argument("--act-horizon", type=int, default=int(os.environ.get("ACT_ACTION_HORIZON", "10")))
    ap.add_argument(
        "--api-format",
        choices=("gemini_native", "openai_compat"),
        default=os.environ.get("RUA_API_FORMAT", "gemini_native"),
    )
    ap.add_argument("--gemini-model", default=os.environ.get("RUA_MODEL") or os.environ.get("GEMINI_MODEL", "gemini-4-neon"))
    ap.add_argument(
        "--gemini-api-base",
        default=os.environ.get("RUA_API_BASE") or os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"),
    )
    ap.add_argument("--thinking-level", default=os.environ.get("GEMINI_THINKING_LEVEL", "LOW"))
    ap.add_argument("--media-resolution", default=os.environ.get("GEMINI_MEDIA_RESOLUTION", "MEDIA_RESOLUTION_LOW"))
    ap.add_argument("--max-llm-calls", type=int, default=int(os.environ.get("RUA_MAX_LLM_CALLS", "10")))
    ap.add_argument("--http-timeout-s", type=float, default=float(os.environ.get("RUA_HTTP_TIMEOUT_S", "45")))
    ap.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "hybrid-rua-gemini4neon-act-o6"))
    ap.add_argument("--model-version", default=os.environ.get("MODEL_VERSION", "0.1.0"))
    ap.add_argument("--telemetry-dir", default=os.environ.get("RUA_TELEMETRY_DIR", "/tmp/rua_telemetry"))
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
