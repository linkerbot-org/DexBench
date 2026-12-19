#!/usr/bin/env python3
"""Stage 3 Pure Direct RUA WebSocket Server (ar508_o6, 0 GPU, Multi-Model).

Implements evolabs.vtla.policy.v1 with:
  - 0 GPU footprint (pure NumPy/SciPy kinematics + calibrated 3D vision + 30 Hz per-finger tactile force control)
  - Undistorted 16:10 RGB images ([400, 640] stretch matching native 2592x1600 / 1920x1200 sensors)
  - Byte-identical handshake metadata across 4-way concurrent Arena connections
  - Strict per-episode state isolation (vtla.episode_id)
  - Seamless multi-model support via RUA_API_FORMAT (gemini_native | openai_compat)
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import os
from pathlib import Path
import time
from typing import Any

import msgpack
import numpy as np
import websockets

from direct_brain import DirectEpisodeSession, DirectRUABrain
from direct_skills import DirectCerebellum
from kinematics import DualArmO6Kinematics


def _pack_array(obj: Any):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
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


class DirectEpisodeRuntime:
    def __init__(
        self,
        episode_id: str,
        task_prompt: str,
        kin: DualArmO6Kinematics,
        brain: DirectRUABrain,
        delivered_wh: tuple[int, int],
        resize_mode: str,
    ) -> None:
        self.episode_id = episode_id
        self.cerebellum = DirectCerebellum(kin, delivered_wh=delivered_wh, resize_mode=resize_mode)
        self.brain_sess: DirectEpisodeSession = brain.new_session(episode_id, task_prompt)
        self.pending_receipt: dict[str, Any] | None = None
        self.telemetry_flushed: bool = False


async def run_server(args: argparse.Namespace) -> None:
    port = int(args.port)
    img_h, img_w = int(args.image_height), int(args.image_width)
    resize_mode = str(args.image_resize)
    kin = DualArmO6Kinematics()

    telemetry_dir = Path(args.telemetry_dir) if args.telemetry_dir else None
    brain = DirectRUABrain(
        model=args.model,
        api_format=args.api_format,
        api_key=os.environ.get("RUA_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        api_base=args.api_base,
        thinking_level=args.thinking_level,
        media_resolution=args.media_resolution,
        max_llm_calls=args.max_llm_calls,
        http_timeout_s=args.http_timeout_s,
        resize_mode=resize_mode,
        annotate_wh=(img_w, img_h),
        telemetry_dir=telemetry_dir,
    )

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
        "image_size": [img_h, img_w],
        "image_resize": resize_mode,
        "action_horizon": 1,
        "model_name": args.model_name,
        "model_version": args.model_version,
    }
    metadata_bytes = packb(metadata)
    sessions: dict[str, DirectEpisodeRuntime] = {}

    async def handler(ws):
        await ws.send(metadata_bytes)
        cur_rt: DirectEpisodeRuntime | None = None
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
                    cur_rt = DirectEpisodeRuntime(ep_id, prompt, kin, brain, (img_w, img_h), resize_mode)
                    sessions[ep_id] = cur_rt
                    if len(sessions) > 64:
                        oldest = next(iter(sessions))
                        if oldest != ep_id:
                            sessions.pop(oldest, None)

                cer = cur_rt.cerebellum
                state_summary = cer.observe(step, obs)

                # RTX/EGL first-frame warmup guard (step 0-3 can arrive dark before lighting settles; S3 never blacks out at step < 4)
                head_img = obs.get("observation.images.head_left")
                if (
                    cer.active_skill is None
                    and step < 4
                    and cur_rt.brain_sess.llm_calls == 0
                    and head_img is not None
                    and float(np.asarray(head_img, dtype=np.float32).mean()) < 22.0
                ):
                    q_cmd = state_summary["q"].copy()
                    cer.q_last_cmd = q_cmd.copy()
                    cur_rt.brain_sess.step_count += 1
                    cur_rt.brain_sess.step_ms_sum += (time.monotonic() - t_step0) * 1000.0
                    await ws.send(packb({"actions": np.asarray(q_cmd, dtype=np.float64)[None, :]}))
                    continue

                if cer.active_skill is None:
                    tool_name, tool_args = await brain.decide(
                        cur_rt.brain_sess, obs, state_summary, cur_rt.pending_receipt
                    )
                    cur_rt.pending_receipt = None
                    err_receipt = cer.start_skill(tool_name, tool_args, state_summary)
                    if err_receipt is not None:
                        cur_rt.pending_receipt = err_receipt

                q_cmd, receipt = cer.step(state_summary)
                if receipt is not None:
                    cur_rt.pending_receipt = receipt

                cur_rt.brain_sess.step_count += 1
                cur_rt.brain_sess.step_ms_sum += (time.monotonic() - t_step0) * 1000.0
                await ws.send(packb({"actions": np.asarray(q_cmd, dtype=np.float64)[None, :]}))
        finally:
            if cur_rt is not None and not cur_rt.telemetry_flushed and cur_rt.brain_sess.step_count > 0:
                brain.save_telemetry(cur_rt.brain_sess)
                cur_rt.telemetry_flushed = True

    print(
        f"[VTLA-DIRECT-RUA] 0-GPU api_format={args.api_format} model={args.model} "
        f"api_base={args.api_base} img={img_w}x{img_h}({resize_mode}) listen=ws://0.0.0.0:{port}",
        flush=True,
    )
    async with websockets.serve(handler, "0.0.0.0", port, compression=None, max_size=64 * 1024 * 1024):
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("VTLA_PORT", "8000")))
    ap.add_argument("--api-format", choices=("gemini_native", "openai_compat"), default=os.environ.get("RUA_API_FORMAT", "gemini_native"))
    ap.add_argument("--model", default=os.environ.get("RUA_MODEL") or os.environ.get("GEMINI_MODEL", "gemini-4-neon"))
    ap.add_argument("--api-base", default=os.environ.get("RUA_API_BASE") or os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"))
    ap.add_argument("--thinking-level", default=os.environ.get("GEMINI_THINKING_LEVEL", "LOW"))
    ap.add_argument("--media-resolution", default=os.environ.get("GEMINI_MEDIA_RESOLUTION", "MEDIA_RESOLUTION_MEDIUM"))
    ap.add_argument("--max-llm-calls", type=int, default=int(os.environ.get("RUA_MAX_LLM_CALLS", "14")))
    ap.add_argument("--http-timeout-s", type=float, default=float(os.environ.get("RUA_HTTP_TIMEOUT_S", "45")))
    ap.add_argument("--image-height", type=int, default=int(os.environ.get("RUA_IMAGE_HEIGHT", "400")))
    ap.add_argument("--image-width", type=int, default=int(os.environ.get("RUA_IMAGE_WIDTH", "640")))
    ap.add_argument("--image-resize", choices=("stretch", "letterbox"), default=os.environ.get("RUA_IMAGE_RESIZE", "stretch"))
    ap.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "pure-rua-direct-gemini4neon"))
    ap.add_argument("--model-version", default=os.environ.get("MODEL_VERSION", "o6-v3.0-dev"))
    ap.add_argument("--telemetry-dir", default=os.environ.get("RUA_TELEMETRY_DIR", "/tmp/rua_telemetry"))
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
