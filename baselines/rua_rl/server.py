#!/usr/bin/env python3
"""Unified modular RUA + RL WebSocket server (28.57 Hz, ar508_o6_bimanual.v1).

Implements evolabs.vtla.policy.v1 with strict per-episode isolation, zero privileged state,
and a hot-pluggable task router covering S1-S7:
  - s1_grasp_slip_recovery  -> S1ArmE2Backend (Arm E2 28.57 Hz vis+tactile Residual PPO)
  - s2_inhand_reorient      -> SingleArmResidualBackend (when S2 checkpoints are mounted)
  - s3_blind_insertion      -> SingleArmResidualBackend (when S3 checkpoints are mounted)
  - s4_bimanual_screw       -> BimanualResidualBackend or S4BimanualSkillBackend
  - s5_tactile_handover     -> BimanualResidualBackend (with tactile force-cap guard)
  - s6_vbd_cup_stack        -> S6BimanualSkillBackend (visual-aligned VBD cup-nesting skill)
  - s7_vbd_blind_ball_grasp -> Hybrid RUA (no_llm_ablation offline; VLM planner online)

Supports two apples-to-apples leaderboard modes:
  - --mode offline : deterministic public-prompt router + no-LLM cerebellum (0 API calls)
  - --mode online  : same RL/contact skills + async VLM planner/recovery on RUA tasks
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

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE.parent


def _resolve_dir(env_key: str, *candidates: Path) -> Path:
    override = os.environ.get(env_key, "").strip()
    if override:
        return Path(override)
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


_RUA_DIR = _resolve_dir("VTLA_RUA_SRC", _HERE.parent / "rua", _HERE.parent / "vtla-hybrid-rua")
_S1_SRC = _resolve_dir(
    "VTLA_S1_SRC",
    _REPO_ROOT / "envs" / "s1_dex_s0_vec",
    _HERE.parent / "s1_dex_s0_vec",
    _HERE.parent / "vtla-s1-residual-ppo",
)
_S2_SRC = _resolve_dir("VTLA_S2_SRC", _HERE, _HERE.parent / "vtla-s2-residual-ppo")
_S3_SRC = _resolve_dir("VTLA_S3_SRC", _HERE, _HERE.parent / "vtla-s3-residual-ppo")
_S4_SRC = _resolve_dir("VTLA_S4_SRC", _HERE, _HERE.parent / "vtla-s4-residual-ppo")
_S5_SRC = _resolve_dir("VTLA_S5_SRC", _HERE, _HERE.parent / "vtla-s5-residual-ppo")
_S6_SRC = _resolve_dir("VTLA_S6_SRC", _HERE, _HERE.parent / "vtla-s6-skill")

_CKPT_ROOT = Path(os.environ.get("VTLA_RUA_RL_CKPT_ROOT", str(_HERE / "checkpoints")))
_S1_CKPT = Path(os.environ.get("VTLA_S1_CKPT_DIR", str(_CKPT_ROOT / "s1")))
_S2_CKPT = Path(os.environ.get("VTLA_S2_CKPT_DIR", str(_CKPT_ROOT / "s2")))
_S3_CKPT = Path(os.environ.get("VTLA_S3_CKPT_DIR", str(_CKPT_ROOT / "s3")))
_S4_CKPT = Path(os.environ.get("VTLA_S4_CKPT_DIR", str(_CKPT_ROOT / "s4")))
_S5_CKPT = Path(os.environ.get("VTLA_S5_CKPT_DIR", str(_CKPT_ROOT / "s5")))
_S6_CKPT = Path(os.environ.get("VTLA_S6_CKPT_DIR", str(_CKPT_ROOT / "s6")))

for _p in (str(_HERE), str(_RUA_DIR), str(_S1_SRC), str(_S2_SRC), str(_S3_SRC), str(_S4_SRC), str(_S5_SRC), str(_S6_SRC)):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

from gemini_brain import EpisodeBrainSession, RUABrain
from kinematics import DualArmO6Kinematics
from skills import EpisodeCerebellum

try:
    from s1_controller import S1ArmE2Backend
except Exception as _exc:
    print(f"[RUA+RL] WARN: s1_controller unavailable: {_exc}", flush=True)
    S1ArmE2Backend = None  # type: ignore[assignment,misc]
try:
    from rl_controllers import BimanualResidualBackend, SingleArmResidualBackend
except Exception as _exc:
    print(f"[RUA+RL] WARN: rl_controllers unavailable: {_exc}", flush=True)
    BimanualResidualBackend = None  # type: ignore[assignment,misc]
    SingleArmResidualBackend = None  # type: ignore[assignment,misc]
try:
    from s4_controller import S4BimanualSkillBackend
except Exception:
    S4BimanualSkillBackend = None  # type: ignore[assignment,misc]
try:
    from s6_controller import S6BimanualSkillBackend
except Exception:
    S6BimanualSkillBackend = None  # type: ignore[assignment,misc]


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


def route_task(prompt: str) -> str:
    """Route episode strictly from the public natural-language task prompt."""
    p = (prompt or "").lower()
    if any(k in p for k in ("opaque bin", "therapy ball", "without pre-closing", "sorting tray", "mystery", "curtain", "soft ball", "blind box", "tennis", "盲盒", "软球", "软网球", "帘")):
        return "s7_vbd_blind_ball_grasp"
    if any(k in p for k in ("aluminum can", "load impulse", "over-gripping", "arrest slip", "易拉罐", "罐子", "打滑", "负载冲击", "止滑")):
        return "s1_grasp_slip_recovery"
    if any(k in p for k in ("palm facing downward", "reorient", "in-hand", "+90 degrees", "tactile gaiting", "掌心朝下", "手内重定向")):
        return "s2_inhand_reorient"
    if any(k in p for k in ("camera blackout", "blind insertion", "bore offset", "seat the peg", "tactile probing", "全黑", "盲插", "孔位", "销")):
        return "s3_blind_insertion"
    if any(k in p for k in ("unscrew", "unfixed bottle", "bottle cap", "bottle", "拧开", "瓶盖", "瓶")):
        return "s4_bimanual_screw"
    if any(k in p for k in ("handover", "hand over", "bilateral tactile contact", "airborne", "交接")):
        return "s5_tactile_handover"
    if any(k in p for k in ("deformable cup", "craft cup", "coaxially aligning", "paper cup", "cup", "nest", "stack", "纸杯", "套叠", "套杯")):
        return "s6_vbd_cup_stack"
    return "unknown"


class LocalACTBackend:
    """In-process frozen ACT-Touch loader reusing baselines/act/act_policy_server.py."""

    def __init__(self, checkpoint_path: Path, device_str: str, up_horizon: int = 10) -> None:
        act_dir = str(_HERE.parent / "act")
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
        print(f"[LocalACTBackend] Loaded frozen ACT-Touch ({checkpoint_path}) on {dev}", flush=True)

    def new_state(self) -> tuple[deque[np.ndarray], Any]:
        return (
            deque(maxlen=self._ring_cap),
            self._ChunkSmoother(action_horizon=self.up_horizon, chunk_size=self.model.chunk_size, action_dim=self.model.action_dim),
        )

    async def infer_chunk(self, obs: dict[str, Any], tac_ring: deque[np.ndarray], smoother: Any) -> np.ndarray:
        async with self.lock:
            raw_chunk = self.model.infer(obs, tac_ring, action_horizon=self.up_horizon)
            return smoother.step_chunk(raw_chunk, obs["observation.state"])


class RUAEpisodeSession:
    def __init__(
        self,
        ep_id: str,
        prompt: str,
        task_id: str,
        kin: DualArmO6Kinematics,
        brain: RUABrain,
        act_backend: LocalACTBackend | None,
        task_backends: dict[str, tuple[str, Any]],
        up_horizon: int,
    ) -> None:
        self.ep_id = ep_id
        self.task_id = task_id
        self.brain = brain
        self.act_backend = act_backend
        pair = task_backends.get(task_id)
        if pair is not None:
            self.route_name, backend = pair
            self.direct_ep = backend.new_episode()
        else:
            self.route_name = "hybrid_rua"
            self.direct_ep = None
        self.cerebellum = EpisodeCerebellum(kin, up_horizon=up_horizon)
        self.brain_sess: EpisodeBrainSession = brain.new_session(ep_id, prompt)
        self.pending_receipt: dict[str, Any] | None = None
        self.act_tac_ring, self.act_smoother = act_backend.new_state() if act_backend is not None else (None, None)
        self.telemetry_flushed = False
        print(f"[RUA+RL] episode={ep_id} task={task_id} -> {self.route_name}", flush=True)

    async def step(self, step_idx: int, obs: dict[str, Any]) -> np.ndarray:
        t0 = time.monotonic()
        dump_dir = os.environ.get("VTLA_DUMP_STEP0_DIR", "")
        if dump_dir and step_idx == 0:
            hl = obs.get("observation.images.head_left")
            if hl is not None:
                from PIL import Image
                Path(dump_dir).mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.asarray(hl, dtype=np.uint8)).save(Path(dump_dir) / f"{self.task_id}_{self.ep_id}_head0.png")
        if self.direct_ep is not None:
            q_cmd = self.direct_ep.step(obs)
            self.brain_sess.step_count += 1
            self.brain_sess.step_ms_sum += (time.monotonic() - t0) * 1000.0
            return q_cmd

        cer = self.cerebellum
        state_summary = cer.observe(step_idx, obs)

        head_img = obs.get("observation.images.head_left")
        wr_img = obs.get("observation.images.wrist_right")
        if (
            cer.active_skill is None
            and step_idx < 3
            and self.brain_sess.llm_calls == 0
            and head_img is not None
            and float(np.asarray(head_img, dtype=np.float32).mean()) < 25.0
            and (wr_img is None or float(np.asarray(wr_img, dtype=np.float32).mean()) > 30.0)
        ):
            q_cmd = state_summary["q"].copy()
            cer.q_last_cmd = q_cmd.copy()
            self.brain_sess.step_count += 1
            self.brain_sess.step_ms_sum += (time.monotonic() - t0) * 1000.0
            return q_cmd

        if cer.active_skill is None:
            tool_name, tool_args = await self.brain.decide(
                self.brain_sess, obs, state_summary, self.pending_receipt
            )
            self.pending_receipt = None
            if tool_name == "run_frozen_policy":
                cer.act_chunk_buf.clear()
            cer.start_skill(tool_name, tool_args, state_summary["q"])

        act_action: np.ndarray | None = None
        if self.act_backend is not None and cer.active_skill is not None:
            if cer.active_skill.name in ("run_frozen_policy", "tactile_search"):
                if not cer.act_chunk_buf:
                    chunk = await self.act_backend.infer_chunk(obs, self.act_tac_ring, self.act_smoother)
                    for row in chunk[: self.act_backend.up_horizon]:
                        cer.act_chunk_buf.append(np.asarray(row, dtype=np.float64).copy())
                    cer.act_upstream_calls += 1
                act_action = cer.act_chunk_buf.popleft()

        q_cmd, receipt = cer.step_active_skill(state_summary, act_action)
        if receipt is not None:
            self.pending_receipt = receipt
        self.brain_sess.step_count += 1
        self.brain_sess.step_ms_sum += (time.monotonic() - t0) * 1000.0
        return q_cmd


async def run_server(args: argparse.Namespace) -> None:
    kin = DualArmO6Kinematics()
    rua_mode = "no_llm_ablation" if args.mode == "offline" else "hybrid_rua"

    task_backends: dict[str, tuple[str, Any]] = {}
    s1_dir = Path(args.s1_ckpt_dir)
    if (
        S1ArmE2Backend is not None
        and (s1_dir / "bc_base_heavy.pt").exists()
        and (s1_dir / args.s1_ppo_rel).exists()
        and (s1_dir / "vis_ik_grid_s1.pt").exists()
    ):
        s1_backend = S1ArmE2Backend(
            s1_src_dir=Path(args.s1_src),
            ckpt_dir=s1_dir,
            ppo_rel=args.s1_ppo_rel,
            device_str=args.device,
        )
        task_backends["s1_grasp_slip_recovery"] = ("s1_arm_e2", s1_backend)

    # Optional hot-pluggable S2/S3/S5 Residual PPO backends (activate only when .pt exists)
    if SingleArmResidualBackend is not None:
        s2_dir = Path(args.s2_ckpt_dir)
        s2_ppo = s2_dir / "s2_residual_ppo_best.pt"
        if s2_ppo.exists() and (s2_dir / "u_nom_s2.pt").exists():
            from s2_vis import localize_prism_and_tray_from_head_rgb
            task_backends["s2_inhand_reorient"] = (
                "s2_res_ppo",
                SingleArmResidualBackend(
                    name="S2PPO",
                    u_nom_path=s2_dir / "u_nom_s2.pt",
                    vis_grid_path=s2_dir / "vis_ik_grid_s2.pt",
                    ppo_path=s2_ppo,
                    max_ep_steps=550,
                    w_keys=("w_prism", "w_tray"),
                    localizer=localize_prism_and_tray_from_head_rgb,
                    vis_keys=("p_dx", "p_dy", "t_dx", "t_dy"),
                    device_str=args.device,
                ),
            )
        s3_dir = Path(args.s3_ckpt_dir)
        s3_ppo = s3_dir / "s3_residual_ppo_best.pt"
        if s3_ppo.exists() and (s3_dir / "u_nom_s3.pt").exists():
            from s3_vis import localize_peg_and_socket_from_head_rgb
            task_backends["s3_blind_insertion"] = (
                "s3_res_ppo",
                SingleArmResidualBackend(
                    name="S3PPO",
                    u_nom_path=s3_dir / "u_nom_s3.pt",
                    vis_grid_path=s3_dir / "vis_ik_grid_s3.pt",
                    ppo_path=s3_ppo,
                    max_ep_steps=860,
                    w_keys=("w_peg", "w_sock"),
                    localizer=localize_peg_and_socket_from_head_rgb,
                    vis_keys=("peg_dx", "peg_dy", "sock_dx", "sock_dy"),
                    device_str=args.device,
                ),
            )
    if BimanualResidualBackend is not None:
        s5_dir = Path(args.s5_ckpt_dir)
        s5_ppo = s5_dir / "s5_residual_ppo_best.pt"
        if s5_ppo.exists() and (s5_dir / "u_nom_s5.pt").exists():
            from s5_vis import localize_item_and_bin_from_head_rgb
            task_backends["s5_tactile_handover"] = (
                "s5_res_ppo",
                BimanualResidualBackend(
                    name="S5PPO",
                    u_nom_path=s5_dir / "u_nom_s5.pt",
                    vis_grid_path=s5_dir / "vis_ik_grid_s5.pt",
                    ppo_path=s5_ppo,
                    max_ep_steps=960,
                    localizer=localize_item_and_bin_from_head_rgb,
                    device_str=args.device,
                    s5_tactile_guard=True,
                ),
            )
    s4_ckpt_dir = Path(args.s4_ckpt_dir)
    s4_ppo_override = os.environ.get("RUA_RL_S4_PPO_PATH", "").strip()
    s4_ppo_path = Path(s4_ppo_override) if s4_ppo_override else (s4_ckpt_dir / "s4_residual_ppo_best.pt")
    if BimanualResidualBackend is not None and s4_ppo_path.exists() and (s4_ckpt_dir / "u_nom_s4.pt").exists():
        from s4_vis import localize_jar_from_head_rgb
        task_backends["s4_bimanual_screw"] = (
            "s4_res_ppo",
            BimanualResidualBackend(
                name="S4PPO",
                u_nom_path=s4_ckpt_dir / "u_nom_s4.pt",
                vis_grid_path=s4_ckpt_dir / "vis_ik_grid_s4.pt",
                ppo_path=s4_ppo_path,
                max_ep_steps=960,
                localizer=localize_jar_from_head_rgb,
                device_str=args.device,
                s4_fix5_mode=True,
            ),
        )
        print(f"[RUA+RL] Loaded S4 Residual PPO from {s4_ppo_path}", flush=True)
    elif S4BimanualSkillBackend is not None and (s4_ckpt_dir / "u_nom_s4.pt").exists():
        task_backends["s4_bimanual_screw"] = ("s4_skill", S4BimanualSkillBackend(s4_ckpt_dir))
        print(f"[RUA+RL] Loaded S4 skill from {s4_ckpt_dir}", flush=True)
    s6_ckpt_dir = Path(args.s6_ckpt_dir)
    if S6BimanualSkillBackend is not None and (s6_ckpt_dir / "u_nom_s6.pt").exists():
        task_backends["s6_vbd_cup_stack"] = ("s6_skill", S6BimanualSkillBackend(s6_ckpt_dir))
        print(f"[RUA+RL] Loaded S6 skill from {s6_ckpt_dir}", flush=True)
    print(f"[RUA+RL] Active direct task routes: { {k: v[0] for k, v in task_backends.items()} }", flush=True)
    act_backend = (
        LocalACTBackend(Path(args.checkpoint), args.device, up_horizon=int(args.act_horizon))
        if args.act_backend == "local"
        else None
    )
    brain = RUABrain(
        mode=rua_mode,
        model=args.gemini_model,
        api_format=args.api_format,
        api_key=os.environ.get("RUA_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        api_base=args.gemini_api_base,
        thinking_level=args.thinking_level,
        media_resolution=args.media_resolution,
        max_llm_calls=args.max_llm_calls,
        http_timeout_s=args.http_timeout_s,
        telemetry_dir=Path(args.telemetry_dir) if args.telemetry_dir else None,
    )

    metadata_bytes = packb(
        {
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
    )

    sessions: dict[str, RUAEpisodeSession] = {}

    async def handler(ws):
        await ws.send(metadata_bytes)
        cur: RUAEpisodeSession | None = None
        try:
            async for raw in ws:
                obs = unpackb(raw)
                ep_id = str(obs.get("vtla.episode_id") or f"conn-{id(ws)}")
                step_idx = int(obs.get("vtla.step", 0))
                prompt = str(obs.get("prompt") or "")
                if cur is None or cur.ep_id != ep_id or step_idx == 0:
                    if cur is not None and not cur.telemetry_flushed and cur.brain_sess.step_count > 0:
                        brain.save_telemetry(cur.brain_sess)
                        cur.telemetry_flushed = True
                    task_id = route_task(prompt)
                    cur = RUAEpisodeSession(
                        ep_id, prompt, task_id, kin, brain, act_backend, task_backends, int(args.act_horizon)
                    )
                    sessions[ep_id] = cur
                    if len(sessions) > 64:
                        oldest = next(iter(sessions))
                        if oldest != ep_id:
                            sessions.pop(oldest, None)
                q_cmd = await cur.step(step_idx, obs)
                await ws.send(packb({"actions": np.asarray(q_cmd, dtype=np.float64)[None, :]}))
        finally:
            if cur is not None and not cur.telemetry_flushed and cur.brain_sess.step_count > 0:
                brain.save_telemetry(cur.brain_sess)
                cur.telemetry_flushed = True

    print(
        f"[RUA+RL] mode={args.mode} (rua={rua_mode}) model={args.model_name} "
        f"listen=ws://0.0.0.0:{args.port} act_backend={args.act_backend}",
        flush=True,
    )
    async with websockets.serve(handler, "0.0.0.0", int(args.port), compression=None, max_size=64 * 1024 * 1024):
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("offline", "online"), default=os.environ.get("RUA_RL_MODE", "offline"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VTLA_PORT", "8000")))
    ap.add_argument("--device", default=os.environ.get("VTLA_DEVICE", "cuda:0"))
    ap.add_argument("--act-backend", choices=("local", "none"), default=os.environ.get("RUA_ACT_BACKEND", "local"))
    ap.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT_PATH", "/opt/models/best.pt"))
    ap.add_argument("--act-horizon", type=int, default=int(os.environ.get("ACT_ACTION_HORIZON", "10")))
    ap.add_argument("--s1-src", default=str(_S1_SRC))
    ap.add_argument("--s1-ckpt-dir", default=str(_S1_CKPT))
    ap.add_argument("--s1-ppo-rel", default="armE2_vis_tactile/s1_residual_ppo_best.pt")
    ap.add_argument("--s2-ckpt-dir", default=str(_S2_CKPT))
    ap.add_argument("--s3-ckpt-dir", default=str(_S3_CKPT))
    ap.add_argument("--s4-ckpt-dir", default=str(_S4_CKPT))
    ap.add_argument("--s5-ckpt-dir", default=str(_S5_CKPT))
    ap.add_argument("--s6-ckpt-dir", default=str(_S6_CKPT))
    ap.add_argument("--api-format", choices=("gemini_native", "openai_compat"), default=os.environ.get("RUA_API_FORMAT", "gemini_native"))
    ap.add_argument("--gemini-model", default=os.environ.get("RUA_MODEL") or os.environ.get("GEMINI_MODEL", "gemini-4-neon"))
    ap.add_argument("--gemini-api-base", default=os.environ.get("RUA_API_BASE") or os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"))
    ap.add_argument("--thinking-level", default=os.environ.get("GEMINI_THINKING_LEVEL", "LOW"))
    ap.add_argument("--media-resolution", default=os.environ.get("GEMINI_MEDIA_RESOLUTION", "MEDIA_RESOLUTION_LOW"))
    ap.add_argument("--max-llm-calls", type=int, default=int(os.environ.get("RUA_MAX_LLM_CALLS", "10")))
    ap.add_argument("--http-timeout-s", type=float, default=float(os.environ.get("RUA_HTTP_TIMEOUT_S", "45")))
    ap.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "rua-rl-offline-o6"))
    ap.add_argument("--model-version", default=os.environ.get("MODEL_VERSION", "o6-v5.0"))
    ap.add_argument("--telemetry-dir", default=os.environ.get("RUA_TELEMETRY_DIR", "/tmp/rua_rl_telemetry"))
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
