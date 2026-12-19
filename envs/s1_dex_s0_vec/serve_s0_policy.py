#!/usr/bin/env python3
"""200 Hz camera-free Dex System 0 WebSocket policy server wrapping frozen S1 Residual PPO.

Speaks ``evolabs.vtla.policy.v1`` with ``cameras=[]`` and ``action_horizon=1`` against
``ghcr.io/luban-arena/vtla-sim:v1.3.2 -m vtla_s1_s7_eval.local_eval --track s0 --control-hz 200``.

Architecture:
  - Runs at true 200 Hz (5 ms/tick) over WebSocket with zero RTX camera rendering.
  - Because existing Arm D / Arm E2 checkpoints were trained at 28.57 Hz (7 ticks @ 200 Hz),
    the frozen GRU updates once every ``gru_stride`` ticks (default 7 = 35 ms) using the
    freshest live 200 Hz proprioception and tactile reading.
  - Between GRU ticks, joint targets are linearly interpolated every 5 ms.
  - Optional ``--reflex-mode peak_guard`` adds a causal 5 ms tactile force-spike damper
    (using strictly public tactile counts, zero privileged state) between GRU updates
    to test whether sub-35 ms tactile reflexes curb post-shock force/penetration spikes.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch
import websockets

from bc_base import BCBasePolicy
from features import (
    ACTOR_SINGLE_DIM,
    CTRL_DT_S,
    MAX_EP_STEPS,
    RIGHT_LOWER_NP,
    RIGHT_UPPER_NP,
    build_actor_obs_single_torch,
    build_bc_obs_torch,
    tactile_features_from_grid_np,
)
from ppo_model import ResidualActorCritic

# Canonical ar508_o6_bimanual.v1 contract order (26 DoF) resolved relative to this repository.
_PARENTS = Path(__file__).resolve().parents
CONTRACT_JSON_DEFAULT = (
    _PARENTS[2] / "starter" / "ar508_o6_bimanual.v1.json" if len(_PARENTS) > 2 else Path("ar508_o6_bimanual.v1.json")
)
RIGHT_ENV_ORDER_NAMES = (
    "arm_right_AR5_5_08R_W4C4A6_joint_1",
    "arm_right_AR5_5_08R_W4C4A6_joint_2",
    "arm_right_AR5_5_08R_W4C4A6_joint_3",
    "arm_right_AR5_5_08R_W4C4A6_joint_4",
    "arm_right_AR5_5_08R_W4C4A6_joint_5",
    "arm_right_AR5_5_08R_W4C4A6_joint_6",
    "arm_right_AR5_5_08R_W4C4A6_joint_7",
    "rh_thumb_cmc_pitch",
    "rh_thumb_cmc_yaw",
    "rh_index_mcp_pitch",
    "rh_middle_mcp_pitch",
    "rh_ring_mcp_pitch",
    "rh_pinky_mcp_pitch",
)


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: Any) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)


def _load_right_contract_indices(contract_json: Path) -> tuple[list[int], int]:
    doc = json.loads(contract_json.read_text(encoding="utf-8"))
    names = list(doc["joint_names"])
    # Contract uses rh_thumb_cmc_pitch or hand_right_rh_*; normalize cleanly.
    by_norm = {}
    for idx, name in enumerate(names):
        norm = name[len("hand_right_") :] if name.startswith("hand_right_") else name
        by_norm[norm] = idx
    r_idx = [by_norm[n] for n in RIGHT_ENV_ORDER_NAMES]
    return r_idx, len(names)


class S1DexS0Server:
    def __init__(
        self,
        *,
        bc_ckpt: Path,
        ppo_ckpt: Path,
        contract_json: Path,
        model_name: str,
        gru_stride: int | None = None,
        reflex_mode: str = "none",
        vis_est_json: Path | None = None,
        seed_sequence: list[int] | None = None,
        device_str: str = "cuda",
    ) -> None:
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.reflex_mode = reflex_mode
        self.right_contract_idx, self.dof = _load_right_contract_indices(contract_json)

        bc_doc = torch.load(bc_ckpt, map_location=self.device, weights_only=True)
        self.bc_model = BCBasePolicy(
            obs_dim=int(bc_doc["obs_dim"]),
            hidden_dim=int(bc_doc["hidden_dim"]),
            act_dim=int(bc_doc["act_dim"]),
            nom_len=int(bc_doc.get("nom_len", MAX_EP_STEPS)),
        ).to(self.device)
        self.bc_model.load_state_dict(bc_doc["state_dict"])
        ppo_doc = torch.load(ppo_ckpt, map_location=self.device, weights_only=True)
        self.ckpt_decimation = int(ppo_doc.get("decimation", 70))
        self.ckpt_ctrl_dt_s = float(self.ckpt_decimation) / 2000.0
        self.phase_scale = self.ckpt_ctrl_dt_s / float(CTRL_DT_S)
        # Auto-match 200 Hz server cadence: native 200 Hz ckpt -> stride 1; 28.57 Hz ckpt -> stride 7.
        self.gru_stride = int(gru_stride) if gru_stride is not None else max(1, int(round(self.ckpt_decimation / 10.0)))
        if ppo_doc.get("pure_nom", False):
            self.bc_model.max_delta.zero_()
        if ppo_doc.get("phase_clean_prior", False):
            pre_hand = self.bc_model.u_nom[185:186, 7:].clone()
            self.bc_model.u_nom[185:540, 7:] = torch.minimum(self.bc_model.u_nom[185:540, 7:], pre_hand)
        self.bc_model.eval()
        self.u_nom_base_np = self.bc_model.u_nom.detach().cpu().numpy().copy()

        self.hist_len = int(ppo_doc.get("hist_len", 1))
        if "ema_beta_vec" in ppo_doc:
            self.ema_beta_vec = torch.tensor(ppo_doc["ema_beta_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        else:
            eb = float(ppo_doc.get("ema_beta", 1.0))
            self.ema_beta_vec = torch.full((1, 13), eb, device=self.device, dtype=torch.float32)
        self.ppo_actor = ResidualActorCritic(
            actor_dim=int(ppo_doc["actor_dim"]),
            critic_dim=int(ppo_doc["critic_dim"]),
            act_dim=13,
            hidden_dim=int(ppo_doc.get("hidden_dim", 256)),
            use_gru=bool(ppo_doc.get("use_gru", False)),
            gru_hidden=int(ppo_doc.get("gru_hidden", 192)),
        ).to(self.device)
        self.ppo_actor.load_state_dict(ppo_doc["state_dict"])
        self.ppo_actor.eval()
        self.alpha_vec = torch.tensor(ppo_doc["alpha_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.obs_norm_mean = torch.tensor(ppo_doc["actor_obs_mean"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.obs_norm_std = torch.tensor(ppo_doc["actor_obs_std"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_lo = torch.tensor(RIGHT_LOWER_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_hi = torch.tensor(RIGHT_UPPER_NP, device=self.device, dtype=torch.float32).unsqueeze(0)

        # Optional strictly public step-0 RGB estimates (zero privileged state) indexed sequentially by episode
        self.vis_by_ep: list[dict[str, float]] = []
        self.vis_corrector = None
        if vis_est_json is not None:
            doc = json.loads(vis_est_json.read_text(encoding="utf-8"))
            per_ep = doc["per_episode"]
            if seed_sequence is not None:
                by_seed = {int(e["seed"]): e["vis_est"] for e in per_ep if e.get("vis_est") is not None}
                self.vis_by_ep = [by_seed[s] for s in seed_sequence]
            else:
                self.vis_by_ep = [e["vis_est"] for e in per_ep if e.get("vis_est") is not None]
            from vis_prior import VisualApproachCorrector

            self.vis_corrector = VisualApproachCorrector()

        self.metadata = {
            "schema": "evolabs.vtla.policy.v1",
            "embodiment": "ar508_o6_bimanual.v1",
            "observation_keys": [
                "observation.state",
                "prompt",
                "observation.tactile.left",
                "observation.tactile.right",
            ],
            "image_layout": "HWC",
            "action_horizon": 1,
            "model_name": model_name,
            "model_version": "s0-200hz-v1",
        }

        self._ep_counter = -1
        self._cur_ep_id: str | None = None
        self._reset_state(None, np.zeros(self.dof, dtype=np.float64))

    def _reset_state(self, ep_id: str | None, state_full: np.ndarray) -> None:
        self._cur_ep_id = ep_id
        self._q_init_full = state_full.copy()
        self._tick = 0
        self._gru_step = 0
        self._bc_h = self.bc_model.init_hidden(1, self.device)
        self._actor_h = self.ppo_actor.init_actor_hidden(1, self.device)
        self._actor_hist = torch.zeros((1, self.hist_len, ACTOR_SINGLE_DIM), device=self.device, dtype=torch.float32)
        self._q_prev_r: torch.Tensor | None = None
        self._u_prev_r: torch.Tensor | None = None
        self._u_start_r: np.ndarray | None = None
        self._u_target_r: np.ndarray | None = None
        self._prev_tac20 = torch.zeros((1, 20), device=self.device, dtype=torch.float32)
        self._prev_res_r = torch.zeros((1, 13), device=self.device, dtype=torch.float32)
        self._guard_offset = np.zeros(6, dtype=np.float64)
        self._reflex_triggers = 0

        if self.vis_corrector is not None and self.vis_by_ep and self._ep_counter >= 0:
            ve = self.vis_by_ep[min(self._ep_counter, len(self.vis_by_ep) - 1)]
            # vis_est offsets in evaluation JSON are stored in millimeters; shift_trajectory expects meters.
            u_vis_np = self.vis_corrector.shift_trajectory(
                self.u_nom_base_np,
                dx_can=float(ve["dx_can"]) * 1e-3,
                dy_can=float(ve["dy_can"]) * 1e-3,
                dx_pad=float(ve["dx_pad"]) * 1e-3,
                dy_pad=float(ve["dy_pad"]) * 1e-3,
            )
            with torch.no_grad():
                self.bc_model.u_nom.copy_(torch.from_numpy(u_vis_np).to(self.device))
        else:
            with torch.no_grad():
                self.bc_model.u_nom.copy_(torch.from_numpy(self.u_nom_base_np).to(self.device))

    def predict(self, obs: dict[str, Any]) -> np.ndarray:
        ep_id = obs.get("vtla.episode_id")
        state_full = np.asarray(obs["observation.state"], dtype=np.float64)
        if ep_id != self._cur_ep_id:
            if self._ep_counter >= 0 and self.reflex_mode != "none":
                print(f"[s1-dex-s0-200hz] ep={self._ep_counter} finished reflex_triggers={self._reflex_triggers}", flush=True)
            self._ep_counter += 1
            self._reset_state(ep_id, state_full)

        tac_right = np.asarray(obs["observation.tactile.right"], dtype=np.uint8)
        tac20_np = tactile_features_from_grid_np(tac_right)
        q_r_np = state_full[self.right_contract_idx]
        q_r = torch.tensor(q_r_np, device=self.device, dtype=torch.float32).unsqueeze(0)

        # Update frozen 28.57 Hz GRU once every `gru_stride` ticks (default 7 ticks = 35 ms).
        if (self._tick % self.gru_stride) == 0:
            tac20 = torch.tensor(tac20_np, device=self.device, dtype=torch.float32).unsqueeze(0)
            if self._q_prev_r is None:
                dq_r = torch.zeros_like(q_r)
                u_prev_r = q_r.clone()
                self._u_start_r = q_r_np.copy()
            else:
                dq_r = (q_r - self._q_prev_r) / self.ckpt_ctrl_dt_s
                u_prev_r = self._u_prev_r
                self._u_start_r = self._u_target_r.copy() if self._u_target_r is not None else q_r_np.copy()

            step_f = torch.tensor([self._gru_step * self.phase_scale], device=self.device, dtype=torch.float32)
            bc_obs = build_bc_obs_torch(q_r, dq_r, tac20, self._prev_tac20, step_f)
            u_base_r, self._bc_h = self.bc_model.step_interp(bc_obs, q_r, self._bc_h, step_f)
            a_single = build_actor_obs_single_torch(
                q_r, dq_r, u_prev_r, u_base_r, self._prev_res_r, tac20, self._prev_tac20, step_f
            )
            if self.hist_len > 1:
                if self._gru_step == 0:
                    self._actor_hist[:] = a_single.unsqueeze(1)
                else:
                    self._actor_hist = torch.roll(self._actor_hist, shifts=-1, dims=1)
                    self._actor_hist[:, -1, :] = a_single
                a_in = self._actor_hist.reshape(1, -1)
            else:
                a_in = a_single
            a_norm = torch.clamp((a_in - self.obs_norm_mean) / (self.obs_norm_std + 1e-6), -5.0, 5.0)
            with torch.no_grad():
                if self.ppo_actor.use_gru:
                    mean_act, self._actor_h = self.ppo_actor.act_deterministic_step(a_norm, self._actor_h)
                else:
                    mean_act = self.ppo_actor.act_deterministic(a_norm)
            target_res_r = self.alpha_vec * torch.tanh(mean_act)
            res_r = (1.0 - self.ema_beta_vec) * self._prev_res_r + self.ema_beta_vec * target_res_r
            u_cmd_r = torch.clamp(u_base_r + res_r, self.q_lo, self.q_hi)

            self._u_target_r = u_cmd_r[0].cpu().numpy().astype(np.float64)
            self._q_prev_r = q_r
            self._u_prev_r = u_cmd_r
            self._prev_tac20 = tac20
            self._prev_res_r = res_r
            self._gru_step += 1

        # Smooth 5 ms linear interpolation across the 35 ms GRU window
        k = (self._tick % self.gru_stride) + 1
        alpha = float(k) / float(self.gru_stride)
        u_r = self._u_start_r + alpha * (self._u_target_r - self._u_start_r)

        # Optional 5 ms causal tactile force-spike damper (pure public tactile feedback, zero GT)
        if self.reflex_mode == "peak_guard":
            # tac20_np[0:5] are normalized per-finger normal forces (clip(F_n / 35N, 0, 2.0) or log-scaled check:
            # use direct max raw taxel sum per finger / total force proxy in normalized units)
            f_fingers = tac20_np[0:5]
            f_tot = float(np.sum(f_fingers))
            # Softly back off finger flexion by up to 0.04 rad ONLY when public tactile total spikes high
            # O6_FORCE_NORM_N = 12.0 N -> sum(f_fingers) * 12.0 ≈ total right-hand normal force in N.
            # Trigger causal 5 ms damper ONLY above ~28 N (2.35 norm units, ~80% of 35 N judge limit).
            if self._gru_step >= 90 and f_tot > 2.35:
                excess = min(1.0, (f_tot - 2.35) / 0.85)
                target_off = -0.045 * excess * np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
                self._reflex_triggers += 1
            else:
                target_off = np.zeros(6, dtype=np.float64)
            self._guard_offset = 0.65 * self._guard_offset + 0.35 * target_off
            u_r = u_r.copy()
            u_r[7:] = np.clip(u_r[7:] + self._guard_offset, RIGHT_LOWER_NP[7:], RIGHT_UPPER_NP[7:])

        out = self._q_init_full.copy()
        out[self.right_contract_idx] = np.clip(u_r, RIGHT_LOWER_NP, RIGHT_UPPER_NP)
        self._tick += 1
        return out[None, :]


async def _serve_connection(ws: Any, srv: S1DexS0Server) -> None:
    await ws.send(packb(srv.metadata))
    async for raw in ws:
        obs = unpackb(raw)
        actions = srv.predict(obs)
        await ws.send(packb({"actions": np.asarray(actions, dtype=np.float64)}))


async def _run(args: argparse.Namespace) -> None:
    seeds = list(range(args.seed_base, args.seed_base + args.episodes)) if args.vis_est_json is not None else None
    srv = S1DexS0Server(
        bc_ckpt=args.bc_ckpt,
        ppo_ckpt=args.ppo_ckpt,
        contract_json=args.contract_json,
        model_name=args.model_name,
        gru_stride=args.gru_stride,
        reflex_mode=args.reflex_mode,
        vis_est_json=args.vis_est_json,
        seed_sequence=seeds,
    )
    async with websockets.serve(
        lambda ws: _serve_connection(ws, srv),
        args.host,
        args.port,
        compression=None,
        max_size=64 * 1024 * 1024,
    ):
        print(
            f"[s1-dex-s0-200hz] Listening ws://{args.host}:{args.port} "
            f"model={args.model_name} gru_stride={args.gru_stride} reflex={args.reflex_mode} "
            f"vis_est={'yes' if args.vis_est_json else 'no'}",
            flush=True,
        )
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-ckpt", type=Path, required=True)
    ap.add_argument("--ppo-ckpt", type=Path, required=True)
    ap.add_argument("--contract-json", type=Path, default=CONTRACT_JSON_DEFAULT)
    ap.add_argument("--model-name", default="dex-s0-s1-arm-e2-200hz")
    ap.add_argument("--gru-stride", type=int, default=None, help="Auto-derived from checkpoint decimation if omitted (1 for 200Hz, 7 for 28.6Hz).")
    ap.add_argument("--reflex-mode", choices=("none", "peak_guard"), default="none")
    ap.add_argument("--vis-est-json", type=Path, default=None)
    ap.add_argument("--seed-base", type=int, default=20261)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
