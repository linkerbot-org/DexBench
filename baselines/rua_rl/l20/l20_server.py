#!/usr/bin/env python3
"""Unified L20 (ar508_l20_bimanual.v1, 46-DoF, 5x12x6 tactile) Dex System 0 / RL WebSocket server.

Implements evolabs.vtla.policy.v1 at 28.57 Hz with strict per-episode isolation and zero privileged state.
Hot-pluggable slots:
  - s1_grasp_slip_recovery  -> L20S1ResidualBackend (23-DoF tactile GRU Residual PPO)
  - s5_tactile_handover     -> L20S5ResidualBackend (46-DoF bilateral tactile GRU Residual PPO)
  - s6_vbd_cup_stack        -> L20S6BimanualSkillBackend (46-DoF vision-aligned + tactile compliance)
  - s7_vbd_blind_ball_grasp -> L20S7BlindBallBackend (46-DoF blind tactile sweep-and-grasp)
  - s2..s4                  -> optional RL/skill backends (graceful hold fallback if omitted)
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import os
from pathlib import Path
import sys
from typing import Any

import msgpack
import numpy as np
import torch
import websockets

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

from l20_common import (
    CTRL_DT_S,
    LOWER_46_NP,
    RIGHT_IDX,
    RIGHT_LOWER_23_NP,
    RIGHT_UPPER_23_NP,
    S1_ACTOR_SINGLE_DIM,
    S1_MAX_EP_STEPS,
    S5_ACTOR_SINGLE_DIM,
    S5_MAX_EP_STEPS,
    UPPER_46_NP,
    build_bimanual_l20_actor_obs,
    build_single_arm_l20_actor_obs,
    tactile_features_from_grid_l20_np,
)
from l20_ppo_model import L20ResidualActorCritic
from l20_s1_vis import localize_can_and_pad_from_head_rgb
from l20_s6_skill import L20S6BimanualSkillBackend
from l20_s7_skill import L20S7BlindBallBackend
from s5_vis import localize_item_and_bin_from_head_rgb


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


def _bilinear_grid_t(grid: torch.Tensor, coords: list[float], dx: float, dy: float, t_idx: int) -> torch.Tensor:
    cmin, cmax = float(coords[0]), float(coords[-1])
    step = float(coords[1] - coords[0])
    G = len(coords)
    fx = (float(np.clip(dx, cmin, cmax)) - cmin) / step
    fy = (float(np.clip(dy, cmin, cmax)) - cmin) / step
    ix0 = int(np.clip(int(fx), 0, G - 2))
    iy0 = int(np.clip(int(fy), 0, G - 2))
    wx, wy = fx - float(ix0), fy - float(iy0)
    return (1.0 - wx) * ((1.0 - wy) * grid[ix0, iy0, t_idx] + wy * grid[ix0, iy0 + 1, t_idx]) + wx * (
        (1.0 - wy) * grid[ix0 + 1, iy0, t_idx] + wy * grid[ix0 + 1, iy0 + 1, t_idx]
    )


class L20S1ResidualBackend:
    def __init__(self, ckpt_dir: Path, ppo_path: Path | None = None, device_str: str = "cuda:0") -> None:
        self.device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        u_doc = torch.load(ckpt_dir / "u_nom_s1_l20.pt", map_location=self.device, weights_only=True)
        g_doc = torch.load(ckpt_dir / "vis_ik_grid_s1_l20.pt", map_location=self.device, weights_only=True)
        self.u_nom = u_doc["u_nom"].to(self.device, dtype=torch.float32).clone()
        self.coords = [float(c) for c in g_doc["coords"]]
        self.dq_grid = g_doc["dq_grid"].to(self.device, dtype=torch.float32)
        self.w_can = g_doc["w_can"].to(self.device, dtype=torch.float32)
        self.w_pad = g_doc["w_pad"].to(self.device, dtype=torch.float32)
        self.q_lo = torch.tensor(RIGHT_LOWER_23_NP, device=self.device).unsqueeze(0)
        self.q_hi = torch.tensor(RIGHT_UPPER_23_NP, device=self.device).unsqueeze(0)
        self.right_idx = list(RIGHT_IDX)
        self.actor = None
        if ppo_path is not None and ppo_path.is_file():
            ck = torch.load(ppo_path, map_location=self.device, weights_only=True)
            if ck.get("phase_clean_prior", True):
                pre_hand = self.u_nom[205:206, 7:].clone()
                self.u_nom[205:480, 7:] = torch.minimum(self.u_nom[205:480, 7:], pre_hand)
            self.hist_len = int(ck.get("hist_len", 2))
            self.alpha_vec = torch.tensor(ck["alpha_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.ema_beta_vec = torch.tensor(ck["ema_beta_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.obs_mean = torch.tensor(ck["actor_obs_mean"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.obs_std = torch.tensor(ck["actor_obs_std"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.actor = L20ResidualActorCritic(
                actor_dim=int(ck["actor_dim"]),
                critic_dim=int(ck["critic_dim"]),
                act_dim=int(ck.get("act_dim", 23)),
                arm_dim=int(ck.get("arm_dim", 7)),
                hidden_dim=int(ck.get("hidden_dim", 320)),
                use_gru=bool(ck.get("use_gru", True)),
                gru_hidden=int(ck.get("gru_hidden", 256)),
            ).to(self.device)
            self.actor.load_state_dict(ck["state_dict"])
            self.actor.eval()
            print(f"[L20-S1] Loaded PPO {ppo_path.name} iter={ck.get('iteration')}", flush=True)
        else:
            print("[L20-S1] No PPO checkpoint provided; running vision-aligned u_nom prior only", flush=True)

    def new_episode(self) -> "L20S1Episode":
        return L20S1Episode(self)


class L20S1Episode:
    def __init__(self, b: L20S1ResidualBackend) -> None:
        self.b = b
        self.q_init_pub: np.ndarray | None = None
        self.dx_can = self.dy_can = self.dx_pad = self.dy_pad = 0.0
        self.vis_done = False
        self.q_prev_r: torch.Tensor | None = None
        self.u_prev_r: torch.Tensor | None = None
        self.prev_tac20 = torch.zeros((1, 20), device=b.device)
        self.prev_res_r = torch.zeros((1, 23), device=b.device)
        self.local_step = 0
        if b.actor is not None:
            self.actor_h = b.actor.init_actor_hidden(1, b.device)
            self.actor_hist = torch.zeros((1, b.hist_len, S1_ACTOR_SINGLE_DIM), device=b.device)
        else:
            self.actor_h = None
            self.actor_hist = None

    @torch.no_grad()
    def step(self, obs: dict[str, Any]) -> np.ndarray:
        b = self.b
        q_pub = np.asarray(obs["observation.state"], dtype=np.float64)
        if self.q_init_pub is None:
            self.q_init_pub = q_pub.copy()
        if not self.vis_done:
            head = obs.get("observation.images.head_left")
            if head is not None and float(np.asarray(head, dtype=np.float32).mean()) > 20.0:
                est = localize_can_and_pad_from_head_rgb(np.asarray(head))
                self.dx_can, self.dy_can = est["dx_can"], est["dy_can"]
                self.dx_pad, self.dy_pad = est["dx_pad"], est["dy_pad"]
                self.vis_done = True
                print(f"[L20-S1] vis_est can=({self.dx_can*1e3:+.1f},{self.dy_can*1e3:+.1f})mm pad=({self.dx_pad*1e3:+.1f},{self.dy_pad*1e3:+.1f})mm", flush=True)
            elif self.local_step >= 2:
                self.vis_done = True

        t_idx = min(self.local_step, int(b.u_nom.shape[0]) - 1)
        u_base_r = b.u_nom[t_idx : t_idx + 1].clone()
        dx = float(b.w_can[t_idx].item()) * self.dx_can + float(b.w_pad[t_idx].item()) * self.dx_pad
        dy = float(b.w_can[t_idx].item()) * self.dy_can + float(b.w_pad[t_idx].item()) * self.dy_pad
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            u_base_r[0, :7] = torch.clamp(u_base_r[0, :7] + _bilinear_grid_t(b.dq_grid, b.coords, dx, dy, t_idx), b.q_lo[0, :7], b.q_hi[0, :7])

        if b.actor is not None:
            tac_r = obs.get("observation.tactile.right")
            tac20 = torch.tensor(tactile_features_from_grid_l20_np(tac_r) if tac_r is not None else np.zeros(20, np.float32), device=b.device).unsqueeze(0)
            q_r = torch.tensor(q_pub[b.right_idx], device=b.device, dtype=torch.float32).unsqueeze(0)
            dq_r = torch.zeros_like(q_r) if self.q_prev_r is None else (q_r - self.q_prev_r) / CTRL_DT_S
            u_prev_r = q_r.clone() if self.u_prev_r is None else self.u_prev_r
            a_single = build_single_arm_l20_actor_obs(
                q_r, dq_r, u_prev_r, u_base_r, self.prev_res_r, tac20, self.prev_tac20,
                torch.tensor([self.local_step], device=b.device), S1_MAX_EP_STEPS,
            )
            if b.hist_len > 1:
                if self.local_step == 0:
                    self.actor_hist[:] = a_single.unsqueeze(1)
                else:
                    self.actor_hist = torch.roll(self.actor_hist, shifts=-1, dims=1)
                    self.actor_hist[:, -1, :] = a_single
                a_in = self.actor_hist.reshape(1, -1)
            else:
                a_in = a_single
            a_norm = torch.clamp((a_in - b.obs_mean) / (b.obs_std + 1e-6), -5.0, 5.0)
            mean_act, self.actor_h = b.actor.act_deterministic_step(a_norm, self.actor_h)
            res_r = (1.0 - b.ema_beta_vec) * self.prev_res_r + b.ema_beta_vec * (b.alpha_vec * torch.tanh(mean_act))
            u_cmd_r = torch.clamp(u_base_r + res_r, b.q_lo, b.q_hi)
            self.q_prev_r, self.u_prev_r, self.prev_tac20, self.prev_res_r = q_r, u_cmd_r, tac20, res_r
        else:
            u_cmd_r = torch.clamp(u_base_r, b.q_lo, b.q_hi)

        out = self.q_init_pub.copy()
        out[b.right_idx] = u_cmd_r[0].cpu().numpy().astype(np.float64)
        self.local_step += 1
        return out


class L20S5ResidualBackend:
    def __init__(self, ckpt_dir: Path, ppo_path: Path | None = None, device_str: str = "cuda:0") -> None:
        self.device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        u_doc = torch.load(ckpt_dir / "u_nom_s5_l20.pt", map_location=self.device, weights_only=True)
        g_doc = torch.load(ckpt_dir / "vis_ik_grid_s5_l20.pt", map_location=self.device, weights_only=True)
        self.u_nom = u_doc["u_nom"].to(self.device, dtype=torch.float32).clone()
        self.coords = [float(c) for c in g_doc["coords"]]
        self.dq_L = g_doc["dq_grid_L"].to(self.device, dtype=torch.float32)
        self.dq_R = g_doc["dq_grid_R"].to(self.device, dtype=torch.float32)
        self.w_item_L = g_doc["w_item_L"].to(self.device, dtype=torch.float32)
        self.w_bin_R = g_doc["w_bin_R"].to(self.device, dtype=torch.float32)
        self.q_lo = torch.tensor(LOWER_46_NP, device=self.device).unsqueeze(0)
        self.q_hi = torch.tensor(UPPER_46_NP, device=self.device).unsqueeze(0)
        self.actor = None
        if ppo_path is not None and ppo_path.is_file():
            ck = torch.load(ppo_path, map_location=self.device, weights_only=True)
            self.hist_len = int(ck.get("hist_len", 2))
            self.alpha_vec = torch.tensor(ck["alpha_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.ema_beta_vec = torch.tensor(ck["ema_beta_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.obs_mean = torch.tensor(ck["actor_obs_mean"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.obs_std = torch.tensor(ck["actor_obs_std"], device=self.device, dtype=torch.float32).unsqueeze(0)
            self.actor = L20ResidualActorCritic(
                actor_dim=int(ck["actor_dim"]),
                critic_dim=int(ck["critic_dim"]),
                act_dim=int(ck.get("act_dim", 46)),
                arm_dim=int(ck.get("arm_dim", 14)),
                hidden_dim=int(ck.get("hidden_dim", 320)),
                use_gru=bool(ck.get("use_gru", True)),
                gru_hidden=int(ck.get("gru_hidden", 256)),
            ).to(self.device)
            self.actor.load_state_dict(ck["state_dict"])
            self.actor.eval()
            print(f"[L20-S5] Loaded PPO {ppo_path.name} iter={ck.get('iteration')}", flush=True)
        else:
            print("[L20-S5] No PPO checkpoint provided; running vision-aligned u_nom prior only", flush=True)

    def new_episode(self) -> "L20S5Episode":
        return L20S5Episode(self)


class L20S5Episode:
    def __init__(self, b: L20S5ResidualBackend) -> None:
        self.b = b
        self.item_dx = self.item_dy = self.bin_dx = self.bin_dy = 0.0
        self.vis_done = False
        self.q_prev: torch.Tensor | None = None
        self.u_prev: torch.Tensor | None = None
        self.prev_tac_l = torch.zeros((1, 20), device=b.device)
        self.prev_tac_r = torch.zeros((1, 20), device=b.device)
        self.prev_res = torch.zeros((1, 46), device=b.device)
        self.local_step = 0
        if b.actor is not None:
            self.actor_h = b.actor.init_actor_hidden(1, b.device)
            self.actor_hist = torch.zeros((1, b.hist_len, S5_ACTOR_SINGLE_DIM), device=b.device)
        else:
            self.actor_h = None
            self.actor_hist = None

    @torch.no_grad()
    def step(self, obs: dict[str, Any]) -> np.ndarray:
        b = self.b
        q_pub = np.asarray(obs["observation.state"], dtype=np.float64)
        if not self.vis_done:
            head = obs.get("observation.images.head_left")
            if head is not None and float(np.asarray(head, dtype=np.float32).mean()) > 20.0:
                est = localize_item_and_bin_from_head_rgb(np.asarray(head))
                self.item_dx, self.item_dy = est["item_dx"], est["item_dy"]
                self.bin_dx, self.bin_dy = est["bin_dx"], est["bin_dy"]
                self.vis_done = True
                print(
                    f"[L20-S5] vis_est item=({self.item_dx*1e3:+.1f},{self.item_dy*1e3:+.1f})mm "
                    f"bin=({self.bin_dx*1e3:+.1f},{self.bin_dy*1e3:+.1f})mm",
                    flush=True,
                )
            elif self.local_step >= 2:
                self.vis_done = True

        t_idx = min(self.local_step, int(b.u_nom.shape[0]) - 1)
        u_base = b.u_nom[t_idx : t_idx + 1].clone()
        wl = float(b.w_item_L[t_idx].item())
        wr = float(b.w_bin_R[t_idx].item())
        if wl > 1e-6 and (abs(self.item_dx) > 1e-6 or abs(self.item_dy) > 1e-6):
            u_base[0, 0:7] += wl * _bilinear_grid_t(b.dq_L, b.coords, self.item_dx, self.item_dy, t_idx)
        if wr > 1e-6 and (abs(self.bin_dx) > 1e-6 or abs(self.bin_dy) > 1e-6):
            u_base[0, 7:14] += wr * _bilinear_grid_t(b.dq_R, b.coords, self.bin_dx, self.bin_dy, t_idx)

        if b.actor is not None:
            tl = obs.get("observation.tactile.left")
            tr = obs.get("observation.tactile.right")
            tac_l = torch.tensor(tactile_features_from_grid_l20_np(tl) if tl is not None else np.zeros(20, np.float32), device=b.device).unsqueeze(0)
            tac_r = torch.tensor(tactile_features_from_grid_l20_np(tr) if tr is not None else np.zeros(20, np.float32), device=b.device).unsqueeze(0)
            q_t = torch.tensor(q_pub, device=b.device, dtype=torch.float32).unsqueeze(0)
            dq_t = torch.zeros_like(q_t) if self.q_prev is None else (q_t - self.q_prev) / CTRL_DT_S
            u_prev_t = q_t.clone() if self.u_prev is None else self.u_prev
            a_single = build_bimanual_l20_actor_obs(
                q_t, dq_t, u_prev_t, u_base, self.prev_res,
                tac_l, tac_r, self.prev_tac_l, self.prev_tac_r,
                torch.tensor([self.local_step], device=b.device), S5_MAX_EP_STEPS,
            )
            if b.hist_len > 1:
                if self.local_step == 0:
                    self.actor_hist[:] = a_single.unsqueeze(1)
                else:
                    self.actor_hist = torch.roll(self.actor_hist, shifts=-1, dims=1)
                    self.actor_hist[:, -1, :] = a_single
                a_in = self.actor_hist.reshape(1, -1)
            else:
                a_in = a_single
            a_norm = torch.clamp((a_in - b.obs_mean) / (b.obs_std + 1e-5), -5.0, 5.0)
            mean_act, self.actor_h = b.actor.act_deterministic_step(a_norm, self.actor_h)
            res = (1.0 - b.ema_beta_vec) * self.prev_res + b.ema_beta_vec * (b.alpha_vec * torch.tanh(mean_act))
            u_cmd = torch.clamp(u_base + res, b.q_lo, b.q_hi)
            self.q_prev, self.u_prev, self.prev_tac_l, self.prev_tac_r, self.prev_res = q_t, u_cmd, tac_l, tac_r, res
        else:
            u_cmd = torch.clamp(u_base, b.q_lo, b.q_hi)

        self.local_step += 1
        return u_cmd[0].cpu().numpy().astype(np.float64)


class L20ServerApp:
    def __init__(
        self,
        ckpt_dir: Path,
        s1_ppo: Path | None,
        s5_ppo: Path | None,
        device: str,
        model_name: str = "rua-rl-offline-l20",
        model_version: str = "l20-v1.0",
    ) -> None:
        self.s1 = L20S1ResidualBackend(ckpt_dir, s1_ppo, device) if (ckpt_dir / "u_nom_s1_l20.pt").is_file() else None
        self.s5 = L20S5ResidualBackend(ckpt_dir, s5_ppo, device) if (ckpt_dir / "u_nom_s5_l20.pt").is_file() else None
        self.s6 = L20S6BimanualSkillBackend(ckpt_dir) if (ckpt_dir / "u_nom_s6_l20.pt").is_file() else None
        self.s7 = L20S7BlindBallBackend()
        self.sessions: dict[str, tuple[str, Any]] = {}
        self.metadata_bytes = packb(
            {
                "schema": "evolabs.vtla.policy.v1",
                "embodiment": "ar508_l20_bimanual.v1",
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
                "model_name": model_name,
                "model_version": model_version,
            }
        )

    def _get_or_init(self, obs: dict[str, Any], conn_id: int) -> tuple[str, Any]:
        ep_id = str(obs.get("vtla.episode_id") or obs.get("episode_id") or f"conn-{conn_id}")
        step_idx = int(obs.get("vtla.step", 0))
        task_id = str(obs.get("task_id") or "") or route_task(str(obs.get("prompt") or ""))
        if ep_id not in self.sessions or step_idx == 0:
            if task_id == "s1_grasp_slip_recovery" and self.s1 is not None:
                sess = self.s1.new_episode()
            elif task_id == "s5_tactile_handover" and self.s5 is not None:
                sess = self.s5.new_episode()
            elif task_id == "s6_vbd_cup_stack" and self.s6 is not None:
                sess = self.s6.new_episode()
            elif task_id == "s7_vbd_blind_ball_grasp":
                sess = self.s7.new_episode()
            else:
                sess = None
            self.sessions[ep_id] = (task_id, sess)
            if len(self.sessions) > 64:
                oldest = next(iter(self.sessions))
                if oldest != ep_id:
                    self.sessions.pop(oldest, None)
            print(f"[L20-SRV] New episode={ep_id} task={task_id} handler={type(sess).__name__ if sess else 'HOLD'}", flush=True)
        return self.sessions[ep_id]

    async def handle(self, ws) -> None:
        await ws.send(self.metadata_bytes)
        async for raw in ws:
            msg = unpackb(raw)
            if isinstance(msg, dict) and msg.get("cmd") == "reset":
                self.sessions.clear()
                await ws.send(packb({"ok": True}))
                continue
            task_id, sess = self._get_or_init(msg, id(ws))
            if sess is not None:
                act = sess.step(msg)
            else:
                act = np.asarray(msg["observation.state"], dtype=np.float64)
            await ws.send(packb({"actions": np.asarray(act, dtype=np.float64)[None, :]}))


async def _run(args: argparse.Namespace) -> None:
    app = L20ServerApp(
        args.ckpt_dir,
        args.s1_ppo,
        args.s5_ppo,
        args.device,
        model_name=args.model_name,
        model_version=args.model_version,
    )
    async with websockets.serve(app.handle, args.host, args.port, compression=None, max_size=64 * 1024 * 1024):
        print(f"[L20-SRV] Listening on ws://{args.host}:{args.port} model={args.model_name}", flush=True)
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("VTLA_PORT", "8000")))
    ap.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("L20_CKPT_DIR", str(_HERE / "checkpoints"))))
    ap.add_argument("--s1-ppo", type=Path, default=Path(os.environ["L20_S1_PPO"]) if os.environ.get("L20_S1_PPO") else None)
    ap.add_argument("--s5-ppo", type=Path, default=Path(os.environ["L20_S5_PPO"]) if os.environ.get("L20_S5_PPO") else None)
    ap.add_argument("--no-ppo", action="store_true", help="Disable auto-loading s1_l20_best.pt / s5_l20_best.pt from --ckpt-dir")
    ap.add_argument("--device", default=os.environ.get("VTLA_DEVICE", "cuda:0"))
    ap.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "rua-rl-offline-l20"))
    ap.add_argument("--model-version", default=os.environ.get("MODEL_VERSION", "l20-v1.0"))
    args = ap.parse_args()
    if not args.no_ppo:
        if args.s1_ppo is None and (args.ckpt_dir / "s1_l20_best.pt").is_file():
            args.s1_ppo = args.ckpt_dir / "s1_l20_best.pt"
        if args.s5_ppo is None and (args.ckpt_dir / "s5_l20_best.pt").is_file():
            args.s5_ppo = args.ckpt_dir / "s5_l20_best.pt"
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
