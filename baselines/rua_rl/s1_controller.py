"""Standalone 28.57 Hz S1 Arm E2 controller (zero simulator imports).

Runs over the evolabs.vtla.policy.v1 WebSocket contract:
  - Step-0 public head_left RGB (upscaled 384x384 -> 2592x1600) -> (dx_can, dy_can, dx_pad, dy_pad)
  - Public AR5-08 kinematics IK delta table (vis_ik_grid_s1.pt, bilinear lookup)
  - Frozen BCBasePolicy nominal prior (pure_nom + phase_clean_prior)
  - Frozen GRU Tactile Residual PPO (Arm E2: ema_beta_arm=0.10, ema_beta_hand=0.35, hist_len=2)
  - ZERO privileged simulator state, ZERO seed access.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, label
import torch

_T_WB_OPT = np.array(
    [
        [-0.005388727468764595, -0.7821814960188387, 0.623027342017988, 0.08833284303536819],
        [-0.9998191861058604, -0.007147619040686847, -0.01762119850249919, -0.010459032834170835],
        [0.018236137499006076, -0.6230096458545252, -0.7820015501655586, 0.23787696137083214],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_R_WO = _T_WB_OPT[:3, :3]
_T_WO = np.array([0.0637, 0.719, 1.45104], dtype=np.float64) + _T_WB_OPT[:3, 3]
_FX = 1777.817011455608
_FY = 1777.817011455608
_CX = 1296.586441040039
_CY = 785.1794815063477
_CAN_NOM = np.array([0.56835008, 0.23431438, 1.02119219], dtype=np.float64)
_PAD_NOM = np.array([0.52069807, 0.74336177, 0.97519219], dtype=np.float64)
_Z_CAN_LID = float(_CAN_NOM[2] + 0.049)
_Z_PAD_TOP = float(_PAD_NOM[2] - 0.0065)


def _backproject_to_z(u: float, v: float, z_plane: float) -> np.ndarray:
    d_world = _R_WO @ np.array([(u - _CX) / _FX, (v - _CY) / _FY, 1.0], dtype=np.float64)
    s = (z_plane - _T_WO[2]) / d_world[2]
    return _T_WO + s * d_world


def localize_can_and_pad_from_head_rgb(rgb_hwc: np.ndarray) -> dict[str, float]:
    """Estimate (dx_can, dy_can, dx_pad, dy_pad) in meters from public head RGB.

    Images smaller than native 2592x1600 (e.g. 384x384 WebSocket frames) are bilinearly
    upscaled so morphological kernels and pixel-count gates match native calibration (~0.2-0.3 mm diff).
    """
    arr = np.asarray(rgb_hwc)
    if arr.ndim != 3:
        return {"dx_can": 0.0, "dy_can": 0.0, "dx_pad": 0.0, "dy_pad": 0.0, "lid_px": 0.0, "pad_px": 0.0}
    if arr.shape[0] != 1600 or arr.shape[1] != 2592:
        arr = np.asarray(Image.fromarray(arr).convert("RGB").resize((2592, 1600), Image.BILINEAR))

    roi_c = arr[750:1150, 2150:2580].astype(np.float32)
    Rc, Gc, Bc = roi_c[:, :, 0], roi_c[:, :, 1], roi_c[:, :, 2]
    is_lid = binary_opening(
        (np.abs(Rc - Gc) < 18.0) & (Gc - Bc > 15.0) & (Rc > 45.0) & (Rc < 165.0) & (Bc > 18.0),
        iterations=2,
    )
    lbl_c, n_c = label(is_lid)
    dx_can, dy_can, lid_px = 0.0, 0.0, 0
    if n_c > 0:
        best_c = int(np.argmax(np.bincount(lbl_c.ravel())[1:])) + 1
        yl, xl = np.where(binary_fill_holes(lbl_c == best_c))
        lid_px = int(len(xl))
        if lid_px >= 500:
            p_can = _backproject_to_z(2150.0 + float(xl.mean()), 750.0 + float(yl.mean()), _Z_CAN_LID)
            dx_can = float(np.clip(p_can[0] - _CAN_NOM[0], -0.022, 0.022))
            dy_can = float(np.clip(p_can[1] - _CAN_NOM[1], -0.022, 0.022))

    roi_p = arr[850:1450, 900:1500].astype(np.float32)
    Rp, Gp, Bp = roi_p[:, :, 0], roi_p[:, :, 1], roi_p[:, :, 2]
    is_pad = binary_closing((Bp > Rp + 10.0) & (Bp > 45.0) & (Rp < 95.0), iterations=4)
    lbl_p, n_p = label(is_pad)
    dx_pad, dy_pad, pad_px = 0.0, 0.0, 0
    if n_p > 0:
        best_p = int(np.argmax(np.bincount(lbl_p.ravel())[1:])) + 1
        yp, xp = np.where(binary_fill_holes(lbl_p == best_p))
        pad_px = int(len(xp))
        if pad_px >= 2000:
            p_pad = _backproject_to_z(900.0 + float(xp.mean()), 850.0 + float(yp.mean()), _Z_PAD_TOP)
            dx_pad = float(np.clip(p_pad[0] - _PAD_NOM[0], -0.018, 0.018))
            dy_pad = float(np.clip(p_pad[1] - _PAD_NOM[1], -0.018, 0.018))

    return {
        "dx_can": dx_can,
        "dy_can": dy_can,
        "dx_pad": dx_pad,
        "dy_pad": dy_pad,
        "lid_px": float(lid_px),
        "pad_px": float(pad_px),
    }


def _build_actor_obs_single_torch(
    q_r: torch.Tensor,
    dq_r: torch.Tensor,
    u_prev_r: torch.Tensor,
    u_base_r: torch.Tensor,
    prev_res_r: torch.Tensor,
    tac20: torch.Tensor,
    prev_tac20: torch.Tensor,
    step_idx: torch.Tensor,
    max_ep_steps: int,
) -> torch.Tensor:
    q_err = torch.clamp(u_prev_r - q_r, -1.0, 1.0)
    dtac = torch.clamp(
        torch.cat([tac20[:, 0:5] - prev_tac20[:, 0:5], tac20[:, 10:15] - prev_tac20[:, 10:15]], dim=-1),
        -2.0,
        2.0,
    )
    f_tot = tac20[:, 0:5].sum(dim=-1, keepdim=True) / 3.0
    n_pads = tac20[:, 5:10].sum(dim=-1, keepdim=True) / 5.0
    mean_row_c = (tac20[:, 10:15] * tac20[:, 5:10]).sum(dim=-1, keepdim=True) / torch.clamp(
        tac20[:, 5:10].sum(dim=-1, keepdim=True), min=1.0
    )
    summary3 = torch.cat([f_tot, n_pads, mean_row_c], dim=-1)
    t_norm = torch.clamp(step_idx.float() / float(max_ep_steps), 0.0, 1.2).unsqueeze(-1)
    return torch.cat(
        [q_r, torch.clamp(dq_r, -4.0, 4.0) / 2.0, q_err, u_base_r, prev_res_r, tac20, dtac, summary3, t_norm],
        dim=-1,
    )


class S1ArmE2Backend:
    """Shared frozen weights for S1 Arm E2 (28.57 Hz)."""

    def __init__(self, s1_src_dir: Path, ckpt_dir: Path, ppo_rel: str, device_str: str) -> None:
        if str(s1_src_dir) not in sys.path:
            sys.path.insert(0, str(s1_src_dir))
        from bc_base import BCBasePolicy
        from features import (
            ACTOR_SINGLE_DIM,
            CTRL_DT_S,
            MAX_EP_STEPS,
            RIGHT_IDX,
            RIGHT_LOWER_NP,
            RIGHT_UPPER_NP,
            build_bc_obs_torch,
            tactile_features_from_grid_np,
        )
        from ppo_model import ResidualActorCritic

        self.CTRL_DT_S = float(CTRL_DT_S)
        self.MAX_EP_STEPS = int(MAX_EP_STEPS)
        self.ACTOR_SINGLE_DIM = int(ACTOR_SINGLE_DIM)
        self.RIGHT_IDX = list(RIGHT_IDX)
        self._build_bc_obs_torch = build_bc_obs_torch
        self._tactile_features_from_grid_np = tactile_features_from_grid_np
        self.device = torch.device(
            device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )

        bc_path = ckpt_dir / "bc_base_heavy.pt"
        ppo_path = ckpt_dir / ppo_rel
        grid_path = ckpt_dir / "vis_ik_grid_s1.pt"

        bc_doc = torch.load(bc_path, map_location=self.device, weights_only=True)
        self.bc_model = BCBasePolicy(
            obs_dim=int(bc_doc["obs_dim"]),
            hidden_dim=int(bc_doc["hidden_dim"]),
            act_dim=int(bc_doc["act_dim"]),
            nom_len=int(bc_doc.get("nom_len", MAX_EP_STEPS)),
        ).to(self.device)
        self.bc_model.load_state_dict(bc_doc["state_dict"])

        ppo_doc = torch.load(ppo_path, map_location=self.device, weights_only=True)
        if ppo_doc.get("pure_nom", False):
            self.bc_model.max_delta.zero_()
        if ppo_doc.get("phase_clean_prior", False):
            pre_hand = self.bc_model.u_nom[185:186, 7:].clone()
            self.bc_model.u_nom[185:540, 7:] = torch.minimum(self.bc_model.u_nom[185:540, 7:], pre_hand)
        self.bc_model.eval()
        self.u_nom_base = self.bc_model.u_nom.detach().clone()

        self.hist_len = int(ppo_doc.get("hist_len", 1))
        self.mask_tactile = bool(ppo_doc.get("mask_tactile", False))
        self.vision_align = bool(ppo_doc.get("vision_align", False))
        if "ema_beta_vec" in ppo_doc:
            self.ema_beta_vec = torch.tensor(ppo_doc["ema_beta_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        else:
            self.ema_beta_vec = torch.full((1, 13), float(ppo_doc.get("ema_beta", 1.0)), device=self.device, dtype=torch.float32)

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

        gdoc = torch.load(grid_path, map_location=self.device, weights_only=True)
        self.grid_coords = [float(c) for c in gdoc["coords"]]
        self.dq_grid = gdoc["dq_grid"].to(self.device, dtype=torch.float32)  # (G, G, T, 7)
        self.w_can = gdoc["w_can"].to(self.device, dtype=torch.float32)      # (T,)
        self.w_pad = gdoc["w_pad"].to(self.device, dtype=torch.float32)      # (T,)
        self.grid_c0 = self.grid_coords[0]
        self.grid_c1 = self.grid_coords[-1]
        self.grid_step = self.grid_coords[1] - self.grid_coords[0]
        self.grid_g = len(self.grid_coords)
        print(
            f"[S1ArmE2Backend] Loaded S1 Arm E2 (iter={ppo_doc.get('iteration')}, "
            f"hist={self.hist_len}, vis={self.vision_align}, dev={self.device})",
            flush=True,
        )

    def lookup_arm_delta(self, dx_can: float, dy_can: float, dx_pad: float, dy_pad: float) -> torch.Tensor:
        T = int(self.u_nom_base.shape[0])
        dx_t = torch.clamp(self.w_can * float(dx_can) + self.w_pad * float(dx_pad), self.grid_c0, self.grid_c1)
        dy_t = torch.clamp(self.w_can * float(dy_can) + self.w_pad * float(dy_pad), self.grid_c0, self.grid_c1)
        fx = (dx_t - self.grid_c0) / self.grid_step
        fy = (dy_t - self.grid_c0) / self.grid_step
        ix0 = torch.clamp(fx.long(), 0, self.grid_g - 2)
        iy0 = torch.clamp(fy.long(), 0, self.grid_g - 2)
        wx = (fx - ix0.float()).unsqueeze(-1)
        wy = (fy - iy0.float()).unsqueeze(-1)
        t_idx = torch.arange(T, device=self.device, dtype=torch.long)
        d00 = self.dq_grid[ix0, iy0, t_idx]
        d10 = self.dq_grid[ix0 + 1, iy0, t_idx]
        d01 = self.dq_grid[ix0, iy0 + 1, t_idx]
        d11 = self.dq_grid[ix0 + 1, iy0 + 1, t_idx]
        return (1.0 - wx) * ((1.0 - wy) * d00 + wy * d01) + wx * ((1.0 - wy) * d10 + wy * d11)

    def new_episode(self) -> S1ArmE2Episode:
        return S1ArmE2Episode(self)


class S1ArmE2Episode:
    """Isolated per-episode state for S1 Arm E2."""

    def __init__(self, backend: S1ArmE2Backend) -> None:
        self.b = backend
        self.q_init_pub: np.ndarray | None = None
        self.u_nom_ep: torch.Tensor = backend.u_nom_base.clone()
        self.vis_done: bool = False
        self.vis_est: dict[str, float] | None = None
        self.q_prev_r: torch.Tensor | None = None
        self.u_prev_r: torch.Tensor | None = None
        self.prev_tac20 = torch.zeros((1, 20), device=backend.device, dtype=torch.float32)
        self.prev_res_r = torch.zeros((1, 13), device=backend.device, dtype=torch.float32)
        self.bc_h = backend.bc_model.init_hidden(1, backend.device)
        self.actor_h = backend.ppo_actor.init_actor_hidden(1, backend.device)
        self.actor_hist = torch.zeros((1, backend.hist_len, backend.ACTOR_SINGLE_DIM), device=backend.device, dtype=torch.float32)
        self.local_step = 0

    @torch.no_grad()
    def step(self, obs: dict[str, Any]) -> np.ndarray:
        q_pub = np.asarray(obs["observation.state"], dtype=np.float64)
        if self.q_init_pub is None:
            self.q_init_pub = q_pub.copy()

        # Run step-0 public head RGB visual alignment once (wait up to 2 frames if RTX head frame is still dark)
        if self.b.vision_align and not self.vis_done:
            head_img = obs.get("observation.images.head_left")
            if head_img is not None:
                est = localize_can_and_pad_from_head_rgb(head_img)
                if est["pad_px"] >= 2000 or self.local_step >= 2:
                    self.vis_est = est
                    dq = self.b.lookup_arm_delta(est["dx_can"], est["dy_can"], est["dx_pad"], est["dy_pad"])
                    self.u_nom_ep = self.b.u_nom_base.clone()
                    self.u_nom_ep[:, :7] = self.u_nom_ep[:, :7] + dq
                    self.vis_done = True
                    print(
                        f"[S1ArmE2] vis_est can=({est['dx_can']*1000:+.1f},{est['dy_can']*1000:+.1f})mm "
                        f"pad=({est['dx_pad']*1000:+.1f},{est['dy_pad']*1000:+.1f})mm "
                        f"px=({int(est['lid_px'])},{int(est['pad_px'])})",
                        flush=True,
                    )
            elif self.local_step >= 2:
                self.vis_done = True

        tac_r = obs.get("observation.tactile.right")
        if self.b.mask_tactile or tac_r is None:
            tac20_np = np.zeros(20, dtype=np.float32)
        else:
            tac20_np = self.b._tactile_features_from_grid_np(tac_r)
        tac20 = torch.tensor(tac20_np, device=self.b.device, dtype=torch.float32).unsqueeze(0)

        q_r = torch.tensor(q_pub[self.b.RIGHT_IDX], device=self.b.device, dtype=torch.float32).unsqueeze(0)
        if self.q_prev_r is None:
            dq_r = torch.zeros_like(q_r)
            u_prev_r = q_r.clone()
        else:
            dq_r = (q_r - self.q_prev_r) / self.b.CTRL_DT_S
            u_prev_r = self.u_prev_r

        step_t = torch.tensor([self.local_step], device=self.b.device, dtype=torch.long)

        # Evaluate BC prior using episode-specific visually aligned u_nom
        bc_obs = self.b._build_bc_obs_torch(q_r, dq_r, tac20, self.prev_tac20, step_t)
        self.b.bc_model.u_nom.copy_(self.u_nom_ep)
        u_base_r, self.bc_h = self.b.bc_model.step(bc_obs, q_r, self.bc_h, step_t)

        a_single = _build_actor_obs_single_torch(
            q_r, dq_r, u_prev_r, u_base_r, self.prev_res_r, tac20, self.prev_tac20, step_t, self.b.MAX_EP_STEPS
        )
        if self.b.hist_len > 1:
            if self.local_step == 0:
                self.actor_hist[:] = a_single.unsqueeze(1)
            else:
                self.actor_hist = torch.roll(self.actor_hist, shifts=-1, dims=1)
                self.actor_hist[:, -1, :] = a_single
            a_in = self.actor_hist.reshape(1, -1)
        else:
            a_in = a_single

        a_norm = torch.clamp((a_in - self.b.obs_norm_mean) / (self.b.obs_norm_std + 1e-6), -5.0, 5.0)
        if self.b.ppo_actor.use_gru:
            mean_act, self.actor_h = self.b.ppo_actor.act_deterministic_step(a_norm, self.actor_h)
        else:
            mean_act = self.b.ppo_actor.act_deterministic(a_norm)

        target_res_r = self.b.alpha_vec * torch.tanh(mean_act)
        res_r = (1.0 - self.b.ema_beta_vec) * self.prev_res_r + self.b.ema_beta_vec * target_res_r
        u_cmd_r = torch.clamp(u_base_r + res_r, self.b.q_lo, self.b.q_hi)

        u_next_pub = self.q_init_pub.copy()
        u_next_pub[self.b.RIGHT_IDX] = u_cmd_r[0].cpu().numpy().astype(np.float64)

        self.q_prev_r = q_r
        self.u_prev_r = u_cmd_r
        self.prev_tac20 = tac20
        self.prev_res_r = res_r
        self.local_step += 1
        return u_next_pub
