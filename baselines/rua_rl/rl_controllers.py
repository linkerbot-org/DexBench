"""Generic standalone 28.57 Hz Residual PPO inference backends (zero simulator imports).

Supports:
  - SingleArmResidualBackend (13-DoF right arm+hand: S2, S3)
  - BimanualResidualBackend  (26-DoF dual arm+hand: S4, S5)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE.parent
_S1_CANDIDATES = [
    *(Path(p) for p in [os.environ.get("VTLA_S1_SRC", "").strip()] if p),
    _REPO_ROOT / "envs" / "s1_dex_s0_vec",
    _HERE.parent / "s1_dex_s0_vec",
    _HERE.parent / "vtla-s1-residual-ppo",
]
for _cand in _S1_CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from features import RIGHT_IDX, RIGHT_LOWER_NP, RIGHT_UPPER_NP, tactile_features_from_grid_np
from ppo_model import ResidualActorCritic

LOWER_26_NP = np.array([-3.107, -2.094, -3.107, -1.047, -3.107, -0.96, -0.96] * 2 + [0.0] * 12, dtype=np.float32)
UPPER_26_NP = np.array([3.107, 2.094, 3.107, 2.531, 3.107, 0.96, 0.96] * 2 + [0.58, 1.36, 1.60, 1.60, 1.60, 1.60] * 2, dtype=np.float32)


def _bilinear_grid_np(grid: torch.Tensor, coords: list[float], dx: float, dy: float, t_idx: int) -> torch.Tensor:
    cmin, cmax = float(coords[0]), float(coords[-1])
    step = float(coords[1] - coords[0])
    G = len(coords)
    dxc = float(np.clip(dx, cmin, cmax))
    dyc = float(np.clip(dy, cmin, cmax))
    fx = (dxc - cmin) / step
    fy = (dyc - cmin) / step
    ix0 = int(np.clip(int(fx), 0, G - 2))
    iy0 = int(np.clip(int(fy), 0, G - 2))
    wx = fx - float(ix0)
    wy = fy - float(iy0)
    d00 = grid[ix0, iy0, t_idx]
    d10 = grid[ix0 + 1, iy0, t_idx]
    d01 = grid[ix0, iy0 + 1, t_idx]
    d11 = grid[ix0 + 1, iy0 + 1, t_idx]
    return (1.0 - wx) * ((1.0 - wy) * d00 + wy * d01) + wx * ((1.0 - wy) * d10 + wy * d11)


def _tac_sum3(tac: torch.Tensor) -> torch.Tensor:
    f_tot = tac[:, 0:5].sum(dim=-1, keepdim=True) / 3.0
    n_pads = tac[:, 5:10].sum(dim=-1, keepdim=True) / 5.0
    mr = (tac[:, 10:15] * tac[:, 5:10]).sum(dim=-1, keepdim=True) / torch.clamp(tac[:, 5:10].sum(dim=-1, keepdim=True), min=1.0)
    return torch.cat([f_tot, n_pads, mr], dim=-1)


class SingleArmResidualBackend:
    """Shared frozen weights for 13-DoF right-arm tactile Residual PPO (S2 / S3)."""

    def __init__(
        self,
        *,
        name: str,
        u_nom_path: Path,
        vis_grid_path: Path,
        ppo_path: Path,
        max_ep_steps: int,
        w_keys: tuple[str, str],
        localizer: Callable[[np.ndarray], dict[str, float]] | None = None,
        vis_keys: tuple[str, str, str, str] = ("dx1", "dy1", "dx2", "dy2"),
        ctrl_dt_s: float = 0.035,
        device_str: str = "cuda:0",
    ) -> None:
        self.name = name
        self.ctrl_dt_s = float(ctrl_dt_s)
        self.max_ep_steps = int(max_ep_steps)
        self.w_keys = w_keys
        self.vis_keys = vis_keys
        self.localizer = localizer
        self.device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

        u_doc = torch.load(u_nom_path, map_location=self.device, weights_only=True)
        g_doc = torch.load(vis_grid_path, map_location=self.device, weights_only=True)
        ppo_doc = torch.load(ppo_path, map_location=self.device, weights_only=True)

        self.u_nom = u_doc["u_nom"].to(self.device, dtype=torch.float32)
        self.coords = [float(c) for c in g_doc["coords"]]
        self.dq_grid = g_doc["dq_grid"].to(self.device, dtype=torch.float32)
        self.w1 = g_doc[w_keys[0]].to(self.device, dtype=torch.float32)
        self.w2 = g_doc[w_keys[1]].to(self.device, dtype=torch.float32)

        self.hist_len = int(ppo_doc.get("hist_len", 2))
        self.alpha_vec = torch.tensor(ppo_doc["alpha_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.ema_beta_vec = torch.tensor(ppo_doc["ema_beta_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.obs_mean = torch.tensor(ppo_doc["actor_obs_mean"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.obs_std = torch.tensor(ppo_doc["actor_obs_std"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_lo = torch.tensor(RIGHT_LOWER_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_hi = torch.tensor(RIGHT_UPPER_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.right_idx = list(RIGHT_IDX)

        self.actor = ResidualActorCritic(
            actor_dim=int(ppo_doc["actor_dim"]),
            critic_dim=int(ppo_doc["critic_dim"]),
            act_dim=13,
            hidden_dim=int(ppo_doc.get("hidden_dim", 256)),
            use_gru=bool(ppo_doc.get("use_gru", True)),
            gru_hidden=int(ppo_doc.get("gru_hidden", 192)),
        ).to(self.device)
        self.actor.load_state_dict(ppo_doc["state_dict"])
        self.actor.eval()
        print(f"[{self.name}] Loaded PPO iter={ppo_doc.get('iteration')} hist={self.hist_len} dev={self.device}", flush=True)

    def new_episode(self) -> SingleArmResidualEpisode:
        return SingleArmResidualEpisode(self)


class SingleArmResidualEpisode:
    def __init__(self, backend: SingleArmResidualBackend) -> None:
        self.b = backend
        self.q_init_pub: np.ndarray | None = None
        self.dx1 = self.dy1 = self.dx2 = self.dy2 = 0.0
        self.vis_done = False
        self.q_prev_r: torch.Tensor | None = None
        self.u_prev_r: torch.Tensor | None = None
        self.prev_tac20 = torch.zeros((1, 20), device=backend.device, dtype=torch.float32)
        self.prev_res_r = torch.zeros((1, 13), device=backend.device, dtype=torch.float32)
        self.actor_h = backend.actor.init_actor_hidden(1, backend.device)
        self.actor_hist = torch.zeros((1, backend.hist_len, 99), device=backend.device, dtype=torch.float32)
        self.local_step = 0

    @torch.no_grad()
    def step(self, obs: dict[str, Any]) -> np.ndarray:
        b = self.b
        q_pub = np.asarray(obs["observation.state"], dtype=np.float64)
        if self.q_init_pub is None:
            self.q_init_pub = q_pub.copy()
        if not self.vis_done:
            head = obs.get("observation.images.head_left")
            if b.localizer is not None and head is not None and float(np.asarray(head, dtype=np.float32).mean()) > 20.0:
                est = b.localizer(np.asarray(head))
                k1, k2, k3, k4 = b.vis_keys
                self.dx1, self.dy1 = float(est.get(k1, 0.0)), float(est.get(k2, 0.0))
                self.dx2, self.dy2 = float(est.get(k3, 0.0)), float(est.get(k4, 0.0))
                self.vis_done = True
            elif self.local_step >= 2:
                self.vis_done = True

        t_idx = min(self.local_step, int(b.u_nom.shape[0]) - 1)
        u_base_r = b.u_nom[t_idx : t_idx + 1].clone()
        dx = float(b.w1[t_idx].item()) * self.dx1 + float(b.w2[t_idx].item()) * self.dx2
        dy = float(b.w1[t_idx].item()) * self.dy1 + float(b.w2[t_idx].item()) * self.dy2
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            u_base_r[0, :7] += _bilinear_grid_np(b.dq_grid, b.coords, dx, dy, t_idx)

        tac_r = obs.get("observation.tactile.right")
        tac20_np = tactile_features_from_grid_np(tac_r) if tac_r is not None else np.zeros(20, dtype=np.float32)
        tac20 = torch.tensor(tac20_np, device=b.device, dtype=torch.float32).unsqueeze(0)
        q_r = torch.tensor(q_pub[b.right_idx], device=b.device, dtype=torch.float32).unsqueeze(0)
        if self.q_prev_r is None:
            dq_r, u_prev_r = torch.zeros_like(q_r), q_r.clone()
        else:
            dq_r, u_prev_r = (q_r - self.q_prev_r) / b.ctrl_dt_s, self.u_prev_r

        q_err = torch.clamp(u_prev_r - q_r, -1.0, 1.0)
        dtac = torch.clamp(torch.cat([tac20[:, 0:5] - self.prev_tac20[:, 0:5], tac20[:, 10:15] - self.prev_tac20[:, 10:15]], dim=-1), -2.0, 2.0)
        t_norm = torch.clamp(torch.tensor([[self.local_step / float(b.max_ep_steps)]], device=b.device), 0.0, 1.2)
        a_single = torch.cat([q_r, torch.clamp(dq_r, -4.0, 4.0) / 2.0, q_err, u_base_r, self.prev_res_r, tac20, dtac, _tac_sum3(tac20), t_norm], dim=-1)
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

        out = self.q_init_pub.copy()
        out[b.right_idx] = u_cmd_r[0].cpu().numpy().astype(np.float64)
        self.q_prev_r, self.u_prev_r, self.prev_tac20, self.prev_res_r = q_r, u_cmd_r, tac20, res_r
        self.local_step += 1
        return out


class BimanualResidualBackend:
    """Shared frozen weights for 26-DoF dual-arm tactile Residual PPO (S4 / S5)."""

    def __init__(
        self,
        *,
        name: str,
        u_nom_path: Path,
        vis_grid_path: Path,
        ppo_path: Path,
        max_ep_steps: int,
        localizer: Callable[[np.ndarray], dict[str, float]] | None = None,
        ctrl_dt_s: float = 0.035,
        device_str: str = "cuda:0",
        s5_tactile_guard: bool = False,
        s4_fix5_mode: bool = False,
    ) -> None:
        self.name = name
        self.ctrl_dt_s = float(ctrl_dt_s)
        self.max_ep_steps = int(max_ep_steps)
        self.localizer = localizer
        self.s5_tactile_guard = bool(s5_tactile_guard)
        self.s4_fix5_mode = bool(s4_fix5_mode)
        self.device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

        u_doc = torch.load(u_nom_path, map_location=self.device, weights_only=True)
        g_doc = torch.load(vis_grid_path, map_location=self.device, weights_only=True)
        ppo_doc = torch.load(ppo_path, map_location=self.device, weights_only=True)

        self.u_nom = u_doc["u_nom"].to(self.device, dtype=torch.float32)
        self.coords = [float(c) for c in g_doc["coords"]]
        self.dq_L = g_doc["dq_grid_L"].to(self.device, dtype=torch.float32)
        self.dq_R = g_doc["dq_grid_R"].to(self.device, dtype=torch.float32)
        if self.s4_fix5_mode:
            self.w_item_L = g_doc["w_L"].to(self.device, dtype=torch.float32)
            self.w_bin_R = g_doc["w_R"].to(self.device, dtype=torch.float32)
        else:
            self.w_item_L = g_doc["w_item_L"].to(self.device, dtype=torch.float32)
            self.w_bin_R = g_doc["w_bin_R"].to(self.device, dtype=torch.float32)

        self.hist_len = int(ppo_doc.get("hist_len", 2))
        self.alpha_vec = torch.tensor(ppo_doc["alpha_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.ema_beta_vec = torch.tensor(ppo_doc["ema_beta_vec"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.obs_mean = torch.tensor(ppo_doc["actor_obs_mean"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.obs_std = torch.tensor(ppo_doc["actor_obs_std"], device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_lo = torch.tensor(LOWER_26_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_hi = torch.tensor(UPPER_26_NP, device=self.device, dtype=torch.float32).unsqueeze(0)

        self.actor = ResidualActorCritic(
            actor_dim=int(ppo_doc["actor_dim"]),
            critic_dim=int(ppo_doc["critic_dim"]),
            act_dim=26,
            hidden_dim=int(ppo_doc.get("hidden_dim", 320)),
            use_gru=bool(ppo_doc.get("use_gru", True)),
            gru_hidden=int(ppo_doc.get("gru_hidden", 256)),
        ).to(self.device)
        self.actor.load_state_dict(ppo_doc["state_dict"])
        self.actor.eval()
        print(f"[{self.name}] Loaded bimanual PPO iter={ppo_doc.get('iteration')} hist={self.hist_len} dev={self.device}", flush=True)

    def new_episode(self) -> BimanualResidualEpisode:
        return BimanualResidualEpisode(self)


def _bilinear_grid_f(grid: torch.Tensor, coords: list[float], dx: float, dy: float, tf: float) -> torch.Tensor:
    i0 = int(np.clip(int(tf), 0, int(grid.shape[2]) - 1))
    i1 = min(i0 + 1, int(grid.shape[2]) - 1)
    w = float(tf - i0)
    v0 = _bilinear_grid_np(grid, coords, dx, dy, i0)
    return v0 if i0 == i1 or w <= 1e-6 else (1.0 - w) * v0 + w * _bilinear_grid_np(grid, coords, dx, dy, i1)


def _interp_rows(arr: torch.Tensor, tf: float) -> torch.Tensor:
    i0 = int(np.clip(int(tf), 0, int(arr.shape[0]) - 1))
    i1 = min(i0 + 1, int(arr.shape[0]) - 1)
    w = float(tf - i0)
    v0 = arr[i0 : i0 + 1]
    return v0 if i0 == i1 or w <= 1e-6 else (1.0 - w) * v0 + w * arr[i1 : i1 + 1]


class BimanualResidualEpisode:
    def __init__(self, backend: BimanualResidualBackend) -> None:
        self.b = backend
        self.idx = self.idy = self.bdx = self.bdy = 0.0
        self.vis_done = False
        self.q_prev: torch.Tensor | None = None
        self.u_prev: torch.Tensor | None = None
        self.prev_tac_l = torch.zeros((1, 20), device=backend.device, dtype=torch.float32)
        self.prev_tac_r = torch.zeros((1, 20), device=backend.device, dtype=torch.float32)
        self.prev_res = torch.zeros((1, 26), device=backend.device, dtype=torch.float32)
        self.actor_h = backend.actor.init_actor_hidden(1, backend.device)
        self.actor_hist = torch.zeros((1, backend.hist_len, 197), device=backend.device, dtype=torch.float32)
        self.local_step = 0
        self.t_nom_s = 0.0
        self._floor_seen = False
        self._floor_cnt = 0
        self._arm_hold: torch.Tensor | None = None
        self._l_back = 0.0
        self._r_back = 0.0

    @torch.no_grad()
    def step(self, obs: dict[str, Any]) -> np.ndarray:
        b = self.b
        q_pub = np.asarray(obs["observation.state"], dtype=np.float32)
        if not self.vis_done:
            head = obs.get("observation.images.head_left")
            if b.localizer is not None and head is not None and float(np.asarray(head, dtype=np.float32).mean()) > 20.0:
                est = b.localizer(np.asarray(head))
                if b.s4_fix5_mode:
                    self.idx = self.bdx = float(est.get("dx", 0.0))
                    self.idy = self.bdy = float(est.get("dy", 0.0))
                    print(f"[{b.name}] vis_est jar=({self.idx*1000:+.1f},{self.idy*1000:+.1f})mm", flush=True)
                else:
                    self.idx, self.idy = float(est.get("item_dx", 0.0)), float(est.get("item_dy", 0.0))
                    self.bdx, self.bdy = float(est.get("bin_dx", 0.0)), float(est.get("bin_dy", 0.0))
                self.vis_done = True
            elif self.local_step >= 2:
                self.vis_done = True

        t_max = int(b.u_nom.shape[0]) - 1
        if b.s4_fix5_mode:
            t_idx = min(self.local_step, t_max)
            t_la = min(self.local_step, 114)
            u_base = b.u_nom[t_idx : t_idx + 1].clone()
            wl, wr = float(b.w_item_L[t_la].item()), float(b.w_bin_R[t_idx].item())
            u_base[0, 0:7] = b.u_nom[t_la, 0:7] + _bilinear_grid_np(b.dq_L, b.coords, wl * self.idx, wl * self.idy, t_la)
            u_base[0, 7:14] += _bilinear_grid_np(b.dq_R, b.coords, wr * self.bdx, wr * self.bdy, t_idx)
            clamp_w = float(np.clip((self.local_step * b.ctrl_dt_s - 2.6) / 0.8, 0.0, 1.0))
            u_base[0, 18] = max(float(u_base[0, 18].item()), 0.35 * clamp_w)
            t_phase = self.local_step / float(b.max_ep_steps)
        elif b.s5_tactile_guard:
            tf = float(np.clip(self.t_nom_s / b.ctrl_dt_s, 0.0, float(t_max)))
            u_base = _interp_rows(b.u_nom, tf).clone()
            i0 = int(np.clip(int(tf), 0, t_max))
            i1 = min(i0 + 1, t_max)
            wf = tf - i0
            wl = float((1.0 - wf) * b.w_item_L[i0].item() + wf * b.w_item_L[i1].item())
            wr = float((1.0 - wf) * b.w_bin_R[i0].item() + wf * b.w_bin_R[i1].item())
            if wl > 1e-4:
                u_base[0, 0:7] += wl * _bilinear_grid_f(b.dq_L, b.coords, self.idx, self.idy, tf)
            if wr > 1e-4:
                u_base[0, 7:14] += wr * _bilinear_grid_f(b.dq_R, b.coords, self.bdx, self.bdy, tf)
            t_phase = self.t_nom_s / (b.ctrl_dt_s * float(b.max_ep_steps))
        else:
            t_idx = min(self.local_step, t_max)
            u_base = b.u_nom[t_idx : t_idx + 1].clone()
            wl, wr = float(b.w_item_L[t_idx].item()), float(b.w_bin_R[t_idx].item())
            if wl > 1e-4:
                u_base[0, 0:7] += wl * _bilinear_grid_np(b.dq_L, b.coords, self.idx, self.idy, t_idx)
            if wr > 1e-4:
                u_base[0, 7:14] += wr * _bilinear_grid_np(b.dq_R, b.coords, self.bdx, self.bdy, t_idx)
            t_phase = self.local_step / float(b.max_ep_steps)

        tl = obs.get("observation.tactile.left")
        tr = obs.get("observation.tactile.right")
        tac_l = torch.tensor(tactile_features_from_grid_np(tl) if tl is not None else np.zeros(20, dtype=np.float32), device=b.device).unsqueeze(0)
        tac_r = torch.tensor(tactile_features_from_grid_np(tr) if tr is not None else np.zeros(20, dtype=np.float32), device=b.device).unsqueeze(0)
        q = torch.tensor(q_pub, device=b.device).unsqueeze(0)
        if self.q_prev is None:
            dq, u_prev = torch.zeros_like(q), q.clone()
        else:
            dq, u_prev = (q - self.q_prev) / b.ctrl_dt_s, self.u_prev

        q_err = torch.clamp(u_prev - q, -1.0, 1.0)
        dtac_l = torch.clamp(torch.cat([tac_l[:, 0:5] - self.prev_tac_l[:, 0:5], tac_l[:, 10:15] - self.prev_tac_l[:, 10:15]], dim=-1), -2.0, 2.0)
        dtac_r = torch.clamp(torch.cat([tac_r[:, 0:5] - self.prev_tac_r[:, 0:5], tac_r[:, 10:15] - self.prev_tac_r[:, 10:15]], dim=-1), -2.0, 2.0)
        t_norm = torch.clamp(torch.tensor([[t_phase]], device=b.device, dtype=torch.float32), 0.0, 1.2)
        a_single = torch.cat([q, torch.clamp(dq, -4.0, 4.0) / 2.0, q_err, u_base, self.prev_res, tac_l, tac_r, dtac_l, dtac_r, _tac_sum3(tac_l), _tac_sum3(tac_r), t_norm], dim=-1)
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
        res = (1.0 - b.ema_beta_vec) * self.prev_res + b.ema_beta_vec * (b.alpha_vec * torch.tanh(mean_act))
        u_cmd = torch.clamp(u_base + res, b.q_lo, b.q_hi)

        if b.s5_tactile_guard:
            tac_l_n = float(np.asarray(tl, dtype=np.float32).sum()) / 8.65 if tl is not None else 0.0
            tac_r_n = float(np.asarray(tr, dtype=np.float32).sum()) / 8.65 if tr is not None else 0.0
            # Left-hand donor tactile compliance: fast proportional backoff stops table-crush spikes.
            if self.t_nom_s < 19.0:
                if tac_l_n > 18.0:
                    self._l_back = min(0.08, self._l_back + 0.020)
                elif tac_l_n > 12.0:
                    self._l_back = min(0.08, self._l_back + 0.008)
                else:
                    self._l_back = max(0.0, self._l_back - 0.002)
                if self._l_back > 0.0:
                    u_cmd[0, 14:20] = torch.clamp(u_cmd[0, 14:20] - self._l_back, b.q_lo[0, 14:20], b.q_hi[0, 14:20])
            # Post-handover right-hand tactile compliance: prevent overgrip and bin-floor crush.
            if self.t_nom_s >= 21.5:
                if tac_r_n > 20.0:
                    self._r_back = min(0.06, self._r_back + 0.008)
                elif tac_r_n > 16.0:
                    self._r_back = min(0.06, self._r_back + 0.004)
                else:
                    self._r_back = max(0.0, self._r_back - 0.002)
                if self._r_back > 0.0:
                    u_cmd[0, 20:26] = torch.clamp(u_cmd[0, 20:26] - self._r_back, b.q_lo[0, 20:26], b.q_hi[0, 20:26])
            if 26.8 <= self.t_nom_s < 30.0 and self.u_prev is not None:
                if not self._floor_seen:
                    # Wait for sustained tactile floor load (>=2 ticks >16N at t_nom>=28.0 or >22N spike)
                    # so single-tick air-carry bumps never freeze the arm 2-3cm above the bin floor.
                    if self.t_nom_s >= 28.0 and tac_r_n > 16.0:
                        self._floor_cnt += 1
                    else:
                        self._floor_cnt = 0
                    if self._floor_cnt >= 2 or (self.t_nom_s >= 28.2 and tac_r_n > 22.0):
                        self._floor_seen = True
                        self._arm_hold = self.u_prev[0, 7:14].clone()
                        self.t_nom_s = max(self.t_nom_s, 29.60)
                    elif tac_r_n > 16.0:
                        u_cmd[0, 7:14] = self.u_prev[0, 7:14]
            if self._floor_seen and self._arm_hold is not None:
                if self.t_nom_s < 30.8:
                    u_cmd[0, 7:14] = self._arm_hold
                elif self.u_prev is not None:
                    delta = torch.clamp(u_cmd[0, 7:14] - self.u_prev[0, 7:14], -0.015, 0.015)
                    u_cmd[0, 7:14] = self.u_prev[0, 7:14] + delta
                if self.u_prev is not None:
                    dh = torch.clamp(u_cmd[0, 20:26] - self.u_prev[0, 20:26], -0.008, 0.008)
                    u_cmd[0, 20:26] = self.u_prev[0, 20:26] + dh
            elif self.t_nom_s >= 21.5 and self.u_prev is not None:
                delta = torch.clamp(u_cmd[0, 7:14] - self.u_prev[0, 7:14], -0.030, 0.030)
                u_cmd[0, 7:14] = self.u_prev[0, 7:14] + delta
            # Lift off promptly once grasped (6.1..7.5s, 1.8x); slow right-arm carry (23.0..25.5s, 1.85x)
            # and gently descend to bin floor (27.0..28.8s, 1.4x) without eating the 35s release margin.
            if 6.1 <= self.t_nom_s <= 7.5 and tac_l_n >= 10.0:
                dt_nom = b.ctrl_dt_s * 1.8
            elif 23.0 <= self.t_nom_s <= 25.5:
                dt_nom = b.ctrl_dt_s / 1.85
            elif 27.0 <= self.t_nom_s <= 28.8:
                dt_nom = b.ctrl_dt_s / 1.4
            else:
                dt_nom = b.ctrl_dt_s
            self.t_nom_s += dt_nom

        self.q_prev, self.u_prev, self.prev_tac_l, self.prev_tac_r, self.prev_res = q, u_cmd, tac_l, tac_r, res
        self.local_step += 1
        return u_cmd[0].cpu().numpy().astype(np.float64)
