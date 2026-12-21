"""Standalone zero-leakage S6 bimanual VBD paper-cup stacking controller (28.57 Hz, AR5-08 + Dual O6).

Uses ONLY public observations (step-0 head_left RGB + dual O6 5x10x4 tactile + 26-DoF proprioception).
Pure torch/numpy/PIL/scipy — ZERO simulator imports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

LOWER_26 = np.array([-3.107, -2.094, -3.107, -1.047, -3.107, -0.96, -0.96] * 2 + [0.0] * 12, dtype=np.float32)
UPPER_26 = np.array([3.107, 2.094, 3.107, 2.531, 3.107, 0.96, 0.96] * 2 + [0.58, 1.36, 1.60, 1.60, 1.60, 1.60] * 2, dtype=np.float32)


def _bilinear_lookup(grid: np.ndarray, coords: np.ndarray, dx: float, dy: float, t_idx: int) -> np.ndarray:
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


def _bilinear_lookup_f(grid: np.ndarray, coords: np.ndarray, dx: float, dy: float, tf: float) -> np.ndarray:
    i0 = int(np.clip(int(tf), 0, grid.shape[2] - 1))
    i1 = min(i0 + 1, grid.shape[2] - 1)
    w = float(tf - i0)
    v0 = _bilinear_lookup(grid, coords, dx, dy, i0)
    return v0 if i0 == i1 or w <= 1e-6 else (1.0 - w) * v0 + w * _bilinear_lookup(grid, coords, dx, dy, i1)


def _interp1d(arr: np.ndarray, tf: float) -> np.ndarray | float:
    i0 = int(np.clip(int(tf), 0, len(arr) - 1))
    i1 = min(i0 + 1, len(arr) - 1)
    w = float(tf - i0)
    return arr[i0] if i0 == i1 or w <= 1e-6 else (1.0 - w) * arr[i0] + w * arr[i1]


class S6BimanualSkillBackend:
    """Visual-aligned nominal bimanual VBD cup-stacking skill with tactile force-cap guard."""

    def __init__(self, ckpt_dir: str | Path, *, force_cap_n: float = 16.5) -> None:
        d = Path(ckpt_dir)
        u_doc = torch.load(d / "u_nom_s6.pt", map_location="cpu", weights_only=True)
        g_doc = torch.load(d / "vis_ik_grid_s6.pt", map_location="cpu", weights_only=True)
        self.u_nom = u_doc["u_nom"].numpy().astype(np.float32)  # (T, 26)
        self.coords = np.asarray(g_doc["coords"], dtype=np.float32)
        self.dq_L = g_doc["dq_grid_L"].numpy().astype(np.float32)
        self.dq_R = g_doc["dq_grid_R"].numpy().astype(np.float32)
        self.w_a_R = g_doc["w_a_R"].numpy().astype(np.float32)
        self.w_b_R_x = g_doc["w_b_R_x"].numpy().astype(np.float32)
        self.w_b_L_x = g_doc["w_b_L_x"].numpy().astype(np.float32)
        self.w_b_L_y = g_doc["w_b_L_y"].numpy().astype(np.float32)
        bias_path = d / "dq_l_bias_s6.pt"
        if bias_path.exists():
            b_doc = torch.load(bias_path, map_location="cpu", weights_only=True)
            self.dq_l_bias = b_doc["dq_l_bias"].numpy().astype(np.float32)
            self.lh_target = b_doc["lh_target"].numpy().astype(np.float32)
            self.lh_open = b_doc["lh_open"].numpy().astype(np.float32)
        else:
            self.dq_l_bias = None
            self.lh_target = None
            self.lh_open = None
        self.force_cap_n = float(force_cap_n)
        self.t_max = self.u_nom.shape[0] - 1
        self.step_idx = 0
        self.t_nom_s = 0.0
        self.adx = 0.0
        self.ady = 0.0
        self.bdx = 0.0
        self.bdy = 0.0
        self._l_back = np.zeros(6, dtype=np.float32)
        self._r_back = np.zeros(6, dtype=np.float32)
        try:
            from s6_vis import localize_cups_from_head_rgb
            self.localizer = localize_cups_from_head_rgb
        except Exception:
            self.localizer = None

    def reset(self) -> None:
        self.step_idx = 0
        self.t_nom_s = 0.0
        self.adx = self.ady = self.bdx = self.bdy = 0.0
        self._l_back[:] = 0.0
        self._r_back[:] = 0.0

    def new_episode(self) -> "S6BimanualSkillBackend":
        ep = S6BimanualSkillBackend.__new__(S6BimanualSkillBackend)
        ep.u_nom = self.u_nom
        ep.coords = self.coords
        ep.dq_L = self.dq_L
        ep.dq_R = self.dq_R
        ep.w_a_R = self.w_a_R
        ep.w_b_R_x = self.w_b_R_x
        ep.w_b_L_x = self.w_b_L_x
        ep.w_b_L_y = self.w_b_L_y
        ep.dq_l_bias = self.dq_l_bias
        ep.lh_target = self.lh_target
        ep.lh_open = self.lh_open
        ep.force_cap_n = self.force_cap_n
        ep.t_max = self.t_max
        ep.localizer = self.localizer
        ep._l_back = np.zeros(6, dtype=np.float32)
        ep._r_back = np.zeros(6, dtype=np.float32)
        ep.reset()
        return ep

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        return self.act(obs)

    def _estimate_cup_offsets(self, rgb_hwc: np.ndarray) -> tuple[float, float, float, float]:
        if self.localizer is not None:
            out = self.localizer(rgb_hwc)
            return float(out["adx"]), float(out["ady"]), float(out["bdx"]), float(out["bdy"])
        return 0.0, 0.0, 0.0, 0.0

    @staticmethod
    def _hand_force_n(tac_5x10x4: np.ndarray | None) -> float:
        if tac_5x10x4 is None:
            return 0.0
        arr = np.asarray(tac_5x10x4, dtype=np.float32)
        return float(arr.sum()) / 9.55

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        if self.step_idx == 0:
            head = obs.get("observation.images.head_left")
            if head is None:
                head = (obs.get("images") or {}).get("head_left")
            if head is not None:
                self.adx, self.ady, self.bdx, self.bdy = self._estimate_cup_offsets(np.asarray(head))
                print(
                    f"[S6Skill] vis_est cup_a=({self.adx*1000:+.1f},{self.ady*1000:+.1f})mm "
                    f"cup_b=({self.bdx*1000:+.1f},{self.bdy*1000:+.1f})mm",
                    flush=True,
                )

        tf = float(np.clip(self.t_nom_s / 0.035, 0.0, float(self.t_max)))
        u = np.asarray(_interp1d(self.u_nom, tf), dtype=np.float32).copy()
        # Left arm shifts by (b_dx, b_dy) weighted by empirical phase curves + seated pad bias
        wb_lx = float(_interp1d(self.w_b_L_x, tf))
        wb_ly = float(_interp1d(self.w_b_L_y, tf))
        u[0:7] += _bilinear_lookup_f(self.dq_L, self.coords, wb_lx * self.bdx, wb_ly * self.bdy, tf)
        if self.dq_l_bias is not None and self.lh_target is not None and self.lh_open is not None:
            u[0:7] += np.asarray(_interp1d(self.dq_l_bias, tf), dtype=np.float32)
            lh_alpha = float(np.clip((float(u[17]) - 0.06) / (0.53 - 0.06), 0.0, 1.0))
            u[14:20] = self.lh_open + lh_alpha * (self.lh_target - self.lh_open)
        # Right arm shifts by (a_dx, a_dy) during pick and (b_dx, 0) during aerial nesting;
        # empirical dynamic lag trim (-3.0mm X, +8.5mm Y) clears cup_b's rim at t_nom<=11.8s,
        # then tapers to 0 over 11.80..12.25s so cup_a seats coaxially on u_nom without wedging.
        t_s = self.t_nom_s
        trim_w = float(np.clip((12.25 - t_s) / (12.25 - 11.80), 0.0, 1.0))
        wa_r = float(_interp1d(self.w_a_R, tf))
        wb_rx = float(_interp1d(self.w_b_R_x, tf))
        rx = wa_r * self.adx + wb_rx * (self.bdx - 0.0030 * trim_w)
        ry = wa_r * self.ady + wb_rx * (0.0085 * trim_w)
        u[7:14] += _bilinear_lookup_f(self.dq_R, self.coords, rx, ry, tf)

        # Tactile compliance guard: gently back off closing if either hand approaches 20 N cup_overgrip limit
        tac_l = obs.get("observation.tactile.left")
        tac_r = obs.get("observation.tactile.right")
        if tac_l is None and isinstance(obs.get("tactile"), dict):
            tac_l = obs["tactile"].get("left")
        if tac_r is None and isinstance(obs.get("tactile"), dict):
            tac_r = obs["tactile"].get("right")
        fl = self._hand_force_n(tac_l)
        fr = self._hand_force_n(tac_r)
        if fl > self.force_cap_n:
            self._l_back = np.clip(self._l_back + 0.005, 0.0, 0.06)
        else:
            self._l_back = np.maximum(0.0, self._l_back - 0.002)
        if fr > self.force_cap_n:
            self._r_back = np.clip(self._r_back + 0.005, 0.0, 0.06)
        else:
            self._r_back = np.maximum(0.0, self._r_back - 0.002)
        u[14:20] = np.maximum(0.0, u[14:20] - self._l_back)
        u[20:26] = np.maximum(0.0, u[20:26] - self._r_back)

        # Slow horizontal swing (t_nom 7.5..10.5s) by 1.6x to cut lateral accel 2.5x and prevent cup_toppled.
        dt_nom = 0.035 / 1.6 if 7.5 <= self.t_nom_s <= 10.5 else 0.035
        self.t_nom_s += dt_nom
        self.step_idx += 1
        return np.clip(u, LOWER_26, UPPER_26).astype(np.float32)
