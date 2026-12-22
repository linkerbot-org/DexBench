"""Standalone zero-leakage L20 S6 bimanual VBD paper-cup stacking controller (46-DoF, 28.57 Hz)."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

from l20_common import L20_GAIN_COUNTS_PER_N, LOWER_46_NP, UPPER_46_NP


def _bilinear_lookup(grid: np.ndarray, coords: np.ndarray, dx: float, dy: float, t_idx: int) -> np.ndarray:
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


class L20S6BimanualSkillBackend:
    """Visual-aligned L20 bimanual VBD cup-stacking skill with tactile compliance force guard."""

    def __init__(self, ckpt_dir: str | Path, *, force_cap_n: float = 14.0, swing_slow: float = 1.35) -> None:
        d = Path(ckpt_dir)
        u_doc = torch.load(d / "u_nom_s6_l20.pt", map_location="cpu", weights_only=True)
        g_doc = torch.load(d / "vis_ik_grid_s6_l20.pt", map_location="cpu", weights_only=True)
        self.u_nom = u_doc["u_nom"].numpy().astype(np.float32)  # (T, 46)
        self.coords = np.asarray(g_doc["coords"], dtype=np.float32)
        self.dq_L = g_doc["dq_grid_L"].numpy().astype(np.float32)
        self.dq_R = g_doc["dq_grid_R"].numpy().astype(np.float32)
        self.w_a_R = g_doc["w_a_R"].numpy().astype(np.float32)
        self.w_b_R_x = g_doc["w_b_R_x"].numpy().astype(np.float32)
        self.w_b_L_x = g_doc["w_b_L_x"].numpy().astype(np.float32)
        self.w_b_L_y = g_doc["w_b_L_y"].numpy().astype(np.float32)
        self.force_cap_n = float(force_cap_n)
        self.swing_slow = float(swing_slow)
        self.t_max = self.u_nom.shape[0] - 1
        try:
            from s6_vis import localize_cups_from_head_rgb
            self.localizer = localize_cups_from_head_rgb
        except Exception:
            self.localizer = None
        self.reset()

    def reset(self) -> None:
        self.step_idx = 0
        self.t_nom_s = 0.0
        self.adx = self.ady = self.bdx = self.bdy = 0.0
        self._l_back = np.zeros(16, dtype=np.float32)
        self._r_back = np.zeros(16, dtype=np.float32)

    def new_episode(self) -> "L20S6BimanualSkillBackend":
        ep = L20S6BimanualSkillBackend.__new__(L20S6BimanualSkillBackend)
        for k in ("u_nom", "coords", "dq_L", "dq_R", "w_a_R", "w_b_R_x", "w_b_L_x", "w_b_L_y",
                  "force_cap_n", "swing_slow", "t_max", "localizer"):
            setattr(ep, k, getattr(self, k))
        ep.reset()
        return ep

    @staticmethod
    def _hand_force_n(tac: np.ndarray | None) -> float:
        if tac is None:
            return 0.0
        return float(np.asarray(tac, dtype=np.float32).sum()) / L20_GAIN_COUNTS_PER_N

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        if self.step_idx == 0:
            head = obs.get("observation.images.head_left")
            if head is None:
                head = (obs.get("images") or {}).get("head_left")
            if self.localizer is not None and head is not None:
                out = self.localizer(np.asarray(head))
                self.adx, self.ady = float(out["adx"]), float(out["ady"])
                self.bdx, self.bdy = float(out["bdx"]), float(out["bdy"])
                print(f"[L20-S6] vis_est A=({self.adx*1e3:+.1f},{self.ady*1e3:+.1f})mm B=({self.bdx*1e3:+.1f},{self.bdy*1e3:+.1f})mm", flush=True)

        tf = float(np.clip(self.t_nom_s / 0.035, 0.0, float(self.t_max)))
        u = np.asarray(_interp1d(self.u_nom, tf), dtype=np.float32).copy()
        wb_lx = float(_interp1d(self.w_b_L_x, tf))
        wb_ly = float(_interp1d(self.w_b_L_y, tf))
        u[0:7] += _bilinear_lookup_f(self.dq_L, self.coords, wb_lx * self.bdx, wb_ly * self.bdy, tf)

        wa_r = float(_interp1d(self.w_a_R, tf))
        wb_rx = float(_interp1d(self.w_b_R_x, tf))
        u[7:14] += _bilinear_lookup_f(self.dq_R, self.coords, wa_r * self.adx + wb_rx * self.bdx, wa_r * self.ady, tf)

        # Ensure left thumb seats firmly inside cup_b grasp band
        l_grip = float(np.clip((u[16] - 0.18) / 0.20, 0.0, 1.0))
        u[16] += 0.14 * l_grip
        u[17] += 0.08 * l_grip

        # Tactile compliance guard on flexion joints only (mcp_pitch / pip / thumb_cmc_pitch)
        tac_l = obs.get("observation.tactile.left")
        tac_r = obs.get("observation.tactile.right")
        fl = self._hand_force_n(tac_l)
        fr = self._hand_force_n(tac_r)
        flex_mask = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1], dtype=np.float32)
        if fl > self.force_cap_n:
            self._l_back = np.clip(self._l_back + 0.004 * flex_mask, 0.0, 0.06)
        else:
            self._l_back = np.maximum(0.0, self._l_back - 0.002)
        if fr > self.force_cap_n:
            self._r_back = np.clip(self._r_back + 0.004 * flex_mask, 0.0, 0.06)
        else:
            self._r_back = np.maximum(0.0, self._r_back - 0.002)
        u[14:30] = np.where(flex_mask > 0.5, np.maximum(0.0, u[14:30] - self._l_back), u[14:30])
        u[30:46] = np.where(flex_mask > 0.5, np.maximum(0.0, u[30:46] - self._r_back), u[30:46])

        dt_nom = 0.035 / self.swing_slow if (6.5 <= self.t_nom_s <= 9.5) else 0.035
        self.t_nom_s += dt_nom
        self.step_idx += 1
        return np.clip(u, LOWER_46_NP, UPPER_46_NP).astype(np.float32)
