"""Standalone zero-leakage S4 bimanual unscrewing controller (28.57 Hz, AR5-08 + Dual O6).

Uses canonical centered demo + step-0 RGB jar (dx, dy) bilinear IK shift + tactile force-cap guard.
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
    dxc, dyc = float(np.clip(dx, cmin, cmax)), float(np.clip(dy, cmin, cmax))
    fx, fy = (dxc - cmin) / step, (dyc - cmin) / step
    ix0, iy0 = int(np.clip(int(fx), 0, G - 2)), int(np.clip(int(fy), 0, G - 2))
    wx, wy = fx - float(ix0), fy - float(iy0)
    return (1.0 - wx) * ((1.0 - wy) * grid[ix0, iy0, t_idx] + wy * grid[ix0, iy0 + 1, t_idx]) + wx * ((1.0 - wy) * grid[ix0 + 1, iy0, t_idx] + wy * grid[ix0 + 1, iy0 + 1, t_idx])


class S4BimanualSkillBackend:
    def __init__(self, ckpt_dir: str | Path, *, force_cap_n: float = 38.0) -> None:
        d = Path(ckpt_dir)
        u_doc = torch.load(d / "u_nom_s4.pt", map_location="cpu", weights_only=True)
        g_doc = torch.load(d / "vis_ik_grid_s4.pt", map_location="cpu", weights_only=True)
        self.u_nom = u_doc["u_nom"].numpy().astype(np.float32)
        self.coords = np.asarray(g_doc["coords"], dtype=np.float32)
        self.dq_L = g_doc["dq_grid_L"].numpy().astype(np.float32)
        self.dq_R = g_doc["dq_grid_R"].numpy().astype(np.float32)
        self.w_L = g_doc["w_L"].numpy().astype(np.float32)
        self.w_R = g_doc["w_R"].numpy().astype(np.float32)
        self.force_cap_n = float(force_cap_n)
        self.t_max = self.u_nom.shape[0] - 1
        try:
            from s4_vis import localize_jar_from_head_rgb
            self.localizer = localize_jar_from_head_rgb
        except Exception:
            self.localizer = None
        self.reset()

    def reset(self) -> None:
        self.step_idx = 0
        self.jdx = 0.0
        self.jdy = 0.0
        self._l_back = np.zeros(6, dtype=np.float32)
        self._r_back = np.zeros(6, dtype=np.float32)

    def new_episode(self) -> "S4BimanualSkillBackend":
        ep = S4BimanualSkillBackend.__new__(S4BimanualSkillBackend)
        for k in ("u_nom", "coords", "dq_L", "dq_R", "w_L", "w_R", "force_cap_n", "t_max", "localizer"):
            setattr(ep, k, getattr(self, k))
        ep.reset()
        return ep

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        if self.step_idx == 0 and self.localizer is not None:
            head = obs.get("observation.images.head_left")
            if head is not None:
                est = self.localizer(np.asarray(head))
                self.jdx, self.jdy = float(est["dx"]), float(est["dy"])
                print(f"[S4Skill] vis_est jar=({self.jdx*1000:+.1f},{self.jdy*1000:+.1f})mm", flush=True)
        t = min(self.step_idx, self.t_max)
        u = self.u_nom[t].copy()
        # Freeze left arm at t=4.0s (step 114) so baked-in demo drift
        # does not wander off-axis and shear/spin the jar during right-hand unscrewing strokes.
        t_la = min(t, 114)
        u[0:7] = self.u_nom[t_la, 0:7] + _bilinear_lookup(self.dq_L, self.coords, self.w_L[t_la] * self.jdx, self.w_L[t_la] * self.jdy, t_la)
        u[7:14] += _bilinear_lookup(self.dq_R, self.coords, self.w_R[t] * self.jdx, self.w_R[t] * self.jdy, t)

        t_s = self.step_idx * 0.035
        clamp_w = float(np.clip((t_s - 2.6) / 0.8, 0.0, 1.0))
        if clamp_w > 0.0:
            u[18] = max(u[18], 0.35 * clamp_w)

        tac_l, tac_r = obs.get("observation.tactile.left"), obs.get("observation.tactile.right")
        fl = float(np.asarray(tac_l, dtype=np.float32).sum()) / 8.65 if tac_l is not None else 0.0
        fr = float(np.asarray(tac_r, dtype=np.float32).sum()) / 8.65 if tac_r is not None else 0.0
        self._l_back = np.clip(self._l_back + 0.004, 0.0, 0.020) if fl > self.force_cap_n else np.maximum(0.0, self._l_back - 0.003)
        self._r_back = np.clip(self._r_back + 0.004, 0.0, 0.025) if fr > self.force_cap_n else np.maximum(0.0, self._r_back - 0.003)
        u[14:20] = np.maximum(0.0, u[14:20] - self._l_back)
        u[20:26] = np.maximum(0.0, u[20:26] - self._r_back)
        self.step_idx += 1
        return np.clip(u, LOWER_26, UPPER_26).astype(np.float32)
