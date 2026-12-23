#!/usr/bin/env python3
"""Build LinkerHand L20 S1 nominal prior u_nom_s1_l20.pt and visual IK grid vis_ik_grid_s1_l20.pt.

De-shifts passing `test_can_heavy` demos (`layout_parameters[0] == 1.0`) from the public
L20 `s1_grasp_slip_recovery` dataset (`luban-arena/DexGaugeDataset`) back to
`(can_dx=0, can_dy=0, pad_dx=0, pad_dy=0)` using pure-NumPy public AR5-08 + L20 kinematics.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

from _bootstrap import iter_public_demos, setup_l20_paths

setup_l20_paths()

from l20_common import CTRL_DT_S, RIGHT_IDX, RIGHT_LOWER_23_NP, RIGHT_UPPER_23_NP  # noqa: E402
from l20_kinematics import ArmKinematics, L20_RIGHT_ARM_CHAIN  # noqa: E402

T_OUT = 660  # 23.1 s (L20 S1 heavy demos finish in 20.61..22.08 s)


def _cos_ramp(t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    u = np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(math.pi * u))


def build_s1_l20_blend_weights(T: int) -> tuple[np.ndarray, np.ndarray]:
    """C^1 phase weights calibrated to L20 S1 heavy demo timeline (grasp 90..180, lift 180..210, trans 320..420)."""
    t = np.arange(T, dtype=np.float64)
    w_can = _cos_ramp(t, 0.0, 35.0) * (1.0 - _cos_ramp(t, 315.0, 425.0))
    w_pad = _cos_ramp(t, 315.0, 425.0)
    return w_can, w_pad


class L20RightArmShiftIK:
    """Pure-NumPy analytical AR5-08 + L20 right-arm IK shifter (zero simulator deps)."""

    def __init__(self) -> None:
        self.kin = ArmKinematics(L20_RIGHT_ARM_CHAIN)
        self.lo = RIGHT_LOWER_23_NP[:7].astype(np.float64) + 1e-4
        self.hi = RIGHT_UPPER_23_NP[:7].astype(np.float64) - 1e-4

    def solve_shift(
        self, q_nom: np.ndarray, dx: float, dy: float, q_init: np.ndarray | None = None, n_iters: int = 6
    ) -> np.ndarray:
        if abs(dx) < 1e-7 and abs(dy) < 1e-7:
            return q_nom.copy()
        p0, r0, _ = self.kin.fk_and_jacobian(q_nom)
        p_tgt = p0 + np.array([dx, dy, 0.0], dtype=np.float64)
        q = q_nom.copy() if q_init is None else q_init.copy()
        eye6 = 1e-4 * np.eye(6, dtype=np.float64)
        for _ in range(n_iters):
            p, r, jac = self.kin.fk_and_jacobian(q)
            e_pos = p_tgt - p
            dr = r0 @ r.T
            e_rot = 0.5 * np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]], dtype=np.float64)
            err = np.concatenate([e_pos, e_rot], axis=0)
            if float(np.linalg.norm(e_pos)) < 4e-5 and float(np.linalg.norm(e_rot)) < 4e-4:
                break
            j_pinv = jac.T @ np.linalg.inv(jac @ jac.T + eye6)
            dq = j_pinv @ err + (np.eye(7) - j_pinv @ jac) @ (0.15 * (q_nom - q))
            q = np.clip(q + np.clip(dq, -0.15, 0.15), self.lo, self.hi)
        return q


def main() -> None:
    ap = argparse.ArgumentParser(description="Build L20 S1 nominal prior and 7x7 visual IK grid from public demos")
    ap.add_argument("--demo-root", type=Path, required=True, help="Path to DexGaugeDataset/s1_grasp_slip_recovery")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--can", choices=("heavy", "light"), default="heavy")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_flag = 1.0 if args.can == "heavy" else 0.0
    ik = L20RightArmShiftIK()
    w_can, w_pad = build_s1_l20_blend_weights(T_OUT)
    t_out = np.arange(T_OUT, dtype=np.float64) * CTRL_DT_S

    aligned = []
    q_init_all = []
    for _ep_name, meta, z in iter_public_demos(args.demo_root, ep_prefix="s1-", task_slug="s1_grasp_slip_recovery"):
        if not meta.get("verdict", {}).get("passed"):
            continue
        lp = meta["layout_parameters"]
        if float(lp[0]) != target_flag:
            continue
        can_dx, can_dy, pad_dx, pad_dy = float(lp[1]), float(lp[2]), float(lp[3]), float(lp[4])
        t_in = z["time_s"].astype(np.float64)
        u_in = z["applied_joint_target_rad"].astype(np.float64)
        q_init_all.append(z["joint_position_rad"][0].astype(np.float64))
        u_res = np.vstack([np.interp(t_out, t_in, u_in[:, j], right=u_in[-1, j]) for j in RIGHT_IDX]).T

        dq_prev = np.zeros(7, dtype=np.float64)
        for t in range(T_OUT):
            dx = -(w_can[t] * can_dx + w_pad[t] * pad_dx)
            dy = -(w_can[t] * can_dy + w_pad[t] * pad_dy)
            if abs(dx) > 1e-7 or abs(dy) > 1e-7:
                q0 = u_res[t, :7]
                qs = ik.solve_shift(q0, dx, dy, q_init=q0 + dq_prev)
                dq_prev = qs - q0
                u_res[t, :7] = qs
            else:
                dq_prev[:] = 0.0
        aligned.append(u_res)

    if not aligned:
        raise RuntimeError(f"No passing s1-* ({args.can}) demos found under {args.demo_root}")

    arr = np.stack(aligned, axis=0)
    u_nom = np.median(arr, axis=0).astype(np.float32)
    q_init_pub = np.median(np.stack(q_init_all, axis=0), axis=0).astype(np.float32)
    print(
        f"u_nom_s1_l20 ({args.can}, n={len(aligned)}): "
        f"arm_std_max={arr[:, :, :7].std(0).max():.4f} arm_std_med={np.median(arr[:, :, :7].std(0)):.4f} "
        f"hand_std_max={arr[:, :, 7:].std(0).max():.4f}"
    )
    torch.save(
        {
            "u_nom": torch.from_numpy(u_nom),
            "q_init_pub": torch.from_numpy(q_init_pub),
            "ctrl_dt_s": CTRL_DT_S,
            "n_demos": len(aligned),
            "target_can": args.can,
        },
        args.out_dir / "u_nom_s1_l20.pt",
    )

    # Precompute 7x7 XY IK delta grid [-24mm..+24mm] covering +-15mm can / +-12mm pad + margin
    coords = (-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024)
    g_len = len(coords)
    dq_grid = np.zeros((g_len, g_len, T_OUT, 7), dtype=np.float32)
    u_nom64 = u_nom.astype(np.float64)
    for ix, gx in enumerate(coords):
        for iy, gy in enumerate(coords):
            if abs(gx) < 1e-9 and abs(gy) < 1e-9:
                continue
            dq_prev = np.zeros(7, dtype=np.float64)
            for t in range(T_OUT):
                q0 = u_nom64[t, :7]
                qs = ik.solve_shift(q0, gx, gy, q_init=q0 + dq_prev)
                dq_prev = qs - q0
                dq_grid[ix, iy, t, :] = dq_prev.astype(np.float32)

    torch.save(
        {
            "coords": list(coords),
            "dq_grid": torch.from_numpy(dq_grid),
            "w_can": torch.from_numpy(w_can.astype(np.float32)),
            "w_pad": torch.from_numpy(w_pad.astype(np.float32)),
        },
        args.out_dir / "vis_ik_grid_s1_l20.pt",
    )
    print(f"Saved u_nom_s1_l20.pt and vis_ik_grid_s1_l20.pt to {args.out_dir}")


if __name__ == "__main__":
    main()
