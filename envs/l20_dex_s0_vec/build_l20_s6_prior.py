#!/usr/bin/env python3
"""Build LinkerHand L20 S6 (46-DoF) bimanual nominal prior u_nom_s6_l20.pt & vis_ik_grid_s6_l20.pt.

Runs purely on CPU from the public `DexGaugeDataset/s6_vbd_cup_stack` demonstrations
for use with `baselines/rua_rl/l20/l20_s6_skill.py`.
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

from l20_common import ARM_LOWER_7, ARM_UPPER_7, CTRL_DT_S  # noqa: E402
from l20_kinematics import ArmKinematics, L20_LEFT_ARM_CHAIN, L20_RIGHT_ARM_CHAIN  # noqa: E402

T_OUT = 500  # 17.5 s (L20 S6 demos finish cleanly at ~17.24 s)
CUP_A_NOM_XY = np.array([0.52, 0.50], dtype=np.float64)
CUP_B_NOM_XY = np.array([0.52, 0.72], dtype=np.float64)
LO_7 = np.array(ARM_LOWER_7, dtype=np.float64) + 1e-4
HI_7 = np.array(ARM_UPPER_7, dtype=np.float64) - 1e-4


def _cos_ramp(t_s: np.ndarray, t0: float, t1: float) -> np.ndarray:
    u = np.clip((t_s - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(math.pi * u))


def build_blend_weights_l20(T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_s = np.arange(T, dtype=np.float64) * CTRL_DT_S
    w_a_r = _cos_ramp(t_s, 0.0, 1.9) * (1.0 - _cos_ramp(t_s, 8.0, 9.1))
    w_b_r_x = _cos_ramp(t_s, 8.0, 9.1)
    w_b_l_x = _cos_ramp(t_s, 0.0, 1.9)
    w_b_l_y = _cos_ramp(t_s, 0.0, 1.9) * (1.0 - _cos_ramp(t_s, 5.9, 7.6)) + _cos_ramp(t_s, 12.9, 14.3)
    return w_a_r, w_b_r_x, w_b_l_x, np.clip(w_b_l_y, 0.0, 1.0)


def _solve_shift(kin: ArmKinematics, q_nom: np.ndarray, dx: float, dy: float, q_init: np.ndarray | None = None) -> np.ndarray:
    if abs(dx) < 1e-7 and abs(dy) < 1e-7:
        return q_nom.copy()
    p0, r0, _ = kin.fk_and_jacobian(q_nom)
    p_tgt = p0 + np.array([dx, dy, 0.0], dtype=np.float64)
    q = q_nom.copy() if q_init is None else q_init.copy()
    eye6 = 1e-4 * np.eye(6, dtype=np.float64)
    for _ in range(6):
        p, r, jac = kin.fk_and_jacobian(q)
        e_pos = p_tgt - p
        dr = r0 @ r.T
        e_rot = 0.5 * np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]], dtype=np.float64)
        err = np.concatenate([e_pos, e_rot], axis=0)
        if float(np.linalg.norm(e_pos)) < 4e-5 and float(np.linalg.norm(e_rot)) < 4e-4:
            break
        j_pinv = jac.T @ np.linalg.inv(jac @ jac.T + eye6)
        dq = j_pinv @ err + (np.eye(7) - j_pinv @ jac) @ (0.15 * (q_nom - q))
        q = np.clip(q + np.clip(dq, -0.15, 0.15), LO_7, HI_7)
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description="Build L20 S6 nominal prior and dual-arm visual IK grids from public demos")
    ap.add_argument("--demo-root", type=Path, required=True, help="Path to DexGaugeDataset/s6_vbd_cup_stack")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    kin_l = ArmKinematics(L20_LEFT_ARM_CHAIN)
    kin_r = ArmKinematics(L20_RIGHT_ARM_CHAIN)
    w_a_r, w_b_r_x, w_b_l_x, w_b_l_y = build_blend_weights_l20(T_OUT)
    t_out = np.arange(T_OUT, dtype=np.float64) * CTRL_DT_S

    aligned = []
    for _ep_name, meta, z in iter_public_demos(args.demo_root, ep_prefix="s6-", task_slug="s6_vbd_cup_stack"):
        if not meta.get("verdict", {}).get("passed"):
            continue
        ax, ay, bx, by = [float(v) for v in meta["layout_parameters"][:4]]
        adx, ady = ax - CUP_A_NOM_XY[0], ay - CUP_A_NOM_XY[1]
        bdx, bdy = bx - CUP_B_NOM_XY[0], by - CUP_B_NOM_XY[1]
        t_in = z["time_s"].astype(np.float64)
        u_in = z["applied_joint_target_rad"].astype(np.float64)
        ur = np.vstack([np.interp(t_out, t_in, u_in[:, j], right=u_in[-1, j]) for j in range(46)]).T

        dql_prev = np.zeros(7, dtype=np.float64)
        dqr_prev = np.zeros(7, dtype=np.float64)
        for t in range(T_OUT):
            lx, ly = -w_b_l_x[t] * bdx, -w_b_l_y[t] * bdy
            rx, ry = -(w_a_r[t] * adx + w_b_r_x[t] * bdx), -w_a_r[t] * ady
            if abs(lx) > 1e-7 or abs(ly) > 1e-7:
                q0 = ur[t, 0:7]
                qs = _solve_shift(kin_l, q0, lx, ly, q0 + dql_prev)
                dql_prev = qs - q0
                ur[t, 0:7] = qs
            if abs(rx) > 1e-7 or abs(ry) > 1e-7:
                q0 = ur[t, 7:14]
                qs = _solve_shift(kin_r, q0, rx, ry, q0 + dqr_prev)
                dqr_prev = qs - q0
                ur[t, 7:14] = qs
        aligned.append(ur)

    if not aligned:
        raise RuntimeError(f"No passing s6-* demos found under {args.demo_root}")

    arr = np.stack(aligned, axis=0)
    u_nom = np.median(arr, axis=0).astype(np.float32)
    print(
        f"u_nom_s6_l20 (n={len(aligned)}): "
        f"LA_std_max={arr[:, :, 0:7].std(0).max():.5f} RA_std_max={arr[:, :, 7:14].std(0).max():.5f} "
        f"LH_std_max={arr[:, :, 14:30].std(0).max():.5f} RH_std_max={arr[:, :, 30:46].std(0).max():.5f}"
    )
    torch.save({"u_nom": torch.from_numpy(u_nom), "ctrl_dt_s": CTRL_DT_S, "n_demos": len(aligned)}, args.out_dir / "u_nom_s6_l20.pt")

    coords = (-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024)
    g_len = len(coords)
    dq_l = np.zeros((g_len, g_len, T_OUT, 7), dtype=np.float32)
    dq_r = np.zeros((g_len, g_len, T_OUT, 7), dtype=np.float32)
    u64 = u_nom.astype(np.float64)
    for ix, gx in enumerate(coords):
        for iy, gy in enumerate(coords):
            if abs(gx) < 1e-9 and abs(gy) < 1e-9:
                continue
            dl_p = np.zeros(7, dtype=np.float64)
            dr_p = np.zeros(7, dtype=np.float64)
            for t in range(T_OUT):
                ql0 = u64[t, 0:7]
                qls = _solve_shift(kin_l, ql0, gx, gy, ql0 + dl_p)
                dl_p = qls - ql0
                dq_l[ix, iy, t] = dl_p.astype(np.float32)
                qr0 = u64[t, 7:14]
                qrs = _solve_shift(kin_r, qr0, gx, gy, qr0 + dr_p)
                dr_p = qrs - qr0
                dq_r[ix, iy, t] = dr_p.astype(np.float32)

    torch.save(
        {
            "coords": list(coords),
            "dq_grid_L": torch.from_numpy(dq_l),
            "dq_grid_R": torch.from_numpy(dq_r),
            "w_a_R": torch.from_numpy(w_a_r.astype(np.float32)),
            "w_b_R_x": torch.from_numpy(w_b_r_x.astype(np.float32)),
            "w_b_L_x": torch.from_numpy(w_b_l_x.astype(np.float32)),
            "w_b_L_y": torch.from_numpy(w_b_l_y.astype(np.float32)),
        },
        args.out_dir / "vis_ik_grid_s6_l20.pt",
    )
    print(f"Saved u_nom_s6_l20.pt and vis_ik_grid_s6_l20.pt to {args.out_dir}")


if __name__ == "__main__":
    main()
