#!/usr/bin/env python3
"""Build canonical 28.57 Hz LinkerHand L20 S5 (46-DoF) nominal prior u_nom_s5_l20.pt & dual-arm IK grids.

Runs purely on CPU from the public `DexGaugeDataset/s5_tactile_handover` demonstrations
without requiring Isaac Sim or a simulator container.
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

T_OUT = 960  # 33.6 s (official timeout 35.0 s)
LO_7 = np.array(ARM_LOWER_7, dtype=np.float64) + 1e-4
HI_7 = np.array(ARM_UPPER_7, dtype=np.float64) - 1e-4


def _sample_s5_demo_layout(seed: int) -> dict[str, float]:
    """Reconstruct public S5 demo layout offsets from the public episode seed."""
    rng = np.random.default_rng(int(seed))
    ho_dx = float(rng.uniform(-0.015, 0.015))
    ho_dy = float(rng.uniform(-0.015, 0.015))
    ho_dz = float(rng.uniform(-0.015, 0.015))
    _ho_yaw = float(rng.uniform(-0.12, 0.12))
    bin_dx = float(rng.uniform(-0.018, 0.018))
    bin_dy = float(rng.uniform(-0.018, 0.018))
    _bin_yaw = float(rng.uniform(-0.10, 0.10))
    item_dx = float(rng.uniform(-0.02, 0.02))
    item_dy = float(rng.uniform(-0.02, 0.02))
    _item_yaw = float(rng.uniform(-0.08, 0.08))
    return {
        "item_dx": item_dx,
        "item_dy": item_dy,
        "ho_dx": ho_dx,
        "ho_dy": ho_dy,
        "ho_dz": ho_dz,
        "bin_dx": bin_dx,
        "bin_dy": bin_dy,
    }


def _cos_ramp(t_s: np.ndarray, t0: float, t1: float) -> np.ndarray:
    u = np.clip((t_s - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(math.pi * u))


def build_blend_weights(T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_s = np.arange(T, dtype=np.float64) * CTRL_DT_S
    w_item_l = _cos_ramp(t_s, 0.0, 2.0) * (1.0 - _cos_ramp(t_s, 10.5, 13.5))
    w_ho_l = _cos_ramp(t_s, 10.5, 13.5)
    w_ho_r = _cos_ramp(t_s, 1.5, 4.0) * (1.0 - _cos_ramp(t_s, 22.8, 25.6))
    w_bin_r = _cos_ramp(t_s, 22.8, 25.6)
    return w_item_l, w_ho_l, w_ho_r, w_bin_r


def _solve_shift(kin: ArmKinematics, q_nom: np.ndarray, dp_xyz: np.ndarray, q_init: np.ndarray | None = None) -> np.ndarray:
    if float(np.linalg.norm(dp_xyz)) < 1e-7:
        return q_nom.copy()
    p0, r0, _ = kin.fk_and_jacobian(q_nom)
    p_tgt = p0 + dp_xyz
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
    ap = argparse.ArgumentParser(description="Build L20 S5 nominal prior and dual-arm visual IK grids from public demos")
    ap.add_argument("--demo-root", type=Path, required=True, help="Path to DexGaugeDataset/s5_tactile_handover")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    kin_l = ArmKinematics(L20_LEFT_ARM_CHAIN)
    kin_r = ArmKinematics(L20_RIGHT_ARM_CHAIN)
    w_item_l, w_ho_l, w_ho_r, w_bin_r = build_blend_weights(T_OUT)
    t_out = np.arange(T_OUT, dtype=np.float64) * CTRL_DT_S

    aligned, q_init_all = [], []
    for _ep_name, meta, z in iter_public_demos(args.demo_root, ep_prefix="s5-", task_slug="s5_tactile_handover"):
        if not meta.get("verdict", {}).get("passed"):
            continue
        prm = _sample_s5_demo_layout(int(meta["seed"]))
        t_in = z["time_s"].astype(np.float64)
        u_in = z["applied_joint_target_rad"].astype(np.float64)
        q_init_all.append(z["joint_position_rad"][0].astype(np.float64))
        ur = np.vstack([np.interp(t_out, t_in, u_in[:, j], right=u_in[-1, j]) for j in range(46)]).T

        dql_p = np.zeros(7, dtype=np.float64)
        dqr_p = np.zeros(7, dtype=np.float64)
        for t in range(T_OUT):
            dp_l = np.array([
                -(w_item_l[t] * prm["item_dx"] + w_ho_l[t] * prm["ho_dx"]),
                -(w_item_l[t] * prm["item_dy"] + w_ho_l[t] * prm["ho_dy"]),
                -(w_ho_l[t] * prm["ho_dz"]),
            ])
            dp_r = np.array([
                -(w_ho_r[t] * prm["ho_dx"] + w_bin_r[t] * prm["bin_dx"]),
                -(w_ho_r[t] * prm["ho_dy"] + w_bin_r[t] * prm["bin_dy"]),
                -(w_ho_r[t] * prm["ho_dz"]),
            ])
            if float(np.linalg.norm(dp_l)) > 1e-7:
                q0 = ur[t, 0:7]
                qs = _solve_shift(kin_l, q0, dp_l, q0 + dql_p)
                dql_p = qs - q0
                ur[t, 0:7] = qs
            if float(np.linalg.norm(dp_r)) > 1e-7:
                q0 = ur[t, 7:14]
                qs = _solve_shift(kin_r, q0, dp_r, q0 + dqr_p)
                dqr_p = qs - q0
                ur[t, 7:14] = qs
        aligned.append(ur)

    if not aligned:
        raise RuntimeError(f"No passing s5-* demos found under {args.demo_root}")

    arr = np.stack(aligned, axis=0)
    u_nom = np.median(arr, axis=0).astype(np.float32)
    q_init_pub = np.median(np.stack(q_init_all, axis=0), axis=0).astype(np.float32)
    print(f"u_nom_s5_l20 (n={len(aligned)}): LA_std={arr[:, :, 0:7].std(0).max():.4f} RA_std={arr[:, :, 7:14].std(0).max():.4f}")
    torch.save(
        {"u_nom": torch.from_numpy(u_nom), "q_init_pub": torch.from_numpy(q_init_pub), "ctrl_dt_s": CTRL_DT_S, "n_demos": len(aligned)},
        args.out_dir / "u_nom_s5_l20.pt",
    )

    coords = (-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024)
    g_len = len(coords)
    dq_l = np.zeros((g_len, g_len, T_OUT, 7), dtype=np.float32)
    dq_r = np.zeros((g_len, g_len, T_OUT, 7), dtype=np.float32)
    u64 = u_nom.astype(np.float64)
    for ix, gx in enumerate(coords):
        for iy, gy in enumerate(coords):
            if abs(gx) < 1e-9 and abs(gy) < 1e-9:
                continue
            dp = np.array([gx, gy, 0.0], dtype=np.float64)
            dl_p = np.zeros(7, dtype=np.float64)
            dr_p = np.zeros(7, dtype=np.float64)
            for t in range(T_OUT):
                if w_item_l[t] > 1e-4:
                    ql0 = u64[t, 0:7]
                    qls = _solve_shift(kin_l, ql0, dp, ql0 + dl_p)
                    dl_p = qls - ql0
                    dq_l[ix, iy, t] = dl_p.astype(np.float32)
                if w_bin_r[t] > 1e-4:
                    qr0 = u64[t, 7:14]
                    qrs = _solve_shift(kin_r, qr0, dp, qr0 + dr_p)
                    dr_p = qrs - qr0
                    dq_r[ix, iy, t] = dr_p.astype(np.float32)

    torch.save(
        {
            "coords": list(coords),
            "dq_grid_L": torch.from_numpy(dq_l),
            "dq_grid_R": torch.from_numpy(dq_r),
            "w_item_L": torch.from_numpy(w_item_l.astype(np.float32)),
            "w_bin_R": torch.from_numpy(w_bin_r.astype(np.float32)),
        },
        args.out_dir / "vis_ik_grid_s5_l20.pt",
    )
    print(f"Saved u_nom_s5_l20.pt and vis_ik_grid_s5_l20.pt to {args.out_dir}")


if __name__ == "__main__":
    main()
