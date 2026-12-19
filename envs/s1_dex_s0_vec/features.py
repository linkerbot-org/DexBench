"""Shared public-observation feature extraction for S1 Residual PPO (AR5-08 + O6).

Single source of truth used identically by:
  1. BCBasePolicy training (from 50 public O6 S1 traj.npz demos)
  2. Vectorized MJWarp GPU RL environment (from Warp contact kernel)
  3. Official closed-loop evaluation (from S1O6ClosedLoopEnv + NewtonTactileO6)

ZERO privileged state is ever included in Actor/BC observations.
"""
from __future__ import annotations

import numpy as np
import torch

# Public 26-DoF layout on ar508_o6_bimanual.v1:
#   0..6   : left arm (7)
#   7..13  : right arm (7)
#   14..19 : left hand (6)
#   20..25 : right hand (6: thumb_pitch, thumb_yaw, index, middle, ring, pinky)
LEFT_IDX = (0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 18, 19)
RIGHT_IDX = (7, 8, 9, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25)
RIGHT_ARM_IDX = (7, 8, 9, 10, 11, 12, 13)
RIGHT_HAND_IDX = (20, 21, 22, 23, 24, 25)

RIGHT_LOWER_NP = np.array(
    [-3.107, -2.094, -3.107, -1.047, -3.107, -0.96, -0.96, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
RIGHT_UPPER_NP = np.array(
    [3.107, 2.094, 3.107, 2.531, 3.107, 0.96, 0.96, 0.58, 1.36, 1.60, 1.60, 1.60, 1.60],
    dtype=np.float32,
)

# Empirically calibrated O6 tactile conversion (TactilePipeline.for_hand("o6")):
#   - trigger gate ~1.25 N (per-taxel 3.0 counts after Gaussian binning)
#   - linear slope ~8.65 sum-counts / Newton across 3..15+ N
O6_SUM_COUNTS_PER_N = 8.65
O6_TRIGGER_FORCE_N = 1.25
O6_FORCE_NORM_N = 12.0  # normalizes typical 0..12 N per-finger load into ~[0, 1]

# Precomputed normalized row/col coordinate grids matching O6 taxel centers / (0.5 * pad_extent_m).
# Taxel centers are inset 0.5 pitch from pad edges -> +/-9/10 for 10 rows, +/-3/4 for 4 cols.
# Note: in NewtonTactileO6, right.Thumb col_axis was flipped to +Y while preserving taxel_centres_m order
# (+0.00576 -> -0.00576), so finger 0 (Thumb) has col order +0.75 -> -0.75 while fingers 1..4 are -0.75 -> +0.75.
_ROW_COORDS_10 = np.linspace(-0.9, 0.9, 10, dtype=np.float32)[:, None]  # (10, 1)
_COL_COORDS_5x4 = np.stack(
    [
        np.linspace(0.75, -0.75, 4, dtype=np.float32),   # Thumb (+Y -> -Y in grid cols)
        np.linspace(-0.75, 0.75, 4, dtype=np.float32),   # Index (-Y -> +Y)
        np.linspace(-0.75, 0.75, 4, dtype=np.float32),   # Middle (-Y -> +Y)
        np.linspace(-0.75, 0.75, 4, dtype=np.float32),   # Ring (-Y -> +Y)
        np.linspace(-0.75, 0.75, 4, dtype=np.float32),   # Pinky (-Y -> +Y)
    ],
    axis=0,
)[:, None, :]  # (5, 1, 4)

# Control step dt matching worker.py decimation=70 at 2000Hz (0.035s = 28.57Hz)
CTRL_DT_S = 0.035
MAX_EP_STEPS = 720  # 25.2 s (demos complete in ~623-678 steps; official timeout is 30s = 857 steps)


def tactile_features_from_grid_np(tac_5x10x4: np.ndarray) -> np.ndarray:
    """Convert real NewtonTactileO6 (5, 10, 4) uint8 grid -> 20-D calibrated feature vector.

    Layout (20 dims):
      [0:5]   f_norm: per-finger normalized normal force (~f_N / 12.0, clipped to [0, 3])
      [5:10]  active: binary pad contact indicator (1.0 if sum_counts >= 3.0 else 0.0)
      [10:15] row_c : per-finger normalized row centroid in [-1, +1] (0 when inactive)
      [15:20] col_c : per-finger normalized col centroid in [-1, +1] (0 when inactive)
    """
    arr = np.asarray(tac_5x10x4, dtype=np.float32)
    if arr.shape != (5, 10, 4):
        rows = np.linspace(-0.9, 0.9, arr.shape[1], dtype=np.float32)[None, :, None]
        cols_std = np.linspace(-0.75, 0.75, arr.shape[2], dtype=np.float32)
        cols = np.stack([-cols_std, cols_std, cols_std, cols_std, cols_std], axis=0)[:, None, :]
    else:
        rows = _ROW_COORDS_10[None, :, :]
        cols = _COL_COORDS_5x4

    sums = arr.sum(axis=(1, 2))  # (5,)
    active = (sums >= 3.0).astype(np.float32)
    f_est_n = (sums / O6_SUM_COUNTS_PER_N) * active
    f_norm = np.clip(f_est_n / O6_FORCE_NORM_N, 0.0, 3.0)

    denom = np.maximum(sums, 1e-6)
    row_c = ((arr * rows).sum(axis=(1, 2)) / denom) * active
    col_c = ((arr * cols).sum(axis=(1, 2)) / denom) * active
    return np.concatenate([f_norm, active, row_c, col_c], axis=0).astype(np.float32)


def tactile_features_from_gpu_forces(
    f_ext_n: torch.Tensor,
    row_c: torch.Tensor,
    col_c: torch.Tensor,
    *,
    add_sensor_noise: bool = False,
) -> torch.Tensor:
    """Convert GPU Warp per-finger external forces & local pad centroids -> identical 20-D vector.

    Args:
      f_ext_n: (N, 5) normal contact force on each right distal pad in Newtons.
      row_c  : (N, 5) force-weighted pad row centroid in [-1, +1].
      col_c  : (N, 5) force-weighted pad col centroid in [-1, +1].
    """
    if add_sensor_noise:
        # Match NewtonTactileO6 noise_sigma=1.0 count (~0.115 N) + slight ±6% calibration jitter
        # and taxel-alignment deadzone variation (~1.6..2.7 N depending on sub-taxel contact pos)
        gain_jit = 1.0 + 0.06 * torch.randn_like(f_ext_n)
        f_noisy = torch.clamp(f_ext_n * gain_jit + 0.12 * torch.randn_like(f_ext_n), min=0.0)
        rc_noisy = torch.clamp(row_c + 0.03 * torch.randn_like(row_c), -1.0, 1.0)
        cc_noisy = torch.clamp(col_c + 0.03 * torch.randn_like(col_c), -1.0, 1.0)
        trig = 1.60 + 1.10 * torch.rand_like(f_ext_n)
    else:
        f_noisy, rc_noisy, cc_noisy = f_ext_n, row_c, col_c
        trig = 2.15

    active = (f_noisy >= trig).float()
    f_norm = torch.clamp((f_noisy * active) / O6_FORCE_NORM_N, 0.0, 3.0)
    return torch.cat([f_norm, active, rc_noisy * active, cc_noisy * active], dim=-1)


def build_bc_obs_np(
    q_r: np.ndarray,
    dq_r: np.ndarray,
    tac20: np.ndarray,
    prev_tac20: np.ndarray,
    step_idx: int,
) -> np.ndarray:
    """Build 57-D public observation for BCBasePolicy (single env numpy)."""
    dtac = np.concatenate([tac20[0:5] - prev_tac20[0:5], tac20[10:15] - prev_tac20[10:15]], axis=0)
    t_norm = np.array([min(float(step_idx) / float(MAX_EP_STEPS), 1.2)], dtype=np.float32)
    return np.concatenate(
        [
            np.asarray(q_r, dtype=np.float32),
            np.clip(np.asarray(dq_r, dtype=np.float32), -4.0, 4.0) / 2.0,
            np.asarray(tac20, dtype=np.float32),
            np.clip(dtac, -2.0, 2.0),
            t_norm,
        ],
        axis=0,
    ).astype(np.float32)


def build_bc_obs_torch(
    q_r: torch.Tensor,
    dq_r: torch.Tensor,
    tac20: torch.Tensor,
    prev_tac20: torch.Tensor,
    step_idx: torch.Tensor,
) -> torch.Tensor:
    """Build (N, 57) public observation for batched GPU BCBasePolicy."""
    dtac_f = tac20[:, 0:5] - prev_tac20[:, 0:5]
    dtac_r = tac20[:, 10:15] - prev_tac20[:, 10:15]
    dtac = torch.clamp(torch.cat([dtac_f, dtac_r], dim=-1), -2.0, 2.0)
    t_norm = torch.clamp(step_idx.float() / float(MAX_EP_STEPS), 0.0, 1.2).unsqueeze(-1)
    return torch.cat([q_r, torch.clamp(dq_r, -4.0, 4.0) / 2.0, tac20, dtac, t_norm], dim=-1)


BC_OBS_DIM = 13 + 13 + 20 + 10 + 1  # 57
ACTOR_SINGLE_DIM = 13 + 13 + 13 + 13 + 13 + 20 + 10 + 3 + 1  # 99 (q, dq, q_err, u_base, prev_res, tac20, dtac10, summary3, t_norm)

# Hard train-vs-eval seed firewall:
#   - [1, 19999]     : Public RL training seeds (allowed in S1VecResidualEnv)
#   - [20261, 20265] : Public local dev eval seeds (vtla-sim local_eval)
#   - [30001, ...]   : Held-out ablation / monthly hidden suites (STRICTLY DISJOINT)
TRAIN_SEED_MIN = 1
TRAIN_SEED_MAX = 19999


def assert_train_seed(seed: int) -> int:
    s = int(seed)
    if not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX):
        raise ValueError(
            f"seed={s} is outside the public training range [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}]. "
            "Evaluation seeds (>=20000) and hidden suite seeds are strictly disallowed for training."
        )
    return s


def build_actor_obs_single_torch(
    q_r: torch.Tensor,
    dq_r: torch.Tensor,
    u_prev_r: torch.Tensor,
    u_base_r: torch.Tensor,
    prev_res_r: torch.Tensor,
    tac20: torch.Tensor,
    prev_tac20: torch.Tensor,
    step_idx: torch.Tensor,
) -> torch.Tensor:
    """Build (N, 99) 100% public Actor observation (shared identically by training & eval)."""
    q_err = torch.clamp(u_prev_r - q_r, -1.0, 1.0)
    dtac_f = tac20[:, 0:5] - prev_tac20[:, 0:5]
    dtac_r = tac20[:, 10:15] - prev_tac20[:, 10:15]
    dtac = torch.clamp(torch.cat([dtac_f, dtac_r], dim=-1), -2.0, 2.0)

    f_tot = tac20[:, 0:5].sum(dim=-1, keepdim=True) / 3.0
    n_pads = tac20[:, 5:10].sum(dim=-1, keepdim=True) / 5.0
    mean_row_c = (tac20[:, 10:15] * tac20[:, 5:10]).sum(dim=-1, keepdim=True) / torch.clamp(
        tac20[:, 5:10].sum(dim=-1, keepdim=True), min=1.0
    )
    summary3 = torch.cat([f_tot, n_pads, mean_row_c], dim=-1)
    t_norm = torch.clamp(step_idx.float() / float(MAX_EP_STEPS), 0.0, 1.2).unsqueeze(-1)
    return torch.cat(
        [
            q_r,
            torch.clamp(dq_r, -4.0, 4.0) / 2.0,
            q_err,
            u_base_r,
            prev_res_r,
            tac20,
            dtac,
            summary3,
            t_norm,
        ],
        dim=-1,
    )
