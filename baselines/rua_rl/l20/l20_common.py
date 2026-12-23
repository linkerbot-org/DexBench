"""Shared L20 (ar508_l20_bimanual.v1) constants, tactile features, and obs builders.

Single source of truth shared across:
  - GPU-vectorized MJWarp RL training envs (S1, S2, S3, S5)
  - Standalone zero-simulator inference backends (RUA + RL L20 server)
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows lightweight CPU/CI imports without PyTorch
    torch = None  # type: ignore[assignment]

# Public 46-DoF layout on ar508_l20_bimanual.v1:
#   0..6   : left arm (7)
#   7..13  : right arm (7)
#   14..29 : left hand (16)
#   30..45 : right hand (16)
LEFT_ARM_IDX: tuple[int, ...] = tuple(range(0, 7))
RIGHT_ARM_IDX: tuple[int, ...] = tuple(range(7, 14))
LEFT_HAND_IDX: tuple[int, ...] = tuple(range(14, 30))
RIGHT_HAND_IDX: tuple[int, ...] = tuple(range(30, 46))
LEFT_IDX: tuple[int, ...] = LEFT_ARM_IDX + LEFT_HAND_IDX      # 23
RIGHT_IDX: tuple[int, ...] = RIGHT_ARM_IDX + RIGHT_HAND_IDX   # 23

ARM_LOWER_7 = [-3.1067, -2.0944, -3.1067, -1.0472, -3.1067, -0.9599, -0.9599]
ARM_UPPER_7 = [3.1067, 2.0944, 3.1067, 2.5307, 3.1067, 0.9599, 0.9599]
HAND_LOWER_16 = [
    0.0, 0.0, 0.0, 0.0,        # thumb: cmc_roll, cmc_yaw, cmc_pitch, mcp
    -0.23, 0.0, 0.0,           # index: mcp_roll, mcp_pitch, pip
    -0.23, 0.0, 0.0,           # middle
    -0.23, 0.0, 0.0,           # ring
    -0.23, 0.0, 0.0,           # pinky
]
HAND_UPPER_16 = [
    1.39, 1.57, 0.83, 1.25,
    0.23, 1.22, 1.75,
    0.23, 1.22, 1.75,
    0.23, 1.22, 1.75,
    0.23, 1.22, 1.75,
]

RIGHT_LOWER_23_NP = np.array(ARM_LOWER_7 + HAND_LOWER_16, dtype=np.float32)
RIGHT_UPPER_23_NP = np.array(ARM_UPPER_7 + HAND_UPPER_16, dtype=np.float32)
LOWER_46_NP = np.array(ARM_LOWER_7 * 2 + HAND_LOWER_16 * 2, dtype=np.float32)
UPPER_46_NP = np.array(ARM_UPPER_7 * 2 + HAND_UPPER_16 * 2, dtype=np.float32)

# Calibrated LinkerHand L20 (5x12x6) tactile constants (ghcr.io/luban-arena/vtla-sim:v1.4.0):
#   gain_counts_per_n=12.75, trigger_force_n=0.5 (per-taxel), contact_counts_threshold=3.0,
#   max_plane_offset_m=0.006, saturation_counts=255, shape=(5, 12, 6)
#   All 10 distal pads share row_ax=[0, 0, -1], col_ax=[0, 1, 0], nrm=[1, 0, 0].
L20_GAIN_COUNTS_PER_N = 12.75
L20_FORCE_NORM_N = 12.0
L20_MAX_PLANE_OFFSET_M = 0.006

# Finger order: 0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Pinky/Little
L20_R_PAD_ORIG_X = (0.00839, 0.000912, 0.000872, 0.000893, 0.000900)
L20_R_PAD_ORIG_Y = (-0.000125, 0.002000, 0.002000, 0.002000, 0.002000)
L20_R_PAD_ORIG_Z = (0.013000, 0.008000, 0.008000, 0.008000, 0.008000)
L20_R_PAD_ROW_HALF = (0.5 * 0.01050, 0.5 * 0.01150, 0.5 * 0.01150, 0.5 * 0.01150, 0.5 * 0.01150)
L20_R_PAD_COL_HALF = (0.5 * 0.01675, 0.5 * 0.01150, 0.5 * 0.01150, 0.5 * 0.01150, 0.5 * 0.01150)

L20_L_PAD_ORIG_X = (0.009013, 0.000903, 0.000846, 0.000757, 0.000698)
L20_L_PAD_ORIG_Y = (0.000125, 0.000000, 0.000000, 0.000000, 0.000000)
L20_L_PAD_ORIG_Z = (0.013325, 0.012175, 0.011675, 0.013125, 0.012850)
L20_L_PAD_ROW_HALF = (0.5 * 0.01385, 0.5 * 0.01415, 0.5 * 0.01485, 0.5 * 0.01265, 0.5 * 0.01550)
L20_L_PAD_COL_HALF = (0.5 * 0.00970, 0.5 * 0.00790, 0.5 * 0.00870, 0.5 * 0.00870, 0.5 * 0.00900)

# Normalized taxel centers inset 0.5 pitch from pad edges (12 rows, 6 cols)
_ROW_COORDS_12 = np.linspace(-11.0 / 12.0, 11.0 / 12.0, 12, dtype=np.float32)[None, :, None]
_COL_COORDS_6 = np.linspace(-5.0 / 6.0, 5.0 / 6.0, 6, dtype=np.float32)[None, None, :]

CTRL_DT_S = 0.035  # 2000Hz / decimation=70 = 28.57 Hz
S1_MAX_EP_STEPS = 700  # 24.5 s (L20 S1 demos finish in 20.6..22.1 s; timeout=30s)
S1_ACTOR_SINGLE_DIM = 23 * 5 + 20 + 10 + 3 + 1  # 149
S5_MAX_EP_STEPS = 960  # 33.6 s (timeout=35s)
S5_ACTOR_SINGLE_DIM = 46 * 5 + 40 + 20 + 6 + 1  # 297

TRAIN_SEED_MIN = 1
TRAIN_SEED_MAX = 19999


def assert_train_seed(seed: int) -> int:
    """Enforce strict train-vs-eval seed firewall (public training seeds: [1, 19999])."""
    s = int(seed)
    if not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX):
        raise ValueError(
            f"Refusing to run RL training with seed={s}: public training seeds must be in "
            f"[{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}] to stay disjoint from dev eval [20261, 20265] "
            f"and held-out/hidden evaluation suites (30001+)."
        )
    return s


def tactile_features_from_grid_l20_np(tac_5x12x6: np.ndarray) -> np.ndarray:
    """Convert real (5, 12, 6) uint8 L20 tactile grid -> 20-D calibrated feature vector.

    Layout (20 dims):
      [0:5]   f_norm: per-finger normalized normal force (~f_N / 12.0, clipped to [0, 3])
      [5:10]  active: binary pad contact indicator (1.0 if sum_counts >= 3.0 else 0.0)
      [10:15] row_c : per-finger normalized row centroid in [-1, +1] (0 when inactive)
      [15:20] col_c : per-finger normalized col centroid in [-1, +1] (0 when inactive)
    """
    arr = np.asarray(tac_5x12x6, dtype=np.float32)
    if arr.shape == (5, 12, 6):
        rows, cols = _ROW_COORDS_12, _COL_COORDS_6
    else:
        nr, nc = int(arr.shape[1]), int(arr.shape[2])
        rows = np.linspace(-(nr - 1) / nr, (nr - 1) / nr, nr, dtype=np.float32)[None, :, None]
        cols = np.linspace(-(nc - 1) / nc, (nc - 1) / nc, nc, dtype=np.float32)[None, None, :]
    sums = arr.sum(axis=(1, 2))
    active = (sums >= 3.0).astype(np.float32)
    f_est_n = (sums / L20_GAIN_COUNTS_PER_N) * active
    f_norm = np.clip(f_est_n / L20_FORCE_NORM_N, 0.0, 3.0)
    denom = np.maximum(sums, 1e-6)
    row_c = ((arr * rows).sum(axis=(1, 2)) / denom) * active
    col_c = ((arr * cols).sum(axis=(1, 2)) / denom) * active
    return np.concatenate([f_norm, active, row_c, col_c], axis=0).astype(np.float32)


def tactile_features_from_gpu_forces_l20(
    f_ext_n: torch.Tensor,
    row_c: torch.Tensor,
    col_c: torch.Tensor,
    *,
    add_sensor_noise: bool = False,
) -> torch.Tensor:
    """Convert GPU Warp per-finger external forces & local pad centroids -> 20-D vector."""
    if add_sensor_noise:
        # L20 has noise_sigma=0.0 & 0.5N per-taxel trigger (~0.8..2.2N pad sum depending on Gaussian spread)
        gain_jit = 1.0 + 0.05 * torch.randn_like(f_ext_n)
        f_noisy = torch.clamp(f_ext_n * gain_jit + 0.05 * torch.randn_like(f_ext_n), min=0.0)
        rc_noisy = torch.clamp(row_c + 0.03 * torch.randn_like(row_c), -1.0, 1.0)
        cc_noisy = torch.clamp(col_c + 0.03 * torch.randn_like(col_c), -1.0, 1.0)
        trig = 0.70 + 1.30 * torch.rand_like(f_ext_n)
    else:
        f_noisy, rc_noisy, cc_noisy = f_ext_n, row_c, col_c
        trig = 1.20
    active = (f_noisy >= trig).float()
    f_norm = torch.clamp((f_noisy * active) / L20_FORCE_NORM_N, 0.0, 3.0)
    return torch.cat([f_norm, active, rc_noisy * active, cc_noisy * active], dim=-1)


def _tac_sum3(tac: torch.Tensor) -> torch.Tensor:
    f_tot = tac[:, 0:5].sum(dim=-1, keepdim=True) / 3.0
    n_pads = tac[:, 5:10].sum(dim=-1, keepdim=True) / 5.0
    mr = (tac[:, 10:15] * tac[:, 5:10]).sum(dim=-1, keepdim=True) / torch.clamp(
        tac[:, 5:10].sum(dim=-1, keepdim=True), min=1.0
    )
    return torch.cat([f_tot, n_pads, mr], dim=-1)


def build_single_arm_l20_actor_obs(
    q_r: torch.Tensor,
    dq_r: torch.Tensor,
    u_prev_r: torch.Tensor,
    u_base_r: torch.Tensor,
    prev_res_r: torch.Tensor,
    tac20: torch.Tensor,
    prev_tac20: torch.Tensor,
    step_idx: torch.Tensor,
    max_ep_steps: int = S1_MAX_EP_STEPS,
) -> torch.Tensor:
    """Build (N, 149) public Actor observation for 23-DoF L20 right arm+hand."""
    q_err = torch.clamp(u_prev_r - q_r, -1.0, 1.0)
    dtac = torch.clamp(
        torch.cat([tac20[:, 0:5] - prev_tac20[:, 0:5], tac20[:, 10:15] - prev_tac20[:, 10:15]], dim=-1),
        -2.0,
        2.0,
    )
    t_norm = torch.clamp(step_idx.float() / float(max_ep_steps), 0.0, 1.2).unsqueeze(-1)
    return torch.cat(
        [q_r, torch.clamp(dq_r, -4.0, 4.0) / 2.0, q_err, u_base_r, prev_res_r, tac20, dtac, _tac_sum3(tac20), t_norm],
        dim=-1,
    )


def build_bimanual_l20_actor_obs(
    q: torch.Tensor,
    dq: torch.Tensor,
    u_prev: torch.Tensor,
    u_base: torch.Tensor,
    prev_res: torch.Tensor,
    tac_l: torch.Tensor,
    tac_r: torch.Tensor,
    prev_tac_l: torch.Tensor,
    prev_tac_r: torch.Tensor,
    step_idx: torch.Tensor,
    max_ep_steps: int = S5_MAX_EP_STEPS,
) -> torch.Tensor:
    """Build (N, 297) public Actor observation for 46-DoF L20 bimanual arm+hand."""
    q_err = torch.clamp(u_prev - q, -1.0, 1.0)
    dtac_l = torch.clamp(
        torch.cat([tac_l[:, 0:5] - prev_tac_l[:, 0:5], tac_l[:, 10:15] - prev_tac_l[:, 10:15]], dim=-1),
        -2.0,
        2.0,
    )
    dtac_r = torch.clamp(
        torch.cat([tac_r[:, 0:5] - prev_tac_r[:, 0:5], tac_r[:, 10:15] - prev_tac_r[:, 10:15]], dim=-1),
        -2.0,
        2.0,
    )
    t_norm = torch.clamp(step_idx.float() / float(max_ep_steps), 0.0, 1.2).unsqueeze(-1)
    return torch.cat(
        [
            q,
            torch.clamp(dq, -4.0, 4.0) / 2.0,
            q_err,
            u_base,
            prev_res,
            tac_l,
            tac_r,
            dtac_l,
            dtac_r,
            _tac_sum3(tac_l),
            _tac_sum3(tac_r),
            t_norm,
        ],
        dim=-1,
    )
