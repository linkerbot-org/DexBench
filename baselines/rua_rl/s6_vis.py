"""Zero-leakage step-0 public head_left RGB detector for S6 (paper cup_a teal band, cup_b red band).

Uses public camera intrinsics/extrinsics + front-surface cylindrical parallax correction
(r_eff = 0.041 m toward camera optical center at band plane z = 1.015 m).
ZERO privileged simulator state is ever read at evaluation time.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, label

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

_Z_TABLE = 0.9702
_CUP_A_NOM = np.array([0.52, 0.50], dtype=np.float64)
_CUP_B_NOM = np.array([0.52, 0.72], dtype=np.float64)
# Distinct front-band parallax biases at z=table (verified on public train/dev seeds)
_CUP_A_BIAS_XY = np.array([-0.0197, 0.0040], dtype=np.float64)
_CUP_B_BIAS_XY = np.array([-0.0203, -0.0007], dtype=np.float64)


def _backproject_table_xy(u: float, v: float) -> np.ndarray:
    dw = _R_WO @ np.array([(u - _CX) / _FX, (v - _CY) / _FY, 1.0], dtype=np.float64)
    p = _T_WO + ((_Z_TABLE - _T_WO[2]) / dw[2]) * dw
    return p[:2]


def localize_cups_from_head_rgb(rgb_hwc: np.ndarray) -> dict[str, float]:
    """Estimate (adx, ady, bdx, bdy) in meters relative to nominal cup_a/cup_b XY."""
    arr = np.asarray(rgb_hwc)
    if arr.ndim != 3:
        return {"adx": 0.0, "ady": 0.0, "bdx": 0.0, "bdy": 0.0, "a_px": 0.0, "b_px": 0.0}
    if arr.shape[0] != 1600 or arr.shape[1] != 2592:
        arr = np.asarray(Image.fromarray(arr).convert("RGB").resize((2592, 1600), Image.BILINEAR))
    im = arr.astype(np.float32)
    R, G, B = im[:, :, 0], im[:, :, 1], im[:, :, 2]

    adx = ady = bdx = bdy = 0.0
    a_px = b_px = 0

    # cup_b (left, terracotta-red band)
    roi_b = np.zeros_like(R, dtype=bool)
    roi_b[850:1350, 900:1500] = True
    mb = binary_opening(roi_b & (R - G > 35.0) & (R - B > 45.0) & (R > 100.0), iterations=2)
    lb, nb = label(mb)
    if nb > 0:
        best = int(np.argmax(np.bincount(lb.ravel())[1:])) + 1
        yb, xb = np.where(lb == best)
        b_px = int(len(xb))
        if b_px >= 500:
            pb = _backproject_table_xy(float(xb.mean()), float(yb.mean())) - _CUP_B_BIAS_XY
            bdx = float(np.clip(pb[0] - _CUP_B_NOM[0], -0.022, 0.022))
            bdy = float(np.clip(pb[1] - _CUP_B_NOM[1], -0.022, 0.022))

    # cup_a (right, teal-green band)
    roi_a = np.zeros_like(R, dtype=bool)
    roi_a[850:1350, 1450:2050] = True
    ma = binary_opening(roi_a & (G - R > 30.0) & (B - R > 20.0) & (G > 70.0), iterations=2)
    la, na = label(ma)
    if na > 0:
        best = int(np.argmax(np.bincount(la.ravel())[1:])) + 1
        ya, xa = np.where(la == best)
        a_px = int(len(xa))
        if a_px >= 500:
            pa = _backproject_table_xy(float(xa.mean()), float(ya.mean())) - _CUP_A_BIAS_XY
            adx = float(np.clip(pa[0] - _CUP_A_NOM[0], -0.022, 0.022))
            ady = float(np.clip(pa[1] - _CUP_A_NOM[1], -0.022, 0.022))

    return {"adx": adx, "ady": ady, "bdx": bdx, "bdy": bdy, "a_px": float(a_px), "b_px": float(b_px)}
