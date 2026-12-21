"""Zero-leakage step-0 public head_left RGB detector for S4 (blue bottle cap on black table)."""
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

# Public nominal O6 S4 bottle world XY
_CAP_NOM_XY = np.array([0.547228, 0.517504], dtype=np.float64)


def localize_jar_from_head_rgb(rgb_hwc: np.ndarray) -> dict[str, float]:
    """Estimate (dx, dy) of S4 jar/lid assembly strictly from step-0 public head_left RGB."""
    arr = np.asarray(rgb_hwc)
    if arr.ndim != 3:
        return {"dx": 0.0, "dy": 0.0}
    if arr.shape[0] != 1600 or arr.shape[1] != 2592:
        arr = np.asarray(Image.fromarray(arr).convert("RGB").resize((2592, 1600), Image.BILINEAR))
    r = arr[700:1150, 1500:2000].astype(np.float32)
    m = binary_opening((r[:, :, 2] - r[:, :, 0] > 60.0) & (r[:, :, 2] > 110.0), iterations=2)
    l, n = label(m)
    if n == 0:
        return {"dx": 0.0, "dy": 0.0}
    best = int(np.argmax(np.bincount(l.ravel())[1:])) + 1
    ys, xs = np.where(l == best)
    if len(xs) < 2000:
        return {"dx": 0.0, "dy": 0.0}
    dw = _R_WO @ np.array([((1500.0 + float(xs.mean())) - _CX) / _FX, ((700.0 + float(ys.mean())) - _CY) / _FY, 1.0], dtype=np.float64)
    p = (_T_WO + ((1.14 - _T_WO[2]) / dw[2]) * dw)[:2] - _CAP_NOM_XY
    return {"dx": float(np.clip(p[0], -0.015, 0.015)), "dy": float(np.clip(p[1], -0.015, 0.015))}
