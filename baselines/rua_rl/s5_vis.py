"""Zero-leakage step-0 public head_left RGB detector for S5 (yellow cracker box + blue place_bin)."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, label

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

# Calibrated on lit RTX 384x384 renders
_ITEM_NOM_XY = np.array([0.60421, 0.78581], dtype=np.float64)
_BIN_CORNER_NOM_XY = np.array([0.57823, 0.51931], dtype=np.float64)


def _bp(u: float, v: float, z: float) -> np.ndarray:
    dw = _R_WO @ np.array([(u - _CX) / _FX, (v - _CY) / _FY, 1.0], dtype=np.float64)
    return (_T_WO + ((z - _T_WO[2]) / dw[2]) * dw)[:2]


def localize_item_and_bin_from_head_rgb(rgb_hwc: np.ndarray) -> dict[str, float]:
    """Estimate (item_dx, item_dy, bin_dx, bin_dy) strictly from step-0 public head_left RGB."""
    arr = np.asarray(rgb_hwc)
    if arr.ndim != 3:
        return {"item_dx": 0.0, "item_dy": 0.0, "bin_dx": 0.0, "bin_dy": 0.0}
    if arr.shape[0] != 1600 or arr.shape[1] != 2592:
        arr = np.asarray(Image.fromarray(arr).convert("RGB").resize((2592, 1600), Image.BILINEAR))
    im = arr.astype(np.float32)

    item_dx = item_dy = bin_dx = bin_dy = 0.0
    ri = im[750:1200, 700:1450]
    yel = (ri[:, :, 0] > 160.0) & (ri[:, :, 1] > 140.0) & (ri[:, :, 2] < 110.0)
    blu = (ri[:, :, 2] - ri[:, :, 0] > 25.0) & (ri[:, :, 2] > 70.0) & (ri[:, :, 0] < 130.0)
    mi = binary_closing(yel | blu, iterations=5)
    li, ni = label(mi)
    if ni > 0:
        best = int(np.argmax(np.bincount(li.ravel())[1:])) + 1
        yi, xi = np.where(binary_fill_holes(li == best))
        if len(xi) >= 8000:
            pi = _bp(700.0 + float(xi.mean()), 750.0 + float(yi.mean()), 0.990) - _ITEM_NOM_XY
            item_dx = float(np.clip(pi[0], -0.025, 0.025))
            item_dy = float(np.clip(pi[1], -0.025, 0.025))

    rb = im[850:1550, 1580:2550]
    mb = binary_opening((rb[:, :, 2] - rb[:, :, 0] > 45.0) & (rb[:, :, 2] > 70.0), iterations=4)
    ys, xs = np.where(mb)
    if len(xs) >= 10000:
        pb = _bp(1580.0 + float(np.percentile(xs, 1)), 850.0 + float(np.percentile(ys, 1)), 1.09) - _BIN_CORNER_NOM_XY
        bin_dx = float(np.clip(pb[0], -0.024, 0.024))
        bin_dy = float(np.clip(pb[1], -0.024, 0.024))

    return {"item_dx": item_dx, "item_dy": item_dy, "bin_dx": bin_dx, "bin_dy": bin_dy}
