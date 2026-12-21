"""Zero-leakage step-0 public head RGB detector for S3 (socket + peg_tray).

Estimates (peg_dx, peg_dy, sock_dx, sock_dy) in meters strictly from step-0 public head RGB
using public camera intrinsics/extrinsics and nominal public scene poses.
ZERO privileged simulator state is ever read at evaluation time.
"""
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

# Public nominal S3 scene poses
_SOCK_NOM = np.array([0.6325, 0.4238, 0.99269], dtype=np.float64)
_PEG_NOM = np.array([0.70305, 0.25494, 1.01069], dtype=np.float64)
_Z_SOCK_TOP = float(_SOCK_NOM[2] + 0.0225)
_Z_TRAY_TOP = 0.98519

# Perspective side-wall centroid biases for 384x384 stretched policy RGB (~18px dv shift on both meshes)
SOCK_BIAS_XY = np.array([-0.0106, 0.0066], dtype=np.float64)
PEG_BIAS_XY = np.array([-0.0117, 0.0074], dtype=np.float64)


def _backproject_to_z(u: float, v: float, z_plane: float) -> np.ndarray:
    d_world = _R_WO @ np.array([(u - _CX) / _FX, (v - _CY) / _FY, 1.0], dtype=np.float64)
    s = (z_plane - _T_WO[2]) / d_world[2]
    return _T_WO + s * d_world


def localize_peg_and_socket_from_head_rgb(
    rgb_hwc: np.ndarray,
    *,
    sock_bias_xy: np.ndarray = SOCK_BIAS_XY,
    peg_bias_xy: np.ndarray = PEG_BIAS_XY,
) -> dict[str, float]:
    """Estimate (peg_dx, peg_dy, sock_dx, sock_dy) in meters from step-0 public head RGB."""
    arr = np.asarray(rgb_hwc)
    if arr.ndim != 3:
        return {"peg_dx": 0.0, "peg_dy": 0.0, "sock_dx": 0.0, "sock_dy": 0.0, "sock_px": 0.0, "tray_px": 0.0}
    if arr.shape[0] != 1600 or arr.shape[1] != 2592:
        arr = np.asarray(Image.fromarray(arr).convert("RGB").resize((2592, 1600), Image.BILINEAR))

    # 1. Socket: neutral bright-gray cylinder inside black task_board
    rs = arr[700:1100, 1650:2020].astype(np.float32)
    Rs, Gs, Bs = rs[:, :, 0], rs[:, :, 1], rs[:, :, 2]
    ms = binary_opening((Rs > 95.0) & (Gs > 105.0) & (Bs > 100.0) & (np.abs(Rs - Bs) < 25.0), iterations=2)
    ls, ns = label(ms)
    sock_dx, sock_dy, sock_px = 0.0, 0.0, 0
    if ns > 0:
        best = int(np.argmax(np.bincount(ls.ravel())[1:])) + 1
        ys, xs = np.where(binary_fill_holes(ls == best))
        sock_px = int(len(xs))
        if sock_px >= 3000:
            ps = _backproject_to_z(1650.0 + float(xs.mean()), 700.0 + float(ys.mean()), _Z_SOCK_TOP)
            sock_dx = float(np.clip(ps[0] - _SOCK_NOM[0] - float(sock_bias_xy[0]), -0.035, 0.035))
            sock_dy = float(np.clip(ps[1] - _SOCK_NOM[1] - float(sock_bias_xy[1]), -0.035, 0.035))

    # 2. Peg tray: pale cyan-gray square frame centered under peg
    rp = arr[620:980, 1950:2350].astype(np.float32)
    Rp, Gp, Bp = rp[:, :, 0], rp[:, :, 1], rp[:, :, 2]
    mp = binary_closing((Gp - Rp >= 16.0) & (Bp - Rp >= 14.0) & (Bp > 85.0) & (Rp < 155.0), iterations=4)
    lp, np_ = label(mp)
    peg_dx, peg_dy, tray_px = 0.0, 0.0, 0
    if np_ > 0:
        best = int(np.argmax(np.bincount(lp.ravel())[1:])) + 1
        yp, xp = np.where(binary_fill_holes(lp == best))
        tray_px = int(len(xp))
        if tray_px >= 3000:
            pp = _backproject_to_z(1950.0 + float(xp.mean()), 620.0 + float(yp.mean()), _Z_TRAY_TOP)
            peg_dx = float(np.clip(pp[0] - _PEG_NOM[0] - float(peg_bias_xy[0]), -0.025, 0.025))
            peg_dy = float(np.clip(pp[1] - _PEG_NOM[1] - float(peg_bias_xy[1]), -0.025, 0.025))

    return {
        "peg_dx": peg_dx,
        "peg_dy": peg_dy,
        "sock_dx": sock_dx,
        "sock_dy": sock_dy,
        "sock_px": float(sock_px),
        "tray_px": float(tray_px),
    }
