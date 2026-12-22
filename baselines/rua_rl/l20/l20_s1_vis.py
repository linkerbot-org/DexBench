"""Zero-leakage public-RGB localization for L20 S1 (shared AR5-08 camera & tabletop geometry)."""
from __future__ import annotations

import numpy as np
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
_T_W_WB = np.array([0.0637, 0.719, 1.45104], dtype=np.float64)
_R_WO = _T_WB_OPT[:3, :3]
_T_WO = _T_W_WB + _T_WB_OPT[:3, 3]
_FX = 1777.817011455608
_FY = 1777.817011455608
_CX = 1296.586441040039
_CY = 785.1794815063477

_CAN_NOM = np.array([0.56835008, 0.23431438, 1.02119219], dtype=np.float64)
_PAD_NOM = np.array([0.52069807, 0.74336177, 0.97519219], dtype=np.float64)
_Z_CAN_LID = float(_CAN_NOM[2] + 0.049)
_Z_PAD_TOP = float(_PAD_NOM[2] - 0.0065)


def _backproject_to_z(u: float, v: float, z_plane: float) -> np.ndarray:
    d_world = _R_WO @ np.array([(u - _CX) / _FX, (v - _CY) / _FY, 1.0], dtype=np.float64)
    return _T_WO + ((z_plane - _T_WO[2]) / d_world[2]) * d_world


def localize_can_and_pad_from_head_rgb(rgb_hwc: np.ndarray) -> dict[str, float]:
    """Estimate (dx_can, dy_can, dx_pad, dy_pad) in meters from step-0 public head_left RGB."""
    arr = np.asarray(rgb_hwc)
    if arr.ndim != 3:
        return {"dx_can": 0.0, "dy_can": 0.0, "dx_pad": 0.0, "dy_pad": 0.0, "lid_px": 0.0, "pad_px": 0.0}
    h_img, w_img = int(arr.shape[0]), int(arr.shape[1])
    sx, sy = 2592.0 / float(w_img), 1600.0 / float(h_img)

    y0_c, y1_c = int(round(750 / sy)), int(round(1150 / sy))
    x0_c, x1_c = int(round(2150 / sx)), int(round(2580 / sx))
    roi_c = arr[y0_c:y1_c, x0_c:x1_c].astype(np.float32)
    Rc, Gc, Bc = roi_c[:, :, 0], roi_c[:, :, 1], roi_c[:, :, 2]
    is_lid = (np.abs(Rc - Gc) < 18.0) & (Gc - Bc > 15.0) & (Rc > 45.0) & (Rc < 165.0) & (Bc > 18.0)
    lbl_c, n_c = label(binary_opening(is_lid, iterations=2))
    dx_can, dy_can, lid_px = 0.0, 0.0, 0
    if n_c > 0:
        best_c = int(np.argmax(np.bincount(lbl_c.ravel())[1:])) + 1
        yl, xl = np.where(binary_fill_holes(lbl_c == best_c))
        lid_px = int(len(xl))
        if lid_px >= 20:
            p_can = _backproject_to_z((x0_c + float(xl.mean())) * sx, (y0_c + float(yl.mean())) * sy, _Z_CAN_LID)
            dx_can = float(np.clip(p_can[0] - _CAN_NOM[0], -0.022, 0.022))
            dy_can = float(np.clip(p_can[1] - _CAN_NOM[1], -0.022, 0.022))

    y0_p, y1_p = int(round(850 / sy)), int(round(1450 / sy))
    x0_p, x1_p = int(round(900 / sx)), int(round(1500 / sx))
    roi_p = arr[y0_p:y1_p, x0_p:x1_p].astype(np.float32)
    Rp, _, Bp = roi_p[:, :, 0], roi_p[:, :, 1], roi_p[:, :, 2]
    is_pad = (Bp > Rp + 10.0) & (Bp > 45.0) & (Rp < 95.0)
    lbl_p, n_p = label(binary_closing(is_pad, iterations=4))
    dx_pad, dy_pad, pad_px = 0.0, 0.0, 0
    if n_p > 0:
        best_p = int(np.argmax(np.bincount(lbl_p.ravel())[1:])) + 1
        yp, xp = np.where(binary_fill_holes(lbl_p == best_p))
        pad_px = int(len(xp))
        if pad_px >= 80:
            p_pad = _backproject_to_z((x0_p + float(xp.mean())) * sx, (y0_p + float(yp.mean())) * sy, _Z_PAD_TOP)
            dx_pad = float(np.clip(p_pad[0] - _PAD_NOM[0], -0.020, 0.020))
            dy_pad = float(np.clip(p_pad[1] - _PAD_NOM[1], -0.020, 0.020))

    return {"dx_can": dx_can, "dy_can": dy_can, "dx_pad": dx_pad, "dy_pad": dy_pad, "lid_px": float(lid_px), "pad_px": float(pad_px)}
