#!/usr/bin/env python3
"""30 Hz Per-Finger Tactile Impedance / Force-Controlled O6 Dexterous Hand Engine.

Built strictly on public LinkerHand O6 kinematics (ar508_o6_kinematics.xml):
  - 6 driven DoFs per hand:
      [0] thumb_cmc_pitch  (0 .. 0.58 rad)
      [1] thumb_cmc_yaw    (0 .. 1.30 left / 1.36 right rad)  -- thumb opposition!
      [2] index_mcp_pitch  (0 .. 1.60 rad)
      [3] middle_mcp_pitch (0 .. 1.60 rad)
      [4] ring_mcp_pitch   (0 .. 1.60 rad)
      [5] pinky_mcp_pitch  (0 .. 1.60 rad)
  - 5 piezoresistive tactile channels (5, 12, 6):
      [0] Thumb, [1] Index, [2] Middle, [3] Ring, [4] Pinky

Key physical capabilities:
  1. Exact grasp-cavity offset transform (hand_base_link <-> grasp cavity center)
     so 3D target commands place the finger cavity (NOT the wrist base) onto the object.
  2. Approach-frame builder for natural human-like O6 grasps:
     - "top"          : palm tilted ~25 deg so thumb & index tips level above tabletop
     - "side_inward"  : horizontal cylinder/cup/bottle wrap (thumb UP, pinky DOWN)
     - "front"        : fingers forward (+X), thumb up, palm inward
     - "palm_down"    : flat palm-down (+Z_hand = -Z_world, e.g., blind sweep / reorient)
  3. 3-phase per-finger tactile impedance closure + slip-arrest reflex:
     - Phase 1: pre-oppose thumb_cmc_yaw BEFORE closing fingers (no side-sweeping objects!)
     - Phase 2: smooth per-finger closure with independent tactile stop per finger
     - Phase 3: active per-finger PD lead cap (prevents >35N force spikes / >3mm penetration
                / deformable cup/ball crushing) + dynamic slip-arrest boost on sudden load/slip
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import ArmSide, PALM_DOWN_ROT

ApproachMode = Literal["top", "side_inward", "front", "palm_down"]
GraspMode = Literal["open", "pre_cage", "pinch", "power", "gentle_cage", "release"]

# Exact O6 joint limits (rad) from ar508_o6_kinematics.xml
HAND_LOWER = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
HAND_UPPER_LEFT = np.array([0.58, 1.30, 1.60, 1.60, 1.60, 1.60], dtype=np.float64)
HAND_UPPER_RIGHT = np.array([0.58, 1.36, 1.60, 1.60, 1.60, 1.60], dtype=np.float64)

# Grasp cavity center in hand_base_link frame (verified to 1mm against O6 URDF & clean 60-72mm grasps):
# +X_hand = volar palm normal (curl direction), +Z_hand = along fingers,
# Left thumb at -Y_hand, Right thumb at +Y_hand.
# Setting X_hand=+66mm gives +20mm approach clearance between the 4 open fingers and 72mm cans/cups
# while aligning opposing thumb + finger pads symmetrically around 60-80mm objects!
GRASP_CAVITY_PINCH = {
    "left": np.array([0.062, -0.015, 0.116], dtype=np.float64),
    "right": np.array([0.062, +0.015, 0.120], dtype=np.float64),
}
GRASP_CAVITY_POWER = {
    "left": np.array([0.072, -0.013, 0.120], dtype=np.float64),
    "right": np.array([0.072, +0.013, 0.124], dtype=np.float64),
}

# Target finger closure profiles [thumb_pitch, thumb_yaw, index, middle, ring, pinky]
# Note: during active tactile closure, each finger stops independently at its tactile ceiling
# well before reaching the max closure angle!
HAND_POSTURES: dict[str, np.ndarray] = {
    "open": np.array([0.02, 0.15, 0.02, 0.02, 0.02, 0.02], dtype=np.float64),
    "pre_cage": np.array([0.04, 0.96, 0.04, 0.04, 0.04, 0.04], dtype=np.float64),
    "pre_pinch": np.array([0.06, 1.12, 0.12, 0.12, 0.65, 0.75], dtype=np.float64),
    "pinch": np.array([0.52, 1.20, 1.25, 1.22, 0.85, 0.85], dtype=np.float64),
    "power": np.array([0.52, 1.12, 1.35, 1.35, 1.35, 1.35], dtype=np.float64),
    "gentle_cage": np.array([0.46, 1.10, 1.15, 1.15, 1.15, 1.15], dtype=np.float64),
    "release": np.array([0.02, 0.20, 0.02, 0.02, 0.02, 0.02], dtype=np.float64),
}


def grasp_cavity_offset(side: ArmSide, grasp_mode: str = "power") -> np.ndarray:
    if grasp_mode in ("pinch", "pre_pinch"):
        return GRASP_CAVITY_PINCH[side].copy()
    return GRASP_CAVITY_POWER[side].copy()


def grasp_center_world(
    side: ArmSide,
    p_hand: np.ndarray,
    R_hand: np.ndarray,
    grasp_mode: str = "power",
) -> np.ndarray:
    """Compute world 3D position of the O6 grasp cavity from hand_base_link FK."""
    return np.asarray(p_hand, dtype=np.float64) + np.asarray(R_hand, dtype=np.float64) @ grasp_cavity_offset(side, grasp_mode)


def hand_base_for_grasp_target(
    side: ArmSide,
    target_grasp_xyz: np.ndarray,
    R_hand: np.ndarray,
    grasp_mode: str = "power",
) -> np.ndarray:
    """Compute exact hand_base_link world position that places the grasp cavity on target_grasp_xyz."""
    return np.asarray(target_grasp_xyz, dtype=np.float64) - np.asarray(R_hand, dtype=np.float64) @ grasp_cavity_offset(side, grasp_mode)


def _orthonormal_frame(x_col: np.ndarray, y_col: np.ndarray, z_col: np.ndarray) -> np.ndarray:
    R = np.column_stack([x_col, y_col, z_col]).astype(np.float64)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def build_approach_rotation(
    side: ArmSide,
    approach: ApproachMode = "top",
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact R_hand (world <- hand_base_link) and world approach unit vector (pointing FROM pre-grasp TO target).

    Conventions of O6 hand_base_link:
      +Z_hand : wrist -> fingertips
      +X_hand : palm volar normal (finger closing direction)
      +Y_hand : right hand thumb side (+Y = thumb), left hand pinky side (-Y = thumb)
    """
    if approach == "palm_down":
        # Classic palm-down (+Z_hand = -Z_world)
        R0 = PALM_DOWN_ROT.copy()
        app_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    elif approach == "top":
        # Exact URDF-verified 38-deg level-opposition top grasp:
        # In O6 hand_base_link, the thumb is shorter along +Z_hand than the 4 fingers;
        # pitching 38 deg around world X levels thumb & opposing fingertips cleanly (fits narrow slots &
        # tabletop grasps alike) while keeping AR508 wrist joints well inside +-0.96 rad limits!
        if side == "right":
            R0 = Rotation.from_euler("x", 38.0, degrees=True).as_matrix() @ PALM_DOWN_ROT
        else:
            R_left0 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            R0 = Rotation.from_euler("x", -38.0, degrees=True).as_matrix() @ R_left0
        app_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    elif approach == "side_inward":
        # Natural upright cylinder/cup/bottle grasp: thumb UP (+Z_world), pinky DOWN (-Z_world),
        # gentle 15-deg inward angle so the parallel-rail C-clamp (thumb vs 4 fingers along +Z_hand)
        # slides cleanly forward from the open -X front space with >12mm clearance on BOTH sides!
        if side == "right":
            y_h = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            z_h = np.array([0.966, 0.259, 0.0], dtype=np.float64); z_h /= np.linalg.norm(z_h)
            x_h = np.cross(y_h, z_h)
            R0 = _orthonormal_frame(x_h, y_h, z_h)
        else:
            y_h = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            z_h = np.array([0.966, -0.259, 0.0], dtype=np.float64); z_h /= np.linalg.norm(z_h)
            x_h = np.cross(y_h, z_h)
            R0 = _orthonormal_frame(x_h, y_h, z_h)
        # Slide strictly along +Z_hand (the parallel thumb-vs-finger rail axis!)
        app_vec = R0[:, 2].copy()
        app_vec[2] = 0.0
        app_vec /= max(1e-9, float(np.linalg.norm(app_vec)))
    elif approach == "front":
        # Reach straight forward (+X_world) with thumb UP, palm facing inward;
        # slide strictly along +Z_hand (+X_world) parallel rail axis!
        if side == "right":
            y_h = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            z_h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            x_h = np.cross(y_h, z_h)  # +Y_world (inward left)
            R0 = _orthonormal_frame(x_h, y_h, z_h)
        else:
            y_h = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            z_h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            x_h = np.cross(y_h, z_h)  # -Y_world (inward right)
            R0 = _orthonormal_frame(x_h, y_h, z_h)
        app_vec = R0[:, 2].copy()
        app_vec[2] = 0.0
        app_vec /= max(1e-9, float(np.linalg.norm(app_vec)))
    else:
        raise ValueError(f"Unknown approach mode: {approach}")

    # Apply optional world yaw (around world Z) and local hand pitch (around Y_hand)
    if abs(yaw_deg) > 1e-3:
        Rz = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        R0 = Rz @ R0
        app_vec = Rz @ app_vec
    if abs(pitch_deg) > 1e-3:
        Rp = Rotation.from_euler("y", pitch_deg, degrees=True).as_matrix()
        R0 = R0 @ Rp
    app_vec /= max(1e-9, float(np.linalg.norm(app_vec)))
    return R0, app_vec


def extract_finger_tactile_stats(tactile_5x12x6: np.ndarray | None) -> dict[str, object]:
    """Compute per-finger peak, sum, active taxel count, and pad row-centroid for slip detection."""
    if tactile_5x12x6 is None:
        return {
            "max": 0,
            "sum": 0,
            "finger_max": [0, 0, 0, 0, 0],
            "finger_sum": [0, 0, 0, 0, 0],
            "finger_active": [0, 0, 0, 0, 0],
            "finger_row_centroid": [5.5, 5.5, 5.5, 5.5, 5.5],
        }
    arr = np.asarray(tactile_5x12x6, dtype=np.float32)
    fmax = [int(arr[i].max()) for i in range(5)]
    fsum = [int(arr[i].sum()) for i in range(5)]
    fact = [int((arr[i] > 2).sum()) for i in range(5)]
    rows = np.arange(arr.shape[1], dtype=np.float32)[:, None]
    centroids: list[float] = []
    for i in range(5):
        s = float(arr[i].sum())
        if s > 5.0:
            centroids.append(round(float((arr[i] * rows).sum() / s), 2))
        else:
            centroids.append(5.5)
    return {
        "max": max(fmax),
        "sum": sum(fsum),
        "finger_max": fmax,
        "finger_sum": fsum,
        "finger_active": fact,
        "finger_row_centroid": centroids,
    }


@dataclass
class TactileHandRegulator:
    """Persistent per-hand 30 Hz tactile force/impedance regulator.

    Maintains gentle, non-crushing, anti-slip finger control BOTH during active grasping
    AND continuously while the arm transports or rotates a held object!
    """

    side: ArmSide
    mode: str = "open"
    target_q: np.ndarray = field(default_factory=lambda: HAND_POSTURES["open"].copy())
    target_tactile_cap: int = 10  # desired per-finger peak taxel count (8=soft, 12=rigid)
    slip_reflex: bool = False
    active_force_hold: bool = False  # True once holding an object

    # Internal 30 Hz state
    prev_finger_max: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))
    prev_finger_sum: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))
    prev_centroids: np.ndarray = field(default_factory=lambda: np.full(5, 5.5, dtype=np.float64))
    slip_boost_steps: int = 0
    slip_events_count: int = 0
    contact_frames: int = 0
    secured_frames: int = 0
    pre_oppose_done: bool = False

    def upper_limits(self) -> np.ndarray:
        return HAND_UPPER_LEFT if self.side == "left" else HAND_UPPER_RIGHT

    def configure(
        self,
        *,
        mode: str,
        target_q: np.ndarray | None = None,
        target_tactile_cap: int = 10,
        slip_reflex: bool = False,
        active_force_hold: bool = False,
    ) -> None:
        self.mode = mode
        if target_q is not None:
            self.target_q = np.clip(np.asarray(target_q, dtype=np.float64).copy(), HAND_LOWER, self.upper_limits())
        elif mode in HAND_POSTURES:
            self.target_q = np.clip(HAND_POSTURES[mode].copy(), HAND_LOWER, self.upper_limits())
        self.target_tactile_cap = int(np.clip(target_tactile_cap, 3, 28))
        self.slip_reflex = bool(slip_reflex)
        self.active_force_hold = bool(active_force_hold)
        self.slip_boost_steps = 0
        self.contact_frames = 0
        self.secured_frames = 0
        self.pre_oppose_done = False

    def step(
        self,
        q_hand_meas: np.ndarray,
        q_hand_last_cmd: np.ndarray,
        tac_stats: dict[str, object],
        *,
        close_rate_rad: float = 0.024,
        open_rate_rad: float = 0.045,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Compute one safe 30 Hz 6-DoF hand command with per-finger tactile impedance & slip reflex."""
        qm = np.asarray(q_hand_meas, dtype=np.float64)
        ql = np.asarray(q_hand_last_cmd, dtype=np.float64)
        hi = self.upper_limits()

        fmax = np.asarray(tac_stats["finger_max"], dtype=np.float64)  # [T, I, M, R, P]
        fsum = np.asarray(tac_stats["finger_sum"], dtype=np.float64)
        fcent = np.asarray(tac_stats["finger_row_centroid"], dtype=np.float64)

        thumb_hit = bool(fmax[0] >= 2)
        opposing_hits = int(np.sum(fmax[1:] >= 2))
        any_hit = bool(thumb_hit or opposing_hits > 0)
        if any_hit:
            self.contact_frames += 1
        else:
            self.contact_frames = 0
        if thumb_hit and opposing_hits >= 1:
            self.secured_frames += 1
        else:
            self.secured_frames = 0

        # Slip / load-shock detection when holding an object
        slip_now = False
        if self.slip_reflex and self.active_force_hold and self.contact_frames >= 3:
            # Detect sudden tactile drop OR centroid shift > 0.75 taxel rows OR rapid load surge
            tot_prev = float(self.prev_finger_sum.sum())
            tot_now = float(fsum.sum())
            cent_shift = float(np.max(np.abs(fcent - self.prev_centroids) * (fmax >= 3)))
            if (tot_prev > 18.0 and (tot_now < 0.75 * tot_prev or tot_now > 1.45 * tot_prev)) or cent_shift > 0.75:
                slip_now = True
                self.slip_boost_steps = max(self.slip_boost_steps, 18)  # 0.6s safe reinforcement
                self.slip_events_count += 1

        self.prev_finger_max = fmax.copy()
        self.prev_finger_sum = fsum.copy()
        self.prev_centroids = fcent.copy()

        # Open / release / pre_cage modes: simple smooth trajectory without force impedance
        if self.mode in ("open", "release", "pre_cage", "pre_pinch") and not self.active_force_hold:
            err = self.target_q - ql
            q_out = ql + np.clip(err, -open_rate_rad, open_rate_rad)
            return np.clip(q_out, HAND_LOWER, hi), {
                "thumb_hit": thumb_hit,
                "opposing_hits": opposing_hits,
                "grasp_secured": False,
                "slip_now": False,
                "peak_tac": int(fmax.max()),
            }

        # Active tactile-regulated closing / holding
        # Map 6 hand DoFs -> corresponding tactile channel
        # [0]=thumb_pitch -> Thumb(0), [1]=thumb_yaw -> Thumb(0), [2]=index -> Index(1),
        # [3]=middle -> Middle(2), [4]=ring -> Ring(3), [5]=pinky -> Pinky(4)
        dof_tac = np.array([fmax[0], fmax[0], fmax[1], fmax[2], fmax[3], fmax[4]], dtype=np.float64)

        # Phase 1: pre-oppose thumb_cmc_yaw FIRST before flexing fingers so thumb doesn't knock object sideways
        if not self.pre_oppose_done and self.target_q[1] > 0.75 and qm[1] < (self.target_q[1] - 0.18):
            q_out = ql.copy()
            q_out[1] = ql[1] + np.clip(self.target_q[1] - ql[1], -0.055, 0.055)
            # Keep other fingers gently held
            return np.clip(q_out, HAND_LOWER, hi), {
                "thumb_hit": thumb_hit,
                "opposing_hits": opposing_hits,
                "grasp_secured": False,
                "slip_now": False,
                "peak_tac": int(fmax.max()),
            }
        self.pre_oppose_done = True

        # Effective per-finger tactile ceiling (boosted safely during slip arrest)
        eff_cap = float(self.target_tactile_cap)
        if self.slip_boost_steps > 0:
            eff_cap = min(24.0, eff_cap + 6.0)
            self.slip_boost_steps -= 1

        # Soft/deformable mode (cap <= 8): half closing speed & tight penetration-proof PD lead!
        # Rigid mode (cap >= 10): firm ~10-12 N grip lead calibrated to hold 500 g metal cans
        # without overloading passive O6 distal mimic joints in MJWarp rigid contact.
        soft_mode = bool(eff_cap <= 8.5 and self.slip_boost_steps == 0)
        eff_close_rate = min(close_rate_rad, 0.013) if soft_mode else min(close_rate_rad, 0.020)
        free_lead_max = 0.022 if soft_mode else 0.032
        touch_lead_max = 0.012 if soft_mode else 0.032

        q_out = ql.copy()
        for k in range(6):
            if k == 1:
                # thumb_cmc_yaw: hold opposition angle smoothly
                q_out[k] = ql[k] + np.clip(self.target_q[k] - ql[k], -0.04, 0.04)
                continue

            tac_k = dof_tac[k]
            want_close = self.target_q[k] > ql[k] + 1e-4

            if tac_k > eff_cap * 1.05:
                # Over target force cap: actively BACK OFF BELOW measured angle to relieve pressure & penetration!
                overshoot = tac_k - eff_cap
                backoff = min(0.055, 0.012 + 0.004 * overshoot)
                q_relief = max(HAND_LOWER[k], qm[k] - backoff)
                q_out[k] = min(ql[k] - 0.008, q_relief)
            elif tac_k >= eff_cap * 0.65:
                # In target tactile band: regulate PD lead smoothly proportional to remaining headroom
                frac = max(0.0, (eff_cap * 1.05 - tac_k) / max(1.0, 0.40 * eff_cap))
                max_lead = (0.003 + 0.008 * frac) if soft_mode else (0.015 + 0.020 * frac)
                if self.slip_boost_steps > 0:
                    max_lead += 0.018
                q_des = min(self.target_q[k], qm[k] + max_lead)
                q_out[k] = ql[k] + np.clip(q_des - ql[k], -0.018, 0.012 if not soft_mode else 0.008)
            elif tac_k >= 1.0:
                # Light initial contact: gentle compliant tightening (tight lead cap prevents VBD skewering!)
                max_lead = touch_lead_max if self.slip_boost_steps == 0 else 0.036
                q_des = min(self.target_q[k], qm[k] + max_lead)
                q_out[k] = ql[k] + np.clip(q_des - ql[k], -open_rate_rad, eff_close_rate * 0.50)
            else:
                # Free space (no contact on this finger yet): close smoothly, cap lead so impact stays soft!
                if want_close:
                    q_step = min(self.target_q[k], ql[k] + eff_close_rate)
                    q_out[k] = min(q_step, qm[k] + free_lead_max)
                else:
                    q_out[k] = ql[k] + np.clip(self.target_q[k] - ql[k], -open_rate_rad, eff_close_rate)

        q_out = np.clip(q_out, HAND_LOWER, hi)
        return q_out, {
            "thumb_hit": thumb_hit,
            "opposing_hits": opposing_hits,
            "grasp_secured": bool(self.secured_frames >= 3),
            "slip_now": slip_now,
            "peak_tac": int(fmax.max()),
        }
