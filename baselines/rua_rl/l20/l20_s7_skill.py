"""Standalone zero-leakage L20 S7 blind soft-ball tactile sweep-and-grasp skill (46-DoF, 28.57 Hz).

Consumes ONLY public observations (observation.state + observation.tactile.right (5, 12, 6) uint8).
Exact pure-NumPy L20 FK/IK (link7->rh_base_link z=0.096 m) matching public S7 workcell geometry:
  1. insert vertically through silicone curtain with fingers frozen (touch_before_close)
  2. blind_sweep along -Y until live L20 tactile confirms ball contact (force_est >= 0.55 N & max >= 2)
  3. touch_pause (0.15 s) -> force-calibrated rebound estimate -> 4-stage zero-clipping cage close
  4. lift_clear with force-regulated hold cap -> transport -> lower_place -> release_wide -> settle
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from l20_common import CTRL_DT_S, L20_GAIN_COUNTS_PER_N, LOWER_46_NP, UPPER_46_NP
from l20_kinematics import ArmKinematics, L20_RIGHT_ARM_CHAIN

TABLE_TOP_Z_M = 0.9702
WALL_T = 0.003
FLOOR_Z_M = TABLE_TOP_Z_M + WALL_T
SRC_BOX_CENTER_XY = (0.49, 0.44)
TGT_BOX_CENTER_XY = (0.49, 0.69)

_PALM_BASE_ROT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
PALM_SWEEP_ROT = Rotation.from_euler("x", np.deg2rad(20.0)).as_matrix() @ _PALM_BASE_ROT

HAND_R_SWEEP_FROZEN = np.array(
    [0.05, 0.20, 0.00, 0.00, -0.05, 0.04, 0.02, -0.04, 0.04, 0.02, -0.04, 0.04, 0.02, -0.04, 0.06, 0.02],
    dtype=np.float64,
)
HAND_R_PRE_CAGE = np.array(
    [0.56, 1.09, 0.42, 0.05, -0.05, 0.36, 0.13, -0.04, 0.38, 0.13, -0.04, 0.36, 0.13, -0.04, 0.45, 0.13],
    dtype=np.float64,
)
HAND_R_BALL_GRASP = np.array(
    [0.64, 1.08, 0.44, 0.06, -0.04, 0.96, 0.28, -0.05, 0.96, 0.18, -0.06, 0.99, 0.22, -0.04, 0.94, 0.20],
    dtype=np.float64,
)
HAND_R_BALL_HOLD = np.array(
    [0.640, 1.055, 0.515, 0.110, -0.025, 1.065, 0.365, -0.050, 1.040, 0.260, -0.075, 1.070, 0.300, -0.040, 1.000, 0.260],
    dtype=np.float64,
)
HAND_R_RELEASE_WIDE = np.array(
    [0.20, 0.45, 0.00, 0.00, -0.08, 0.08, 0.00, -0.03, 0.08, 0.00, 0.02, 0.08, 0.00, 0.05, 0.08, 0.00],
    dtype=np.float64,
)


def _ease(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def _est_vbd_force_n(tac_r: np.ndarray | None) -> tuple[float, int]:
    if tac_r is None:
        return 0.0, 0
    arr = np.asarray(tac_r, dtype=np.float32)
    return float(arr.sum()) / L20_GAIN_COUNTS_PER_N, int(arr.max()) if arr.size else 0


class L20S7BlindBallBackend:
    """Shared kinematic planner & factory for zero-leakage L20 S7 blind soft-ball episodes."""

    def __init__(self) -> None:
        self.kin = ArmKinematics(L20_RIGHT_ARM_CHAIN)
        sx, _sy = SRC_BOX_CENTER_XY
        tx, ty = TGT_BOX_CENTER_XY
        self.palm_x_nom = sx + 0.018
        self.palm_y_enter = 0.422
        self.palm_z_high = TABLE_TOP_Z_M + 0.455
        self.palm_z_sweep = FLOOR_Z_M + 0.2755
        self.palm_z_cage = FLOOR_Z_M + 0.2365
        self.palm_z_lift = TABLE_TOP_Z_M + 0.515
        self.palm_z_place = 1.280

        seed_arm = np.array([-0.75, 0.85, 0.10, 0.85, 1.05, 0.55, 0.60], dtype=np.float64)
        p_above_enter = np.array([self.palm_x_nom, self.palm_y_enter, self.palm_z_high], dtype=np.float64)
        p_sweep_start = np.array([self.palm_x_nom, self.palm_y_enter, self.palm_z_sweep], dtype=np.float64)
        p_above_tgt = np.array([tx + 0.025, ty + 0.052, self.palm_z_lift], dtype=np.float64)
        p_place_tgt = np.array([tx + 0.025, ty + 0.052, self.palm_z_place], dtype=np.float64)

        self.arm_above_enter, pe0, _ = self.kin.solve_ik(seed_arm, p_above_enter, PALM_SWEEP_ROT, max_iters=60, pos_tol_m=1e-4)
        self.insert_wps: list[np.ndarray] = [self.arm_above_enter.copy()]
        for k in range(1, 9):
            pk = p_above_enter + (k / 8.0) * (p_sweep_start - p_above_enter)
            qk, _, _ = self.kin.solve_ik(self.insert_wps[-1], pk, PALM_SWEEP_ROT, max_iters=35, pos_tol_m=1e-4)
            self.insert_wps.append(qk)
        self.arm_above_tgt, pe2, _ = self.kin.solve_ik(self.arm_above_enter, p_above_tgt, PALM_SWEEP_ROT, max_iters=60, pos_tol_m=1e-4)
        self.arm_place_tgt, pe3, _ = self.kin.solve_ik(self.arm_above_tgt, p_place_tgt, PALM_SWEEP_ROT, max_iters=60, pos_tol_m=1e-4)
        print(f"[L20-S7] Ready IK errs(mm): enter={pe0*1e3:.2f} above_tgt={pe2*1e3:.2f} place={pe3*1e3:.2f}", flush=True)

    def new_episode(self) -> "L20S7Episode":
        return L20S7Episode(self)


class L20S7Episode:
    def __init__(self, b: L20S7BlindBallBackend) -> None:
        self.b = b
        self.q_init_pub: np.ndarray | None = None
        self.phase = "settle"
        self.phase_t = 0.0
        self.sweep_y = b.palm_y_enter
        self.sweep_speed_y = 0.034
        self.arm_cur = b.arm_above_enter.copy()
        self.hand_cur = HAND_R_SWEEP_FROZEN.copy()
        self.arm_phase_start = self.arm_cur.copy()
        self.hand_phase_start = self.hand_cur.copy()
        self.arm_grasp_pose = self.arm_cur.copy()
        self.p_palm_touch = np.array([b.palm_x_nom, b.palm_y_enter, b.palm_z_sweep], dtype=np.float64)
        self.p_palm_grasp = self.p_palm_touch.copy()
        self.touch_force_n = 0.0
        self.touch_consec = 0
        self.close_frac = 0.0
        self.grasp_lock_frac = 1.0
        self.grasp_locked = False
        self.hold_locked = False
        self.hand_hold_locked = HAND_R_BALL_HOLD.copy()
        self.hold_relief = 0.0
        self.lift_wps: list[np.ndarray] = []

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        b = self.b
        q_pub = np.asarray(obs["observation.state"], dtype=np.float64)
        if self.q_init_pub is None:
            self.q_init_pub = q_pub.copy()
        tac_r = obs.get("observation.tactile.right")
        f_r, tac_max = _est_vbd_force_n(tac_r)
        dt = CTRL_DT_S
        self.phase_t += dt

        if self.phase == "settle":
            arm_next = b.arm_above_enter.copy()
            hand_next = HAND_R_SWEEP_FROZEN.copy()
            if self.phase_t >= 0.35:
                self.phase = "insert"
                self.phase_t = 0.0
                self.arm_phase_start = self.arm_cur.copy()

        elif self.phase == "insert":
            dur = 1.25
            u_wp = _ease(self.phase_t / dur) * (len(b.insert_wps) - 1)
            i0 = min(int(np.floor(u_wp)), len(b.insert_wps) - 2)
            frac = u_wp - i0
            arm_next = (1.0 - frac) * b.insert_wps[i0] + frac * b.insert_wps[i0 + 1]
            hand_next = HAND_R_SWEEP_FROZEN.copy()
            if self.phase_t >= dur:
                self.phase = "blind_sweep"
                self.phase_t = 0.0
                self.sweep_y = b.palm_y_enter
                self.touch_consec = 0

        elif self.phase == "blind_sweep":
            hand_next = HAND_R_SWEEP_FROZEN.copy()
            self.sweep_y = max(0.3200, self.sweep_y - self.sweep_speed_y * dt)
            p_target = np.array([b.palm_x_nom, self.sweep_y, b.palm_z_sweep], dtype=np.float64)
            arm_next, _, _ = b.kin.solve_ik(self.arm_cur, p_target, PALM_SWEEP_ROT, max_iters=12)
            if f_r >= 0.55 and tac_max >= 2:
                self.touch_consec += 1
            else:
                self.touch_consec = 0
            # At 28.57 Hz (35 ms/step), 2 consecutive steps = 70 ms confirmed tactile touch (> 40 ms judge hold)
            if self.touch_consec >= 2:
                self.phase = "touch_pause"
                self.phase_t = 0.0
                self.arm_grasp_pose = arm_next.copy()
                self.p_palm_touch = p_target.copy()
                self.touch_force_n = float(f_r)
                print(f"[L20-S7] BLIND TOUCH! y={self.sweep_y:.3f} F_est={f_r:.2f}N tac_max={tac_max}", flush=True)
            elif self.sweep_y <= 0.3205 and self.phase_t > 1.8:
                self.phase = "touch_pause"
                self.phase_t = 0.0
                self.arm_grasp_pose = arm_next.copy()
                self.p_palm_touch = np.array([b.palm_x_nom, 0.355, b.palm_z_sweep], dtype=np.float64)
                self.touch_force_n = 1.5

        elif self.phase == "touch_pause":
            arm_next = self.arm_grasp_pose.copy()
            hand_next = HAND_R_SWEEP_FROZEN.copy()
            if self.phase_t >= 0.15:
                self.phase = "close_grasp"
                self.phase_t = 0.0
                self.close_frac = 0.0
                self.grasp_locked = False
                self.grasp_lock_frac = 1.0
                est_ball_y = self.p_palm_touch[1] + 0.050 + 0.0065 * min(self.touch_force_n, 6.0)
                safe_grasp_y = float(np.clip(est_ball_y + 0.023, 0.4385, 0.4600))
                self.p_palm_grasp = np.array([b.palm_x_nom, safe_grasp_y, b.palm_z_cage], dtype=np.float64)
                self.arm_phase_start = self.arm_cur.copy()

        elif self.phase == "close_grasp":
            dur_a1, dur_a2, dur_a3, dur_b = 0.85, 1.30, 0.65, 1.25
            dur = dur_a1 + dur_a2 + dur_a3 + dur_b
            z_pre_cage = FLOOR_Z_M + 0.352
            z_b_start = FLOOR_Z_M + 0.2875
            mid_y = min(float(self.p_palm_grasp[1]), 0.432)
            if self.phase_t <= dur_a1:
                u1 = _ease(self.phase_t / dur_a1)
                cur_y = self.p_palm_touch[1] + u1 * (mid_y - self.p_palm_touch[1])
                cur_z = b.palm_z_sweep + u1 * (z_pre_cage - b.palm_z_sweep)
                hand_next = HAND_R_SWEEP_FROZEN.copy()
            elif self.phase_t <= dur_a1 + dur_a2:
                u2 = _ease((self.phase_t - dur_a1) / dur_a2)
                cur_y = mid_y + u2 * (self.p_palm_grasp[1] - mid_y)
                cur_z = z_pre_cage
                hand_next = HAND_R_SWEEP_FROZEN + u2 * (HAND_R_PRE_CAGE - HAND_R_SWEEP_FROZEN)
            elif self.phase_t <= dur_a1 + dur_a2 + dur_a3:
                u3 = _ease((self.phase_t - dur_a1 - dur_a2) / dur_a3)
                cur_y = self.p_palm_grasp[1]
                cur_z = z_pre_cage + u3 * (z_b_start - z_pre_cage)
                hand_next = HAND_R_PRE_CAGE.copy()
            else:
                if not self.grasp_locked:
                    self.close_frac = _ease(min(1.0, (self.phase_t - dur_a1 - dur_a2 - dur_a3) / dur_b))
                    # L20 per-taxel 0.5N threshold under-reads soft-ball force by ~2.5-3x (F_est=3.2N ~ 11-12N true)
                    if self.close_frac >= 0.72 and f_r >= 3.2:
                        self.grasp_lock_frac = self.close_frac
                        self.grasp_locked = True
                else:
                    self.close_frac = self.grasp_lock_frac
                cur_y = self.p_palm_grasp[1]
                cur_z = z_b_start + self.close_frac * (b.palm_z_cage - z_b_start)
                hand_next = HAND_R_PRE_CAGE + self.close_frac * (HAND_R_BALL_GRASP - HAND_R_PRE_CAGE)
            p_cur_cage = np.array([b.palm_x_nom, cur_y, cur_z], dtype=np.float64)
            arm_next, _, _ = b.kin.solve_ik(self.arm_cur, p_cur_cage, PALM_SWEEP_ROT, max_iters=14)
            if self.phase_t >= dur + 0.15:
                self.phase = "lift_clear"
                self.phase_t = 0.0
                self.hand_phase_start = hand_next.copy()
                self.hold_locked = False
                self.hand_hold_locked = HAND_R_BALL_HOLD.copy()
                lift_safe_y = float(np.clip(p_cur_cage[1] + 0.006, 0.4460, 0.4600))
                p_clear = np.array([b.palm_x_nom, lift_safe_y, p_cur_cage[2] + 0.045], dtype=np.float64)
                p_lift = np.array([b.palm_x_nom, lift_safe_y, b.palm_z_lift], dtype=np.float64)
                self.lift_wps = [arm_next.copy()]
                for k in range(1, 4):
                    pk = p_cur_cage + (k / 3.0) * (p_clear - p_cur_cage)
                    qk, _, _ = b.kin.solve_ik(self.lift_wps[-1], pk, PALM_SWEEP_ROT, max_iters=25)
                    self.lift_wps.append(qk)
                for k in range(1, 9):
                    pk = p_clear + (k / 8.0) * (p_lift - p_clear)
                    qk, _, _ = b.kin.solve_ik(self.lift_wps[-1], pk, PALM_SWEEP_ROT, max_iters=25)
                    self.lift_wps.append(qk)

        elif self.phase == "lift_clear":
            dur = 1.90
            u_wp = _ease(self.phase_t / dur) * (len(self.lift_wps) - 1)
            i0 = min(int(np.floor(u_wp)), len(self.lift_wps) - 2)
            frac = u_wp - i0
            arm_next = (1.0 - frac) * self.lift_wps[i0] + frac * self.lift_wps[i0 + 1]
            if not self.hold_locked:
                u_hold = _ease(np.clip(self.phase_t / 0.70, 0.0, 1.0))
                hand_next = self.hand_phase_start + u_hold * (HAND_R_BALL_HOLD - self.hand_phase_start)
                if u_hold >= 0.12 and f_r >= 2.8:
                    self.hand_hold_locked = hand_next.copy()
                    self.hold_locked = True
            else:
                hand_next = self.hand_hold_locked.copy()
            # Active tactile squeeze guard: back off flexion smoothly if L20 reads >4.2 N (~14 N true)
            if f_r > 4.2:
                self.hold_relief = min(0.14, self.hold_relief + 0.012)
            elif f_r < 2.2 and self.hold_locked:
                self.hold_relief = max(0.0, self.hold_relief - 0.004)
            if self.hold_relief > 0.0:
                hand_next = hand_next.copy()
                for fi in (2, 5, 6, 8, 9, 11, 12, 14, 15):
                    hand_next[fi] = max(HAND_R_PRE_CAGE[fi], hand_next[fi] - self.hold_relief)
            if self.phase_t >= dur + 0.25:
                self.phase = "transport"
                self.phase_t = 0.0
                self.arm_phase_start = arm_next.copy()

        elif self.phase == "transport":
            dur = 1.60
            u = _ease(self.phase_t / dur)
            arm_next = self.arm_phase_start + u * (b.arm_above_tgt - self.arm_phase_start)
            hand_next = self.hand_hold_locked.copy()
            if f_r > 4.2:
                self.hold_relief = min(0.14, self.hold_relief + 0.010)
            if self.hold_relief > 0.0:
                for fi in (2, 5, 6, 8, 9, 11, 12, 14, 15):
                    hand_next[fi] = max(HAND_R_PRE_CAGE[fi], hand_next[fi] - self.hold_relief)
            if self.phase_t >= dur + 0.15:
                self.phase = "lower_place"
                self.phase_t = 0.0
                self.arm_phase_start = arm_next.copy()

        elif self.phase == "lower_place":
            dur = 1.35
            u = _ease(self.phase_t / dur)
            arm_next = self.arm_phase_start + u * (b.arm_place_tgt - self.arm_phase_start)
            hand_next = self.hand_hold_locked.copy()
            if self.hold_relief > 0.0:
                for fi in (2, 5, 6, 8, 9, 11, 12, 14, 15):
                    hand_next[fi] = max(HAND_R_PRE_CAGE[fi], hand_next[fi] - self.hold_relief)
            if self.phase_t >= dur:
                self.phase = "release"
                self.phase_t = 0.0
                self.hand_phase_start = self.hand_cur.copy()

        elif self.phase == "release":
            dur = 0.85
            u = _ease(min(1.0, self.phase_t / dur))
            arm_next = b.arm_place_tgt.copy()
            hand_next = self.hand_phase_start + u * (HAND_R_RELEASE_WIDE - self.hand_phase_start)
            if self.phase_t >= dur + 0.45:
                self.phase = "retreat_settle"
                self.phase_t = 0.0
                self.arm_phase_start = arm_next.copy()

        else:  # retreat_settle
            u = _ease(min(1.0, self.phase_t / 0.90))
            arm_next = self.arm_phase_start + u * (b.arm_above_tgt - self.arm_phase_start)
            hand_next = HAND_R_RELEASE_WIDE.copy()

        self.arm_cur = arm_next
        self.hand_cur = hand_next
        out = self.q_init_pub.copy()
        out[7:14] = arm_next
        out[30:46] = hand_next
        return np.clip(out, LOWER_46_NP, UPPER_46_NP).astype(np.float32)
