#!/usr/bin/env python3
"""Unified 30 Hz cerebellum, tactile event monitor, and 6 task-agnostic skills.

Reused identically across all four experimental stages:
  - Stage 1/2: Hybrid RUA (Gemini 4 Neon + 6 skills + frozen ACT-Touch)
  - Stage 3:   Pure RUA (Gemini 4 Neon + 5 skills, frozen ACT disabled)
  - Stage 4:   No-LLM Ablation (deterministic scheduler + same 6 skills + frozen ACT)

Strictly sensor-only: consumes ONLY standard evolabs.vtla.policy.v1 observations
(observation.state, RGB images, observation.tactile.{left,right}). Zero privileged
object poses or simulator ground truth.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from kinematics import (
    ArmSide,
    DualArmO6Kinematics,
    LEFT_ARM_SLICE,
    LEFT_HAND_SLICE,
    RIGHT_ARM_SLICE,
    RIGHT_HAND_SLICE,
)

CTRL_DT_S = 7.0 / 200.0  # 0.035s exact 200Hz/7 control step
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# Public ar508_o6 6-DoF finger presets:
# [thumb_cmc_pitch, thumb_cmc_yaw, index_mcp, middle_mcp, ring_mcp, pinky_mcp]
O6_HAND_PRESETS: dict[str, np.ndarray] = {
    "open": np.array([0.02, 0.30, 0.06, 0.06, 0.06, 0.06], dtype=np.float64),
    "pre_cage": np.array([0.08, 1.16, 0.08, 0.08, 0.08, 0.08], dtype=np.float64),
    "gentle_grasp": np.array([0.28, 1.22, 0.56, 0.56, 0.54, 0.48], dtype=np.float64),
    "firm_grasp": np.array([0.34, 1.25, 0.70, 0.70, 0.68, 0.60], dtype=np.float64),
    "release": np.array([0.02, 1.20, 0.02, 0.02, 0.02, 0.02], dtype=np.float64),
}


def _cosine_ease(u: float) -> float:
    uc = max(0.0, min(1.0, float(u)))
    return 0.5 - 0.5 * math.cos(math.pi * uc)


def summarize_tactile_side(tac: np.ndarray | None) -> dict[str, Any]:
    if tac is None:
        return {"max": 0, "mean": 0.0, "active_taxels": 0, "contact_fingers": [], "per_finger_max": {}}
    arr = np.asarray(tac, dtype=np.float32)
    per_f: dict[str, int] = {}
    contact_fingers: list[str] = []
    n_f = min(len(FINGER_NAMES), arr.shape[0])
    for i in range(n_f):
        mx = int(arr[i].max())
        per_f[FINGER_NAMES[i]] = mx
        if mx >= 1:
            contact_fingers.append(FINGER_NAMES[i])
    return {
        "max": int(arr.max()) if arr.size else 0,
        "mean": round(float(arr.mean()), 2) if arr.size else 0.0,
        "active_taxels": int((arr >= 1).sum()),
        "contact_fingers": contact_fingers,
        "per_finger_max": per_f,
    }


def detect_blackout(obs: dict[str, Any]) -> bool:
    head = obs.get("observation.images.head_left")
    wr = obs.get("observation.images.wrist_right")
    if head is None:
        return False
    h_mean = float(np.asarray(head, dtype=np.float32).mean())
    if wr is None:
        return h_mean < 2.0
    w_mean = float(np.asarray(wr, dtype=np.float32).mean())
    return h_mean < 2.0 and w_mean < 2.0


@dataclass
class ActiveSkill:
    name: str
    args: dict[str, Any]
    start_step: int
    max_steps: int
    step_in_skill: int = 0
    subphase: str = "run"
    subphase_step: int = 0
    q_start: np.ndarray | None = None
    q_target: np.ndarray | None = None
    p_start: np.ndarray | None = None
    R_target: np.ndarray | None = None
    q_ik_seed: np.ndarray | None = None
    contact_confirm_count: int = 0
    contact_hold_q: np.ndarray | None = None
    had_contact_in_skill: bool = False
    contact_loss_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class EpisodeCerebellum:
    """Per-episode 30 Hz state tracker, event detector, and skill compiler."""

    def __init__(self, kin: DualArmO6Kinematics, up_horizon: int = 10) -> None:
        self.kin = kin
        self.up_horizon = int(up_horizon)
        self.reset()

    def reset(self) -> None:
        self.step: int = 0
        self.q_init: np.ndarray | None = None
        self.q_last_cmd: np.ndarray | None = None
        self.entry_pose_r: tuple[np.ndarray, np.ndarray] | None = None
        self.entry_pose_l: tuple[np.ndarray, np.ndarray] | None = None
        # Observed mid-approach pose recorded purely from public joint states
        self.approach_pose_r: tuple[np.ndarray, np.ndarray] | None = None
        self.approach_pose_l: tuple[np.ndarray, np.ndarray] | None = None

        self.arm_hist_r: deque[np.ndarray] = deque(maxlen=31)
        self.arm_hist_l: deque[np.ndarray] = deque(maxlen=31)
        self.hand_hist_r: deque[np.ndarray] = deque(maxlen=31)
        self.hand_hist_l: deque[np.ndarray] = deque(maxlen=31)
        self.tac_consec_r: int = 0
        self.tac_consec_l: int = 0
        self.latched_r: bool = False
        self.latched_l: bool = False
        self.latch_step_r: int | None = None
        self.latch_step_l: int | None = None
        self.blackout_active: bool = False

        # Frozen ACT chunk buffer (exact native cadence)
        self.act_chunk_buf: deque[np.ndarray] = deque()
        self.act_upstream_calls: int = 0
        self.active_skill: ActiveSkill | None = None

        # General 30 Hz tactile compliance, slip-reflex & empty-grasp state (sensor-only)
        self.tac_hist_r: deque[tuple[int, int]] = deque(maxlen=25)
        self.tac_hist_l: deque[tuple[int, int]] = deque(maxlen=25)
        self.tac_filt_r: np.ndarray = np.zeros(5, dtype=np.float64)
        self.tac_filt_l: np.ndarray = np.zeros(5, dtype=np.float64)
        self.touch_palm_z_r: float | None = None
        self.touch_palm_z_l: float | None = None
        self.slip_reflex_r: bool = False
        self.slip_reflex_l: bool = False
        self.slip_boost_q_r: np.ndarray | None = None
        self.slip_boost_q_l: np.ndarray | None = None
        self.slip_reflex_step_r: int | None = None
        self.slip_reflex_step_l: int | None = None
        self.empty_grasp_consec_r: int = 0
        self.empty_grasp_consec_l: int = 0

    def observe(self, step: int, obs: dict[str, Any]) -> dict[str, Any]:
        self.step = int(step)
        q = np.asarray(obs["observation.state"], dtype=np.float64).reshape(26)
        if self.q_init is None:
            self.q_init = q.copy()
            self.q_last_cmd = q.copy()
            self.entry_pose_r = self.kin.fk("right", q)
            self.entry_pose_l = self.kin.fk("left", q)

        p_r, R_r = self.kin.fk("right", q)
        p_l, R_l = self.kin.fk("left", q)

        # Record clean approach posture (purely from observed robot trajectory around t=1.4s..2.1s)
        if self.approach_pose_r is None and step >= 45:
            if float(np.linalg.norm(p_r - self.entry_pose_r[0])) > 0.05:
                self.approach_pose_r = (p_r.copy(), R_r.copy())
        if self.approach_pose_l is None and step >= 45:
            if float(np.linalg.norm(p_l - self.entry_pose_l[0])) > 0.05:
                self.approach_pose_l = (p_l.copy(), R_l.copy())

        self.arm_hist_r.append(q[RIGHT_ARM_SLICE].copy())
        self.arm_hist_l.append(q[LEFT_ARM_SLICE].copy())
        self.hand_hist_r.append(q[RIGHT_HAND_SLICE].copy())
        self.hand_hist_l.append(q[LEFT_HAND_SLICE].copy())

        tac_r = summarize_tactile_side(obs.get("observation.tactile.right"))
        tac_l = summarize_tactile_side(obs.get("observation.tactile.left"))

        self.tac_consec_r = self.tac_consec_r + 1 if tac_r["max"] >= 1 else 0
        self.tac_consec_l = self.tac_consec_l + 1 if tac_l["max"] >= 1 else 0
        self.tac_hist_r.append((int(tac_r["max"]), int(tac_r["active_taxels"])))
        self.tac_hist_l.append((int(tac_l["max"]), int(tac_l["active_taxels"])))
        # Per-finger peak-hold decay filter (eliminates 1-frame discrete-contact zero flicker)
        for fi, fn in enumerate(FINGER_NAMES):
            vr = float((tac_r.get("per_finger_max") or {}).get(fn, 0))
            vl = float((tac_l.get("per_finger_max") or {}).get(fn, 0))
            self.tac_filt_r[fi] = max(vr, 0.72 * self.tac_filt_r[fi])
            self.tac_filt_l[fi] = max(vl, 0.72 * self.tac_filt_l[fi])
            if self.tac_filt_r[fi] < 0.5:
                self.tac_filt_r[fi] = 0.0
            if self.tac_filt_l[fi] < 0.5:
                self.tac_filt_l[fi] = 0.0
        if tac_r["max"] >= 1 and self.touch_palm_z_r is None:
            self.touch_palm_z_r = float(p_r[2])
        elif len(self.tac_hist_r) >= 18 and all(m == 0 for m, _ in list(self.tac_hist_r)[-18:]):
            self.touch_palm_z_r = None
            self.slip_reflex_r = False
            self.slip_boost_q_r = None
        if tac_l["max"] >= 1 and self.touch_palm_z_l is None:
            self.touch_palm_z_l = float(p_l[2])
        elif len(self.tac_hist_l) >= 18 and all(m == 0 for m, _ in list(self.tac_hist_l)[-18:]):
            self.touch_palm_z_l = None
            self.slip_reflex_l = False
            self.slip_boost_q_l = None
        self.blackout_active = detect_blackout(obs)

        stall_r = self._is_stalled(self.arm_hist_r, self.hand_hist_r, self.tac_hist_r, min_step=90)
        stall_l = self._is_stalled(self.arm_hist_l, self.hand_hist_l, self.tac_hist_l, min_step=90)

        return {
            "step": step,
            "time_s": round(step * CTRL_DT_S, 2),
            "q": q,
            "right_palm_xyz": np.round(p_r, 4).tolist(),
            "right_palm_tilt_deg": list(self.kin.palm_tilt_deg(R_r)),
            "left_palm_xyz": np.round(p_l, 4).tolist(),
            "left_palm_tilt_deg": list(self.kin.palm_tilt_deg(R_l)),
            "right_tactile": tac_r,
            "left_tactile": tac_l,
            "right_latched": self.latched_r,
            "left_latched": self.latched_l,
            "right_stalled": stall_r,
            "left_stalled": stall_l,
            "blackout": self.blackout_active,
            "right_hand_q": np.round(q[RIGHT_HAND_SLICE], 3).tolist(),
            "left_hand_q": np.round(q[LEFT_HAND_SLICE], 3).tolist(),
            "right_entry_xyz": np.round(self.entry_pose_r[0], 4).tolist() if self.entry_pose_r else None,
            "right_approach_xyz": np.round(self.approach_pose_r[0], 4).tolist() if self.approach_pose_r else None,
            "right_approach_tilt_deg": (
                list(self.kin.palm_tilt_deg(self.approach_pose_r[1])) if self.approach_pose_r else None
            ),
        }

    def _is_stalled(
        self,
        arm_hist: deque[np.ndarray],
        hand_hist: deque[np.ndarray],
        tac_hist: deque[tuple[int, int]],
        *,
        min_step: int = 90,
    ) -> bool:
        if self.step < min_step or len(arm_hist) < 31:
            return False
        arr = np.stack(list(arm_hist), axis=0)
        net_disp = float(np.linalg.norm(arr[-1] - arr[0]))
        spread = float(np.linalg.norm(arr - arr.mean(axis=0), axis=1).max())
        if not (net_disp < 0.035 and spread < 0.030):
            return False
        # Not stalled if fingers are actively closing/opening or had recent tactile contact (active grasp!)
        if len(hand_hist) >= 20:
            h_arr = np.stack(list(hand_hist)[-20:], axis=0)
            if float(np.linalg.norm(h_arr[-1] - h_arr[0])) > 0.04:
                return False
        if len(tac_hist) >= 1 and any(m >= 1 for m, _ in list(tac_hist)[-15:]):
            return False
        return True

    def start_skill(self, name: str, args: dict[str, Any], q_cur: np.ndarray) -> None:
        a = dict(args or {})
        if name == "run_frozen_policy":
            dur = float(np.clip(float(a.get("duration_s", 10.0)), 0.5, 40.0))
            max_steps = max(1, int(round(dur / CTRL_DT_S)))
            self.active_skill = ActiveSkill(
                name=name,
                args=a,
                start_step=self.step,
                max_steps=max_steps,
                subphase="run",
            )
            return

        if name == "tactile_search":
            arm: ArmSide = "left" if a.get("arm") == "left" else "right"
            pattern = str(a.get("pattern", "linear"))
            axis = str(a.get("axis", "-y"))
            span_m = float(np.clip(float(a.get("span_m", 0.088)), 0.015, 0.14))
            speed = float(np.clip(float(a.get("speed_mps", 0.025)), 0.010, 0.050))
            realign = bool(a.get("realign_to_approach", False))
            start_offset = a.get("start_offset_xyz")
            tilt_x = a.get("palm_tilt_x_deg")
            p_cur, R_cur = self.kin.fk(arm, q_cur)

            if realign:
                ap = self.approach_pose_r if arm == "right" else self.approach_pose_l
                ep = self.entry_pose_r if arm == "right" else self.entry_pose_l
                if ap is not None:
                    p_align = ap[0].copy()
                    # Start slightly ahead (+Y) of approach if sweeping -Y so full corridor is covered
                    if axis == "-y" and ep is not None:
                        p_align[1] = max(p_align[1], min(ep[0][1] - 0.010, p_align[1] + 0.028))
                    R_align = (
                        self.kin.palm_down_rot(tilt_x_deg=float(tilt_x))
                        if tilt_x is not None
                        else ap[1].copy()
                    )
                else:
                    p_align = p_cur.copy()
                    R_align = (
                        self.kin.palm_down_rot(tilt_x_deg=float(tilt_x))
                        if tilt_x is not None
                        else R_cur.copy()
                    )
            else:
                p_align = p_cur.copy()
                if isinstance(start_offset, (list, tuple)) and len(start_offset) == 3:
                    p_align = p_align + np.clip(np.asarray(start_offset, dtype=np.float64), -0.10, 0.10)
                R_align = (
                    self.kin.palm_down_rot(tilt_x_deg=float(tilt_x))
                    if tilt_x is not None
                    else R_cur.copy()
                )

            p_align = self.kin.clamp_workspace(p_align)
            arm_slice = LEFT_ARM_SLICE if arm == "left" else RIGHT_ARM_SLICE
            q_arm_cur = q_cur[arm_slice].copy()
            q_arm_align, _, _ = self.kin.arm(arm).solve_ik(q_arm_cur, p_align, R_align, max_iters=40)
            align_dist = float(np.linalg.norm(p_align - p_cur))
            align_ang = float(np.linalg.norm(q_arm_align - q_arm_cur))
            align_steps = max(12, min(40, int(round(max(align_dist / 0.05, align_ang / 0.5) / CTRL_DT_S)))) if (align_dist > 0.005 or align_ang > 0.08) else 0
            sweep_steps = max(10, int(round((span_m / speed) / CTRL_DT_S)))
            if pattern == "spiral":
                sweep_steps = max(60, int(round((span_m * 4.0 / speed) / CTRL_DT_S)))

            self.active_skill = ActiveSkill(
                name=name,
                args={**a, "arm": arm, "pattern": pattern, "axis": axis, "span_m": span_m, "speed_mps": speed},
                start_step=self.step,
                max_steps=align_steps + sweep_steps + 15,
                subphase="align" if align_steps > 0 else "sweep",
                q_start=q_arm_cur,
                q_target=q_arm_align,
                p_start=p_align,
                R_target=R_align,
                q_ik_seed=q_arm_align.copy(),
                extra={"align_steps": align_steps, "sweep_steps": sweep_steps},
            )
            return

        if name == "move_ee":
            arm = "left" if a.get("arm") == "left" else "right"
            dxyz = np.clip(np.asarray(a.get("dxyz", [0.0, 0.0, 0.0]), dtype=np.float64), -0.22, 0.22)
            speed = float(np.clip(float(a.get("speed_mps", 0.06)), 0.015, 0.18))
            p_cur, R_cur = self.kin.fk(arm, q_cur)
            p_tgt = self.kin.clamp_workspace(p_cur + dxyz)
            tx, ty, tz = a.get("palm_tilt_x_deg"), a.get("palm_tilt_y_deg"), a.get("palm_yaw_z_deg")
            if tx is not None or ty is not None or tz is not None:
                cx, cy, cz = self.kin.palm_tilt_deg(R_cur)
                R_tgt = self.kin.palm_down_rot(
                    tilt_x_deg=float(tx if tx is not None else cx),
                    tilt_y_deg=float(ty if ty is not None else cy),
                    yaw_z_deg=float(tz if tz is not None else cz),
                )
            else:
                R_tgt = R_cur.copy()
            arm_slice = LEFT_ARM_SLICE if arm == "left" else RIGHT_ARM_SLICE
            q_arm_cur = q_cur[arm_slice].copy()
            q_arm_tgt, _, _ = self.kin.arm(arm).solve_ik(q_arm_cur, p_tgt, R_tgt, max_iters=40)
            dist = float(np.linalg.norm(p_tgt - p_cur))
            n_steps = max(8, min(140, int(round(max(dist / speed, 0.35) / CTRL_DT_S))))
            self.active_skill = ActiveSkill(
                name=name,
                args={**a, "arm": arm},
                start_step=self.step,
                max_steps=n_steps,
                q_start=q_arm_cur,
                q_target=q_arm_tgt,
                p_start=p_cur,
                R_target=R_tgt,
                q_ik_seed=q_arm_cur.copy(),
                extra={"p_target": p_tgt},
            )
            return

        if name == "adjust_grasp":
            hand = "left" if a.get("hand") == "left" else "right"
            preset = str(a.get("preset", "gentle_grasp"))
            dur = float(np.clip(float(a.get("duration_s", 0.8)), 0.2, 3.0))
            h_slice = LEFT_HAND_SLICE if hand == "left" else RIGHT_HAND_SLICE
            q_h_cur = q_cur[h_slice].copy()
            if preset in O6_HAND_PRESETS:
                q_h_tgt = O6_HAND_PRESETS[preset].copy()
            else:
                delta = float(np.clip(float(a.get("delta_close", 0.15)), -0.6, 0.6))
                q_h_tgt = q_h_cur.copy()
                q_h_tgt[0] = np.clip(q_h_tgt[0] + 0.5 * delta, 0.0, 0.50)
                q_h_tgt[2:6] = np.clip(q_h_tgt[2:6] + delta, 0.0, 0.90)
            n_steps = max(6, int(round(dur / CTRL_DT_S)))
            self.active_skill = ActiveSkill(
                name=name,
                args={**a, "hand": hand, "preset": preset},
                start_step=self.step,
                max_steps=n_steps,
                q_start=q_h_cur,
                q_target=q_h_tgt,
            )
            return

        if name == "wrist_rotate":
            arm = "left" if a.get("arm") == "left" else "right"
            delta_deg = float(np.clip(float(a.get("delta_yaw_deg", 45.0)), -90.0, 90.0))
            dur = float(np.clip(float(a.get("duration_s", 1.2)), 0.3, 3.5))
            arm_slice = LEFT_ARM_SLICE if arm == "left" else RIGHT_ARM_SLICE
            q_arm_cur = q_cur[arm_slice].copy()
            q_arm_tgt = q_arm_cur.copy()
            q_arm_tgt[4] = np.clip(
                q_arm_cur[4] + math.radians(delta_deg),
                self.kin.arm(arm).lower[4],
                self.kin.arm(arm).upper[4],
            )
            n_steps = max(8, int(round(dur / CTRL_DT_S)))
            self.active_skill = ActiveSkill(
                name=name,
                args={**a, "arm": arm, "delta_yaw_deg": delta_deg},
                start_step=self.step,
                max_steps=n_steps,
                q_start=q_arm_cur,
                q_target=q_arm_tgt,
            )
            return

        # Default fallback: hold_and_observe
        dur = float(np.clip(float(a.get("duration_s", 0.5)), 0.15, 3.0))
        self.active_skill = ActiveSkill(
            name="hold_and_observe",
            args=a,
            start_step=self.step,
            max_steps=max(4, int(round(dur / CTRL_DT_S))),
            q_start=q_cur.copy(),
        )

    def _velocity_clamp(self, q_des: np.ndarray, max_step: float = 0.045) -> np.ndarray:
        if self.q_last_cmd is None:
            return q_des.copy()
        dq = np.clip(q_des - self.q_last_cmd, -max_step, max_step)
        return self.q_last_cmd + dq

    def _apply_tactile_compliance_hand(
        self,
        side: ArmSide,
        q_out: np.ndarray,
        q_cur: np.ndarray,
        tac_summary: dict[str, Any],
        palm_z: float,
        cap: int,
        slip_reflex: bool,
    ) -> None:
        """General 30 Hz per-finger tactile impedance ceiling & slip reflex (sensor-only).

        Prevents stiff PD finger drives from over-penetrating objects (force_limit /
        penetration_limit / pre-load overgrip / fragile crushing) using only public
        joint positions and per-finger tactile arrays.
        """
        if cap <= 0:
            return
        h_slice = LEFT_HAND_SLICE if side == "left" else RIGHT_HAND_SLICE
        hand_tac_max = int(tac_summary["max"])
        active_taxels = int(tac_summary["active_taxels"])
        # Strictly per-finger impedance ceiling on closing penetration error (q_cmd - q_meas).
        # Uses instant per-finger tactile (avoids phase-lagging frozen ACT's lift window while
        # preventing cross-finger pollution and capping stiff PD penetration error).
        per_f = tac_summary.get("per_finger_max") or {}
        dof_tac = [
            float(per_f.get("thumb", 0)),   # 0: thumb_cmc_pitch
            float(per_f.get("thumb", 0)),   # 1: thumb_cmc_yaw
            float(per_f.get("index", 0)),   # 2: index_mcp
            float(per_f.get("middle", 0)),  # 3: middle_mcp
            float(per_f.get("ring", 0)),    # 4: ring_mcp
            float(per_f.get("pinky", 0)),   # 5: pinky_mcp
        ]

        q_h_cur = q_cur[h_slice]
        q_h_cmd = q_out[h_slice].copy()

        # Optional 30 Hz tactile disturbance / slip-arrest reflex (flicker-tolerant, sensor-only)
        eff_cap = float(cap)
        if slip_reflex:
            hist = self.tac_hist_l if side == "left" else self.tac_hist_r
            touch_z = self.touch_palm_z_l if side == "left" else self.touch_palm_z_r
            already = self.slip_reflex_l if side == "left" else self.slip_reflex_r
            if already and float((q_h_cmd[2:6] - q_h_cur[2:6]).mean()) < -0.025:
                if side == "left":
                    self.slip_reflex_l = False
                    self.slip_boost_q_l = None
                else:
                    self.slip_reflex_r = False
                    self.slip_boost_q_r = None
                already = False
            elif not already and touch_z is not None and (palm_z - touch_z) >= 0.055 and len(hist) >= 16:
                hist_list = list(hist)
                prev_win = hist_list[-16:-2]
                contact_ratio = sum(1 for m, _ in prev_win if m >= 1) / float(len(prev_win))
                if contact_ratio >= 0.35:
                    prev_tac_med = float(np.median([m for m, _ in prev_win]))
                    prev_tax_med = float(np.median([tx for _, tx in prev_win]))
                    tac_jump = hand_tac_max - prev_tac_med
                    tax_jump = active_taxels - prev_tax_med
                    if (
                        (tac_jump >= 7.0 and active_taxels >= 3)
                        or (tax_jump >= 4.0 and hand_tac_max >= 8)
                        or (prev_tac_med >= 8.0 and hand_tac_max == 0 and hist_list[-2][0] == 0)
                    ):
                        already = True
                        boost_tgt = q_h_cur.copy()
                        boost_tgt[0] = min(0.45, boost_tgt[0] + 0.028)
                        boost_tgt[2:6] = np.minimum(0.75, boost_tgt[2:6] + 0.055)
                        if side == "left":
                            self.slip_reflex_l = True
                            self.slip_boost_q_l = boost_tgt
                            self.slip_reflex_step_l = self.step
                        else:
                            self.slip_reflex_r = True
                            self.slip_boost_q_r = boost_tgt
                            self.slip_reflex_step_r = self.step
                        print(
                            f"[RUA-SLIP-REFLEX] side={side} step={self.step} tac={hand_tac_max} "
                            f"tax={active_taxels} prev_med=({prev_tac_med:.1f},{prev_tax_med:.1f}) "
                            f"dz={palm_z - touch_z:.3f}m",
                            flush=True,
                        )
            if already:
                eff_cap = min(24.0, max(eff_cap * 2.0, 22.0))
                boost_q = self.slip_boost_q_l if side == "left" else self.slip_boost_q_r
                if boost_q is not None:
                    q_h_cmd[0] = max(q_h_cmd[0], float(boost_q[0]))
                    q_h_cmd[2:6] = np.maximum(q_h_cmd[2:6], boost_q[2:6])

        dq_max_contact = 0.008 if eff_cap <= 12.0 else 0.011
        dq_pre_touch = 0.011 if eff_cap <= 12.0 else 0.013
        for k in range(6):
            t_loc = float(dof_tac[k])
            if t_loc >= 1.0:
                if t_loc < eff_cap:
                    frac = t_loc / max(1.0, eff_cap)
                    dq_allow = dq_max_contact * (1.0 - frac) + 0.0018
                elif t_loc < 2.0 * eff_cap:
                    dq_allow = 0.0005
                else:
                    over = min(2.0, (t_loc - 2.0 * eff_cap) / max(6.0, eff_cap))
                    dq_allow = -0.0015 * over
                if q_h_cmd[k] > q_h_cur[k] + dq_allow:
                    q_h_cmd[k] = q_h_cur[k] + dq_allow
            elif k != 1:
                if q_h_cmd[k] > q_h_cur[k] + dq_pre_touch:
                    q_h_cmd[k] = q_h_cur[k] + dq_pre_touch

        q_out[h_slice] = q_h_cmd

    def step_active_skill(
        self,
        state_summary: dict[str, Any],
        act_policy_action: np.ndarray | None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Execute one 30 Hz step of active skill.

        Returns (q_cmd_26, receipt_or_None). Non-None receipt indicates the skill
        completed or was interrupted by a high-frequency event and control should
        return to the high-level Brain on the next step.
        """
        q_cur = state_summary["q"]
        sk = self.active_skill
        if sk is None:
            q_out = q_cur.copy()
            self.q_last_cmd = q_out.copy()
            return q_out, {"status": "idle"}

        sk.step_in_skill += 1
        tac_r_max = int(state_summary["right_tactile"]["max"])
        tac_l_max = int(state_summary["left_tactile"]["max"])
        receipt: dict[str, Any] | None = None

        if sk.name == "run_frozen_policy":
            q_out = act_policy_action.copy() if act_policy_action is not None else q_cur.copy()
            gate = str(sk.args.get("tactile_gate_hand", "none"))
            confirm_n = max(1, int(sk.args.get("tactile_confirm_frames", 2)))
            gate_r = gate in ("right", "both")
            gate_l = gate in ("left", "both")

            just_latched_r = False
            just_latched_l = False
            if gate_r and not self.latched_r:
                if self.tac_consec_r >= confirm_n:
                    self.latched_r = True
                    self.latch_step_r = self.step
                    just_latched_r = True
                elif self.q_init is not None:
                    q_out[RIGHT_HAND_SLICE] = self.q_init[RIGHT_HAND_SLICE]
            if gate_l and not self.latched_l:
                if self.tac_consec_l >= confirm_n:
                    self.latched_l = True
                    self.latch_step_l = self.step
                    just_latched_l = True
                elif self.q_init is not None:
                    q_out[LEFT_HAND_SLICE] = self.q_init[LEFT_HAND_SLICE]

            # General 30 Hz per-finger tactile force compliance & slip reflex
            comp_cap = int(sk.args.get("force_compliance_cap", 0) or 0)
            slip_rfx = bool(sk.args.get("slip_reflex", False))
            if comp_cap > 0:
                if not (gate_r and not self.latched_r):
                    self._apply_tactile_compliance_hand(
                        "right",
                        q_out,
                        q_cur,
                        state_summary["right_tactile"],
                        float(state_summary["right_palm_xyz"][2]),
                        comp_cap,
                        slip_rfx,
                    )
                if not (gate_l and not self.latched_l):
                    self._apply_tactile_compliance_hand(
                        "left",
                        q_out,
                        q_cur,
                        state_summary["left_tactile"],
                        float(state_summary["left_palm_xyz"][2]),
                        comp_cap,
                        slip_rfx,
                    )

            if tac_r_max >= 1 or tac_l_max >= 1:
                sk.extra["contact_frames"] = int(sk.extra.get("contact_frames", 0)) + 1
                if sk.extra["contact_frames"] >= 15:
                    sk.had_contact_in_skill = True
                sk.contact_loss_count = 0
            elif sk.had_contact_in_skill:
                sk.contact_loss_count += 1

            # Track empty-air grasp detection per hand (moved >= 5cm, closed fingers >= 0.16 rad, zero tactile)
            r_moved = (
                self.entry_pose_r is not None
                and float(np.linalg.norm(np.asarray(state_summary["right_palm_xyz"]) - self.entry_pose_r[0])) > 0.05
            )
            l_moved = (
                self.entry_pose_l is not None
                and float(np.linalg.norm(np.asarray(state_summary["left_palm_xyz"]) - self.entry_pose_l[0])) > 0.05
            )
            if self.q_init is not None:
                r_closed = float(np.mean(q_cur[RIGHT_HAND_SLICE][2:6] - self.q_init[RIGHT_HAND_SLICE][2:6])) >= 0.16
                l_closed = float(np.mean(q_cur[LEFT_HAND_SLICE][2:6] - self.q_init[LEFT_HAND_SLICE][2:6])) >= 0.16
            else:
                r_closed = l_closed = False
            self.empty_grasp_consec_r = self.empty_grasp_consec_r + 1 if (r_moved and r_closed and tac_r_max == 0 and not gate_r) else 0
            self.empty_grasp_consec_l = self.empty_grasp_consec_l + 1 if (l_moved and l_closed and tac_l_max == 0 and not gate_l) else 0

            r_stall_hit = (
                bool(sk.args.get("stop_on_stall", False))
                and sk.step_in_skill >= 40
                and ((gate_r and not self.latched_r and state_summary["right_stalled"])
                     or (not gate_r and r_moved and state_summary["right_stalled"] and tac_r_max == 0))
            )
            l_stall_hit = (
                bool(sk.args.get("stop_on_stall", False))
                and sk.step_in_skill >= 40
                and ((gate_l and not self.latched_l and state_summary["left_stalled"])
                     or (not gate_l and l_moved and state_summary["left_stalled"] and tac_l_max == 0))
            )
            empty_arm: str | None = None
            if bool(sk.args.get("stop_on_empty_grasp", False)) and sk.step_in_skill >= 30:
                if self.empty_grasp_consec_l >= 10:
                    empty_arm = "left"
                elif self.empty_grasp_consec_r >= 10:
                    empty_arm = "right"

            # High-frequency event interrupts
            if bool(sk.args.get("stop_on_contact", False)) and (just_latched_r or just_latched_l):
                receipt = {
                    "status": "interrupted",
                    "event": "TACTILE_CONTACT",
                    "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                    "right_tactile": state_summary["right_tactile"],
                    "left_tactile": state_summary["left_tactile"],
                }
            elif empty_arm is not None:
                receipt = {
                    "status": "interrupted",
                    "event": "EMPTY_GRASP",
                    "arm": empty_arm,
                    "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                    "left_palm_xyz": state_summary["left_palm_xyz"],
                    "right_palm_xyz": state_summary["right_palm_xyz"],
                    "left_tactile_max": tac_l_max,
                    "right_tactile_max": tac_r_max,
                }
            elif r_stall_hit or l_stall_hit:
                s_arm = "left" if (l_stall_hit and not r_stall_hit) else "right"
                receipt = {
                    "status": "interrupted",
                    "event": "ARM_STALL",
                    "arm": s_arm,
                    "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                    "right_palm_xyz": state_summary["right_palm_xyz"],
                    "right_palm_tilt_deg": state_summary["right_palm_tilt_deg"],
                    "left_palm_xyz": state_summary["left_palm_xyz"],
                    "right_tactile_max": tac_r_max,
                    "left_tactile_max": tac_l_max,
                }
            elif bool(sk.args.get("stop_on_blackout", False)) and state_summary["blackout"]:
                receipt = {
                    "status": "interrupted",
                    "event": "BLACKOUT",
                    "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                }
            elif bool(sk.args.get("stop_on_contact_loss", False)) and sk.contact_loss_count >= 6:
                receipt = {
                    "status": "interrupted",
                    "event": "TACTILE_LOST",
                    "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                }
            elif sk.step_in_skill >= sk.max_steps:
                receipt = {
                    "status": "completed",
                    "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                    "right_latched": self.latched_r,
                    "right_tactile_max": tac_r_max,
                }
            self.q_last_cmd = q_out.copy()
            if receipt is not None:
                self.active_skill = None
            return q_out, receipt

        if sk.name == "tactile_search":
            arm: ArmSide = sk.args["arm"]
            arm_slice = LEFT_ARM_SLICE if arm == "left" else RIGHT_ARM_SLICE
            hand_slice = LEFT_HAND_SLICE if arm == "left" else RIGHT_HAND_SLICE
            hold_open = bool(sk.args.get("hold_fingers_open", True))
            stop_tac = bool(sk.args.get("stop_on_tactile", True))
            confirm_n = max(2, int(sk.args.get("confirm_frames", 3)))
            cur_tac_max = tac_l_max if arm == "left" else tac_r_max

            # Hold the OTHER arm & hand steady at q_last_cmd during tactile_search so bimanual
            # holds (e.g. right hand holding an object while left arm searches) are never disturbed!
            q_out = q_cur.copy() if self.q_last_cmd is None else self.q_last_cmd.copy()
            if hold_open and self.q_init is not None:
                q_out[hand_slice] = self.q_init[hand_slice]

            # Tactile confirmation dwell: pause gently at contact pose so physical contact > 40ms confirms cleanly!
            if stop_tac and cur_tac_max >= 1:
                sk.contact_confirm_count += 1
                if sk.contact_hold_q is None:
                    sk.contact_hold_q = q_cur[arm_slice].copy()
                q_out[arm_slice] = sk.contact_hold_q
                if sk.contact_confirm_count >= confirm_n:
                    if arm == "right":
                        self.latched_r = True
                        self.latch_step_r = self.step
                    else:
                        self.latched_l = True
                        self.latch_step_l = self.step
                    receipt = {
                        "status": "contact_latched",
                        "event": "TACTILE_CONTACT",
                        "arm": arm,
                        "subphase": sk.subphase,
                        "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                        "palm_xyz": state_summary[f"{arm}_palm_xyz"],
                        "tactile": state_summary[f"{arm}_tactile"],
                    }
                    self.q_last_cmd = q_out.copy()
                    self.active_skill = None
                    return q_out, receipt
                self.q_last_cmd = q_out.copy()
                return q_out, None
            else:
                sk.contact_confirm_count = 0
                sk.contact_hold_q = None

            sk.subphase_step += 1
            if sk.subphase == "align":
                n_al = max(1, int(sk.extra["align_steps"]))
                u = _cosine_ease(sk.subphase_step / n_al)
                q_arm_des = sk.q_start + u * (sk.q_target - sk.q_start)
                if sk.subphase_step >= n_al:
                    sk.subphase = "sweep"
                    sk.subphase_step = 0
                    sk.q_ik_seed = sk.q_target.copy()
            else:
                n_sw = max(1, int(sk.extra["sweep_steps"]))
                frac = min(1.0, sk.subphase_step / n_sw)
                span_m = float(sk.args["span_m"])
                pattern = sk.args["pattern"]
                axis = sk.args["axis"]
                p_des = sk.p_start.copy()
                if pattern == "spiral":
                    theta = frac * 4.0 * math.pi
                    rad = frac * span_m * 0.5
                    p_des[0] += rad * math.cos(theta)
                    p_des[1] += rad * math.sin(theta)
                else:
                    axis_vec = {
                        "-y": np.array([0.0, -1.0, 0.0]),
                        "+y": np.array([0.0, 1.0, 0.0]),
                        "-x": np.array([-1.0, 0.0, 0.0]),
                        "+x": np.array([1.0, 0.0, 0.0]),
                        "-z": np.array([0.0, 0.0, -1.0]),
                        "+z": np.array([0.0, 0.0, 1.0]),
                    }.get(axis, np.array([0.0, -1.0, 0.0]))
                    p_des = p_des + (frac * span_m) * axis_vec
                p_des = self.kin.clamp_workspace(p_des)
                q_arm_des, _, _ = self.kin.arm(arm).solve_ik(sk.q_ik_seed, p_des, sk.R_target, max_iters=20)
                sk.q_ik_seed = q_arm_des.copy()
                if sk.subphase_step >= n_sw:
                    receipt = {
                        "status": "span_exhausted_no_contact",
                        "arm": arm,
                        "elapsed_s": round(sk.step_in_skill * CTRL_DT_S, 2),
                        "palm_xyz": state_summary[f"{arm}_palm_xyz"],
                        "tactile_max": cur_tac_max,
                    }

            q_out[arm_slice] = q_arm_des
            q_out = self._velocity_clamp(q_out, max_step=0.04)
            if hold_open and self.q_init is not None:
                q_out[hand_slice] = self.q_init[hand_slice]
            self.q_last_cmd = q_out.copy()
            if receipt is not None:
                self.active_skill = None
            return q_out, receipt

        if sk.name == "move_ee":
            arm = sk.args["arm"]
            arm_slice = LEFT_ARM_SLICE if arm == "left" else RIGHT_ARM_SLICE
            hand_slice = LEFT_HAND_SLICE if arm == "left" else RIGHT_HAND_SLICE
            cur_tac_max = tac_l_max if arm == "left" else tac_r_max
            hold_open = bool(sk.args.get("hold_fingers_open", False))
            stop_tac = bool(sk.args.get("stop_on_tactile", False))

            q_out = q_cur.copy() if self.q_last_cmd is None else self.q_last_cmd.copy()
            if stop_tac and cur_tac_max >= 1:
                sk.contact_confirm_count += 1
                if sk.contact_confirm_count >= 2:
                    if arm == "right":
                        self.latched_r = True
                    else:
                        self.latched_l = True
                    receipt = {
                        "status": "interrupted",
                        "event": "TACTILE_CONTACT",
                        "arm": arm,
                        "palm_xyz": state_summary[f"{arm}_palm_xyz"],
                        "tactile": state_summary[f"{arm}_tactile"],
                    }
                    self.active_skill = None
                    return q_out, receipt
            else:
                sk.contact_confirm_count = 0

            u = _cosine_ease(sk.step_in_skill / max(1, sk.max_steps))
            p_des = sk.p_start + u * (sk.extra["p_target"] - sk.p_start)
            q_arm_des, _, _ = self.kin.arm(arm).solve_ik(sk.q_ik_seed, p_des, sk.R_target, max_iters=20)
            sk.q_ik_seed = q_arm_des.copy()
            q_out[arm_slice] = q_arm_des
            q_out = self._velocity_clamp(q_out, max_step=0.045)
            if hold_open and self.q_init is not None:
                q_out[hand_slice] = self.q_init[hand_slice]
            if sk.step_in_skill >= sk.max_steps:
                receipt = {
                    "status": "completed",
                    "arm": arm,
                    "palm_xyz": state_summary[f"{arm}_palm_xyz"],
                    "tactile_max": cur_tac_max,
                }
                self.active_skill = None
            self.q_last_cmd = q_out.copy()
            return q_out, receipt

        if sk.name == "adjust_grasp":
            hand = sk.args["hand"]
            hand_slice = LEFT_HAND_SLICE if hand == "left" else RIGHT_HAND_SLICE
            cur_tac_max = tac_l_max if hand == "left" else tac_r_max
            cap = sk.args.get("max_tactile_count")
            q_out = q_cur.copy() if self.q_last_cmd is None else self.q_last_cmd.copy()
            if cap is not None and cur_tac_max >= int(cap):
                receipt = {
                    "status": "tactile_cap_reached",
                    "hand": hand,
                    "tactile_max": cur_tac_max,
                }
                self.active_skill = None
                return q_out, receipt
            u = _cosine_ease(sk.step_in_skill / max(1, sk.max_steps))
            q_out[hand_slice] = sk.q_start + u * (sk.q_target - sk.q_start)
            if sk.step_in_skill >= sk.max_steps:
                receipt = {"status": "completed", "hand": hand, "tactile_max": cur_tac_max}
                self.active_skill = None
            self.q_last_cmd = q_out.copy()
            return q_out, receipt

        if sk.name == "wrist_rotate":
            arm = sk.args["arm"]
            arm_slice = LEFT_ARM_SLICE if arm == "left" else RIGHT_ARM_SLICE
            cur_tac_max = tac_l_max if arm == "left" else tac_r_max
            q_out = q_cur.copy() if self.q_last_cmd is None else self.q_last_cmd.copy()
            u = _cosine_ease(sk.step_in_skill / max(1, sk.max_steps))
            q_out[arm_slice] = sk.q_start + u * (sk.q_target - sk.q_start)
            if cur_tac_max >= 1:
                sk.had_contact_in_skill = True
            elif sk.had_contact_in_skill and bool(sk.args.get("stop_on_tactile_drop", True)):
                receipt = {"status": "interrupted", "event": "TACTILE_LOST", "arm": arm}
                self.active_skill = None
            elif sk.step_in_skill >= sk.max_steps:
                receipt = {"status": "completed", "arm": arm, "tactile_max": cur_tac_max}
                self.active_skill = None
            self.q_last_cmd = q_out.copy()
            return q_out, receipt

        # hold_and_observe
        q_out = sk.q_start.copy() if sk.q_start is not None else q_cur.copy()
        if bool(sk.args.get("stop_on_contact", False)) and (tac_r_max >= 1 or tac_l_max >= 1):
            receipt = {"status": "interrupted", "event": "TACTILE_CONTACT"}
            self.active_skill = None
        elif sk.step_in_skill >= sk.max_steps:
            receipt = {"status": "completed", "right_tactile_max": tac_r_max, "left_tactile_max": tac_l_max}
            self.active_skill = None
        self.q_last_cmd = q_out.copy()
        return q_out, receipt
