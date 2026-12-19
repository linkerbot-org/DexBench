#!/usr/bin/env python3
"""30 Hz Direct Dexterous Manipulation Skill Library for Pure RUA (ar508_o6, 0 GPU).

All 8 skills operate strictly on public observations (26-DoF proprioception, RGB,
per-finger 5x12x6 tactile arrays) + public embodiment calibration (kinematics.py +
vision_3d.py). Zero frozen imitation policy and zero privileged simulator state.

Skills:
  1. grasp_at_pixel          - Visual 3D localization (single-view plane or 2-view stereo)
                               + pre-grasp clearance + compliant approach + 30Hz per-finger
                               tactile force-controlled grasp + optional lift
  2. move_grasp_to_3d        - Move grasp cavity (or held object) to 3D xyz or camera pixel,
                               with continuous 30Hz per-finger force regulation & optional release
  3. move_ee_delta           - Fine relative Cartesian & wrist orientation delta
  4. execute_hand_control    - Direct OpenRUA-style per-finger tactile hand control
  5. tactile_search          - Blind linear/spiral tactile contact sweep (+ optional auto-grasp)
  6. compliant_twist_or_insert - Contact-rich axial twist (unscrew/reorient) or spiral insertion
  7. bimanual_transfer       - Dual-arm handover or relative-to-other-hand alignment/nesting
  8. hold_and_observe        - Steady hold with continuous force regulation & slip reflex
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from hand_controller import (
    HAND_LOWER,
    HAND_POSTURES,
    TactileHandRegulator,
    build_approach_rotation,
    extract_finger_tactile_stats,
    grasp_center_world,
    hand_base_for_grasp_target,
)
from kinematics import (
    ArmSide,
    DualArmO6Kinematics,
    LEFT_ARM_SLICE,
    LEFT_HAND_SLICE,
    RIGHT_ARM_SLICE,
    RIGHT_HAND_SLICE,
)
from vision_3d import TABLE_Z_M, pixel_to_world_plane, triangulate_two_views

CONTROL_DT = 1.0 / 30.0

# Safe hand_base_link envelope for Direct O6 manipulation (prevents table collision & workspace extremes)
DIRECT_HB_BOUNDS = {
    "x": (0.24, 0.78),
    "y": (0.14, 0.96),
    "z": (0.995, 1.58),
}

# Neutral ergonomic IK restart seeds in case current joint seed is near wrist limits
_NEUTRAL_SEED = {
    "left": np.array([-0.30, -0.50, -0.20, 1.30, 0.0, 0.20, 0.0], dtype=np.float64),
    "right": np.array([0.30, -0.50, 0.20, 1.30, 0.0, 0.20, 0.0], dtype=np.float64),
}


def _arm_slice(side: ArmSide) -> slice:
    return LEFT_ARM_SLICE if side == "left" else RIGHT_ARM_SLICE


def _hand_slice(side: ArmSide) -> slice:
    return LEFT_HAND_SLICE if side == "left" else RIGHT_HAND_SLICE


def _other(side: ArmSide) -> ArmSide:
    return "right" if side == "left" else "left"


def _clamp_hb(pos: np.ndarray) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64).copy()
    p[0] = np.clip(p[0], *DIRECT_HB_BOUNDS["x"])
    p[1] = np.clip(p[1], *DIRECT_HB_BOUNDS["y"])
    p[2] = np.clip(p[2], *DIRECT_HB_BOUNDS["z"])
    return p


def _clamp_grasp_xyz(pos: np.ndarray) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64).copy()
    p[0] = np.clip(p[0], 0.28, 0.76)
    p[1] = np.clip(p[1], 0.18, 0.94)
    p[2] = np.clip(p[2], TABLE_Z_M + 0.015, 1.48)
    return p


def _solve_ik_robust(
    kin: DualArmO6Kinematics,
    side: ArmSide,
    q_seed: np.ndarray,
    target_hb: np.ndarray,
    target_rot: np.ndarray | None,
) -> tuple[np.ndarray, float, float]:
    arm = kin.arm(side)
    hb = _clamp_hb(target_hb)
    q_sol, perr, rerr = arm.solve_ik(q_seed, hb, target_rot, max_iters=50)
    if perr > 0.004:
        # Try ergonomic neutral seed if current posture is stuck near wrist limit,
        # but only accept if joint jump is reasonable (<= 1.4 rad max joint diff).
        q2, perr2, rerr2 = arm.solve_ik(_NEUTRAL_SEED[side], hb, target_rot, max_iters=60)
        if perr2 < perr * 0.7 and float(np.max(np.abs(q2 - q_seed))) < 1.4:
            q_sol, perr, rerr = q2, perr2, rerr2
    return q_sol, perr, rerr


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return R0.copy()
    if a >= 1.0:
        return R1.copy()
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1], axis=0)))
    return slerp(a).as_matrix()


@dataclass
class ActiveDirectSkill:
    name: str
    args: dict[str, Any]
    start_step: int
    steps_elapsed: int = 0
    phase: str = "init"
    phase_step: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class DirectCerebellum:
    """30 Hz Direct dexterous manipulation cerebellum for one episode (0 GPU)."""

    def __init__(
        self,
        kin: DualArmO6Kinematics,
        *,
        delivered_wh: tuple[int, int] = (640, 400),
        resize_mode: str = "stretch",
    ) -> None:
        self.kin = kin
        self.delivered_wh = delivered_wh
        self.resize_mode = resize_mode

        self.q_last_cmd: np.ndarray | None = None
        self.q_hold_arm: dict[ArmSide, np.ndarray] = {}
        self.hand_reg: dict[ArmSide, TactileHandRegulator] = {
            "left": TactileHandRegulator(side="left"),
            "right": TactileHandRegulator(side="right"),
        }
        self.active_grasp_mode: dict[ArmSide, str] = {"left": "power", "right": "power"}
        self.active_skill: ActiveDirectSkill | None = None
        self.last_blackout: bool = False

    def observe(self, step: int, obs: dict[str, Any]) -> dict[str, Any]:
        q = np.asarray(obs["observation.state"], dtype=np.float64)
        if self.q_last_cmd is None:
            self.q_last_cmd = q.copy()
            self.q_hold_arm["left"] = q[LEFT_ARM_SLICE].copy()
            self.q_hold_arm["right"] = q[RIGHT_ARM_SLICE].copy()

        pl, Rl = self.kin.fk("left", q)
        pr, Rr = self.kin.fk("right", q)
        gl = grasp_center_world("left", pl, Rl, self.active_grasp_mode["left"])
        gr = grasp_center_world("right", pr, Rr, self.active_grasp_mode["right"])

        ltac = extract_finger_tactile_stats(obs.get("observation.tactile.left"))
        rtac = extract_finger_tactile_stats(obs.get("observation.tactile.right"))

        head = obs.get("observation.images.head_left")
        wr = obs.get("observation.images.wrist_right")
        head_mean = float(np.asarray(head, dtype=np.float32).mean()) if head is not None else 0.0
        wr_mean = float(np.asarray(wr, dtype=np.float32).mean()) if wr is not None else 0.0
        blackout = bool((head is not None and head_mean < 4.0) and (wr is not None and wr_mean < 4.0))
        self.last_blackout = blackout

        return {
            "step": int(step),
            "time_s": round(step * CONTROL_DT, 2),
            "q": q,
            "left_palm_xyz": [round(float(x), 4) for x in pl],
            "right_palm_xyz": [round(float(x), 4) for x in pr],
            "left_grasp_xyz": [round(float(x), 4) for x in gl],
            "right_grasp_xyz": [round(float(x), 4) for x in gr],
            "left_palm_R": Rl,
            "right_palm_R": Rr,
            "left_palm_tilt_deg": list(self.kin.palm_tilt_deg(Rl)),
            "right_palm_tilt_deg": list(self.kin.palm_tilt_deg(Rr)),
            "left_tactile": ltac,
            "right_tactile": rtac,
            "left_holding": bool(self.hand_reg["left"].active_force_hold and int(ltac["max"]) >= 2),
            "right_holding": bool(self.hand_reg["right"].active_force_hold and int(rtac["max"]) >= 2),
            "blackout": blackout,
        }

    def _resolve_pixel_to_3d(self, args: dict[str, Any], q: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Resolve 3D world target from explicit xyz OR two-view stereo OR single-view plane projection."""
        info: dict[str, Any] = {}
        if "target_xyz" in args and args["target_xyz"] is not None:
            xyz = _clamp_grasp_xyz(np.asarray(args["target_xyz"], dtype=np.float64)[:3])
            info["source"] = "explicit_xyz"
            info["target_xyz"] = [round(float(x), 4) for x in xyz]
            return xyz, info

        cam1 = str(args.get("camera", "head_left"))
        xy1 = args.get("xy_1000")
        if xy1 is None or len(xy1) < 2:
            return None, {"error": "missing_xy_1000_or_target_xyz"}
        u1, v1 = float(xy1[0]), float(xy1[1])

        cam2 = args.get("camera2")
        xy2 = args.get("xy2_1000")
        if cam2 and xy2 is not None and len(xy2) >= 2 and str(cam2) != cam1:
            tri = triangulate_two_views(
                cam1,  # type: ignore[arg-type]
                (u1, v1),
                str(cam2),  # type: ignore[arg-type]
                (float(xy2[0]), float(xy2[1])),
                q,
                delivered_wh=self.delivered_wh,
                resize_mode=self.resize_mode,
            )
            if tri is not None:
                pt, skew_mm = tri
                info["triangulation_skew_mm"] = round(skew_mm, 1)
                if skew_mm <= 45.0 and 0.24 <= pt[0] <= 0.80 and 0.14 <= pt[1] <= 0.96 and TABLE_Z_M - 0.02 <= pt[2] <= 1.50:
                    xyz = _clamp_grasp_xyz(pt)
                    info["source"] = f"stereo_{cam1}+{cam2}"
                    info["target_xyz"] = [round(float(x), 4) for x in xyz]
                    return xyz, info
                info["stereo_fallback_reason"] = f"skew_or_bounds({skew_mm:.1f}mm, {np.round(pt,3).tolist()})"

        h_above = float(np.clip(args.get("height_above_table_m", 0.045), 0.012, 0.45))
        z_plane = TABLE_Z_M + h_above
        pt = pixel_to_world_plane(
            cam1,  # type: ignore[arg-type]
            u1,
            v1,
            z_plane,
            q,
            delivered_wh=self.delivered_wh,
            resize_mode=self.resize_mode,
        )
        if pt is None:
            return None, {**info, "error": f"ray_plane_miss({cam1},{u1},{v1},z={z_plane:.3f})"}
        xyz = _clamp_grasp_xyz(pt)
        info["source"] = f"plane_{cam1}_z={z_plane:.3f}"
        info["target_xyz"] = [round(float(x), 4) for x in xyz]
        return xyz, info

    def _step_hands(self, state: dict[str, Any], q_cmd: np.ndarray) -> dict[ArmSide, dict[str, object]]:
        """Run both hands' 30 Hz TactileHandRegulator every step so held objects never slip or crush."""
        assert self.q_last_cmd is not None
        q = state["q"]
        out: dict[ArmSide, dict[str, object]] = {}
        for side in ("left", "right"):
            hsl = _hand_slice(side)  # type: ignore[arg-type]
            tac = state[f"{side}_tactile"]
            q_h, info = self.hand_reg[side].step(q[hsl], self.q_last_cmd[hsl], tac)  # type: ignore[index]
            q_cmd[hsl] = q_h
            out[side] = info  # type: ignore[index]
        return out

    def _step_arm_toward(
        self,
        q_cmd: np.ndarray,
        side: ArmSide,
        target_hb: np.ndarray,
        target_rot: np.ndarray,
        max_joint_rad_step: float = 0.045,
    ) -> tuple[float, float]:
        """Solve robust IK and rate-limit arm joint command smoothly from q_last_cmd."""
        assert self.q_last_cmd is not None
        asl = _arm_slice(side)
        q_cur = self.q_last_cmd[asl]
        q_sol, perr, rerr = _solve_ik_robust(self.kin, side, q_cur, target_hb, target_rot)
        dq = np.clip(q_sol - q_cur, -max_joint_rad_step, max_joint_rad_step)
        q_next = np.clip(q_cur + dq, self.kin.arm(side).lower, self.kin.arm(side).upper)
        q_cmd[asl] = q_next
        self.q_hold_arm[side] = q_next.copy()
        return perr, rerr

    def start_skill(self, name: str, args: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
        """Initialize an active skill; returns an immediate error receipt if parameters cannot be resolved."""
        q = state["q"]
        if self.q_last_cmd is None:
            self.q_last_cmd = q.copy()
        self.q_hold_arm["left"] = self.q_last_cmd[LEFT_ARM_SLICE].copy()
        self.q_hold_arm["right"] = self.q_last_cmd[RIGHT_ARM_SLICE].copy()

        sk = ActiveDirectSkill(name=name, args=dict(args), start_step=state["step"])

        if name == "grasp_at_pixel":
            side: ArmSide = "left" if args.get("arm") == "left" else "right"
            xyz, pinfo = self._resolve_pixel_to_3d(args, q)
            if xyz is None:
                return {"skill": name, "status": "localization_failed", **pinfo}
            approach = str(args.get("approach", "top"))
            grasp_mode = str(args.get("grasp_mode", "power"))
            if grasp_mode not in ("pinch", "power", "gentle_cage"):
                grasp_mode = "power"
            yaw_deg = float(np.clip(args.get("yaw_deg", 0.0), -180.0, 180.0))
            pitch_deg = float(np.clip(args.get("pitch_deg", 0.0), -45.0, 45.0))
            pre_off = float(np.clip(args.get("pre_grasp_offset_m", 0.08), 0.03, 0.16))
            cap = int(np.clip(args.get("target_tactile_cap", 10), 4, 24))
            slip = bool(args.get("slip_reflex", False))
            lift_m = float(np.clip(args.get("lift_after_m", 0.0), 0.0, 0.25))
            speed = float(np.clip(args.get("speed_mps", 0.11), 0.03, 0.20))

            R_tgt, app_vec = build_approach_rotation(side, approach, yaw_deg=yaw_deg, pitch_deg=pitch_deg)  # type: ignore[arg-type]
            hb_target = _clamp_hb(hand_base_for_grasp_target(side, xyz, R_tgt, grasp_mode))
            hb_pre = _clamp_hb(hb_target - pre_off * app_vec)
            # Keep pre-grasp safely above tabletop (for side grasps, same Z as target so C-clamp slides horizontally!)
            if approach in ("side_inward", "front"):
                hb_pre[2] = max(hb_pre[2], TABLE_Z_M + 0.03)
            else:
                hb_pre[2] = max(hb_pre[2], TABLE_Z_M + 0.09)

            p0, R0 = self.kin.fk(side, self.q_last_cmd)
            self.active_grasp_mode[side] = grasp_mode
            # For horizontal cylinder/can/cup approaches (side_inward / front), use wide `open`
            # (thumb_yaw=0.15 raises thumb +81mm ABOVE the cylinder -> 140mm opening, ZERO clipping!).
            # Only use pre_cage/pre_pinch for top-down grasps where thumb must clear laterally.
            if approach in ("side_inward", "front"):
                pre_posture = "open"
            else:
                pre_posture = "pre_pinch" if grasp_mode == "pinch" else "pre_cage"
            self.hand_reg[side].configure(mode=pre_posture, target_tactile_cap=cap, slip_reflex=slip, active_force_hold=False)

            # Safe 3-stage overhead transit: lift_clear -> transit_xy (at safe high Z) -> descend_pre -> approach
            # Prevents dragging the hand/wrist sideways across neighboring tabletop cans/bottles/cups!
            z_clear = max(float(p0[2]), float(hb_pre[2]) + 0.14, TABLE_Z_M + 0.24)
            z_clear = min(z_clear, DIRECT_HB_BOUNDS["z"][1] - 0.05)
            hb_lift = _clamp_hb(np.array([p0[0], p0[1], z_clear], dtype=np.float64))
            hb_over = _clamp_hb(np.array([hb_pre[0], hb_pre[1], z_clear], dtype=np.float64))

            horiz_dist = float(np.linalg.norm(hb_pre[:2] - p0[:2]))
            need_lift = bool(horiz_dist > 0.05 and p0[2] < z_clear - 0.03)
            steps_lift_clr = max(8, min(45, int(math.ceil(abs(hb_lift[2] - p0[2]) / 0.14 * 30.0)))) if need_lift else 0
            steps_xy = max(10, min(65, int(math.ceil(horiz_dist / max(0.05, speed * 1.2) * 30.0)))) if horiz_dist > 0.02 else 0
            steps_desc = max(12, min(65, int(math.ceil(float(np.linalg.norm(hb_pre - hb_over)) / max(0.04, speed) * 30.0))))
            dist_app = float(np.linalg.norm(hb_target - hb_pre))
            steps_app = max(16, min(90, int(math.ceil(dist_app / 0.038 * 30.0))))

            sk.phase = "lift_clear" if need_lift else ("transit_xy" if steps_xy > 0 else "descend_pre")
            sk.extra = {
                "side": side,
                "pinfo": pinfo,
                "target_xyz": xyz,
                "approach": approach,
                "grasp_mode": grasp_mode,
                "R0": R0,
                "p0": p0,
                "R_tgt": R_tgt,
                "hb_lift": hb_lift,
                "hb_over": hb_over,
                "hb_pre": hb_pre,
                "hb_target": hb_target,
                "steps_lift_clr": steps_lift_clr,
                "steps_xy": steps_xy,
                "steps_desc": steps_desc,
                "steps_app": steps_app,
                "cap": cap,
                "slip": slip,
                "lift_m": lift_m,
                "approach_stopped_early": False,
            }

        elif name == "move_grasp_to_3d":
            side = "left" if args.get("arm") == "left" else "right"
            xyz, pinfo = self._resolve_pixel_to_3d(args, q)
            if xyz is None:
                return {"skill": name, "status": "localization_failed", **pinfo}
            p0, R0 = self.kin.fk(side, self.q_last_cmd)
            if bool(args.get("hold_fingers_open", False)):
                self.hand_reg[side].configure(mode="open", active_force_hold=False)
            elif "maintain_grasp_tactile" in args and args["maintain_grasp_tactile"]:
                self.hand_reg[side].target_tactile_cap = int(np.clip(args["maintain_grasp_tactile"], 4, 24))
                self.hand_reg[side].active_force_hold = True

            # CRITICAL: When already holding an object (active_force_hold=True), preserve current grasp
            # orientation R0 unless only a small yaw is requested — wrenching a held object by 38-45 deg
            # mid-transport twists fingertips into soft objects (penetration / overgrip / drop)!
            approach = args.get("approach")
            holding_now = bool(self.hand_reg[side].active_force_hold)
            if approach and not holding_now:
                R_tgt, _ = build_approach_rotation(
                    side,
                    str(approach),  # type: ignore[arg-type]
                    yaw_deg=float(args.get("yaw_deg", 0.0)),
                    pitch_deg=float(args.get("pitch_deg", 0.0)),
                )
            else:
                R_tgt = R0.copy()
                dyaw = float(args.get("yaw_deg", 0.0))
                if abs(dyaw) > 1e-3:
                    R_tgt = Rotation.from_euler("z", dyaw, degrees=True).as_matrix() @ R_tgt

            gm = self.active_grasp_mode[side]
            hb_tgt = _clamp_hb(hand_base_for_grasp_target(side, xyz, R_tgt, gm))
            speed = float(np.clip(args.get("speed_mps", 0.09), 0.02, 0.18))

            # Overhead transit clearance when moving horizontally > 6 cm (clears bin walls, tray rims, neighboring cups!)
            horiz_dist = float(np.linalg.norm(hb_tgt[:2] - p0[:2]))
            min_arc_z = (TABLE_Z_M + 0.31) if holding_now else (TABLE_Z_M + 0.25)
            z_clear = min(DIRECT_HB_BOUNDS["z"][1] - 0.04, max(float(p0[2]) + (0.06 if holding_now else 0.0), float(hb_tgt[2]) + 0.13, min_arc_z))
            use_arc = bool(horiz_dist > 0.06 and (p0[2] < z_clear - 0.02 or hb_tgt[2] < z_clear - 0.02))
            hb_over = _clamp_hb(np.array([hb_tgt[0], hb_tgt[1], z_clear], dtype=np.float64))
            steps_over = max(12, min(95, int(math.ceil(float(np.linalg.norm(hb_over - p0)) / max(0.04, speed) * 30.0)))) if use_arc else 0
            p_desc_from = hb_over if use_arc else p0
            steps_desc = max(10, min(90, int(math.ceil(float(np.linalg.norm(hb_tgt - p_desc_from)) / max(0.035, speed * 0.75) * 30.0))))

            sk.phase = "move_over" if use_arc else "move"
            sk.extra = {
                "side": side,
                "pinfo": pinfo,
                "p0": p0,
                "R0": R0,
                "hb_over": hb_over,
                "hb_tgt": hb_tgt,
                "R_tgt": R_tgt,
                "steps_over": steps_over,
                "total_steps": steps_desc,
                "stop_on_tactile": bool(args.get("stop_on_tactile", False)),
                "release_at_target": bool(args.get("release_at_target", False)),
                "tac_frames": 0,
            }

        elif name == "move_ee_delta":
            side = "left" if args.get("arm") == "left" else "right"
            dxyz = np.clip(np.asarray(args.get("dxyz", [0.0, 0.0, 0.0]), dtype=np.float64)[:3], -0.22, 0.22)
            p0, R0 = self.kin.fk(side, self.q_last_cmd)
            hb_tgt = _clamp_hb(p0 + dxyz)
            d_roll = float(np.clip(args.get("d_roll_deg", 0.0), -60.0, 60.0))
            d_pitch = float(np.clip(args.get("d_pitch_deg", 0.0), -60.0, 60.0))
            d_yaw = float(np.clip(args.get("d_yaw_deg", 0.0), -90.0, 90.0))
            R_delta = Rotation.from_euler("xyz", [d_roll, d_pitch, d_yaw], degrees=True).as_matrix()
            R_tgt = R_delta @ R0
            speed = float(np.clip(args.get("speed_mps", 0.06), 0.015, 0.16))
            dist = float(np.linalg.norm(hb_tgt - p0))
            ang_rad = float(Rotation.from_matrix(R_tgt @ R0.T).magnitude())
            total_steps = max(10, min(90, int(math.ceil(max(dist / speed, ang_rad / 0.9) * 30.0))))

            if bool(args.get("hold_fingers_open", False)):
                self.hand_reg[side].configure(mode="open", active_force_hold=False)
            sk.phase = "move"
            sk.extra = {
                "side": side,
                "p0": p0,
                "R0": R0,
                "hb_tgt": hb_tgt,
                "R_tgt": R_tgt,
                "total_steps": total_steps,
                "stop_on_tactile": bool(args.get("stop_on_tactile", False)),
                "tac_frames": 0,
            }

        elif name == "execute_hand_control":
            side = "left" if args.get("hand") == "left" else "right"
            mode = str(args.get("mode", "gentle_cage"))
            cap = int(np.clip(args.get("target_tactile_cap", 10), 4, 24))
            slip = bool(args.get("slip_reflex", False))
            dur = float(np.clip(args.get("duration_s", 1.2), 0.3, 4.0))
            custom_q = args.get("finger_targets_rad")
            tq = np.asarray(custom_q, dtype=np.float64)[:6] if (custom_q is not None and len(custom_q) == 6) else None
            is_closing = mode in ("pinch", "power", "gentle_cage", "custom")
            if mode in ("pinch", "power", "gentle_cage"):
                self.active_grasp_mode[side] = mode
            self.hand_reg[side].configure(
                mode=mode,
                target_q=tq,
                target_tactile_cap=cap,
                slip_reflex=slip,
                active_force_hold=is_closing,
            )
            sk.phase = "run"
            sk.extra = {
                "side": side,
                "mode": mode,
                "is_closing": is_closing,
                "max_steps": max(8, int(round(dur * 30.0))),
            }

        elif name == "tactile_search":
            side = "left" if args.get("arm") == "left" else "right"
            pattern = str(args.get("pattern", "linear"))
            axis = str(args.get("axis", "-y"))
            span_m = float(np.clip(args.get("span_m", 0.09), 0.015, 0.14))
            speed = float(np.clip(args.get("speed_mps", 0.025), 0.012, 0.05))
            hold_open = bool(args.get("hold_fingers_open", True))
            confirm = int(np.clip(args.get("confirm_frames", 3), 1, 8))
            auto_grasp = str(args.get("auto_grasp_mode", "none"))
            cap = int(np.clip(args.get("auto_grasp_tactile_cap", 9), 4, 20))
            lift_m = float(np.clip(args.get("lift_after_m", 0.0), 0.0, 0.22))

            p0, R0 = self.kin.fk(side, self.q_last_cmd)
            if args.get("palm_tilt_x_deg") is not None:
                R_sweep = self.kin.palm_down_rot(tilt_x_deg=float(args["palm_tilt_x_deg"]))
            else:
                R_sweep = R0.copy()
            if hold_open:
                self.hand_reg[side].configure(mode="open", active_force_hold=False)

            n_pts = max(18, min(180, int(math.ceil((span_m / speed) * 30.0))))
            waypoints: list[np.ndarray] = []
            if pattern == "spiral":
                n_pts = max(60, min(180, n_pts * 2))
                for i in range(1, n_pts + 1):
                    frac = i / n_pts
                    r = span_m * frac
                    th = 4.0 * math.pi * frac
                    waypoints.append(_clamp_hb(p0 + np.array([r * math.cos(th), r * math.sin(th), 0.0])))
            else:
                vec_map = {
                    "-y": np.array([0.0, -1.0, 0.0]),
                    "+y": np.array([0.0, 1.0, 0.0]),
                    "-x": np.array([-1.0, 0.0, 0.0]),
                    "+x": np.array([1.0, 0.0, 0.0]),
                    "-z": np.array([0.0, 0.0, -1.0]),
                    "+z": np.array([0.0, 0.0, 1.0]),
                }
                v = vec_map.get(axis, np.array([0.0, -1.0, 0.0]))
                for i in range(1, n_pts + 1):
                    waypoints.append(_clamp_hb(p0 + (span_m * i / n_pts) * v))

            sk.phase = "sweep"
            sk.extra = {
                "side": side,
                "R0": R0,
                "R_sweep": R_sweep,
                "waypoints": waypoints,
                "sweep_axis_vec": (
                    {
                        "-y": np.array([0.0, -1.0, 0.0]),
                        "+y": np.array([0.0, 1.0, 0.0]),
                        "-x": np.array([-1.0, 0.0, 0.0]),
                        "+x": np.array([1.0, 0.0, 0.0]),
                        "-z": np.array([0.0, 0.0, -1.0]),
                        "+z": np.array([0.0, 0.0, 1.0]),
                    }.get(axis, np.array([0.0, -1.0, 0.0]))
                ),
                "confirm": confirm,
                "stop_on_tactile": bool(args.get("stop_on_tactile", True)),
                "auto_grasp": auto_grasp,
                "cap": cap,
                "lift_m": lift_m,
                "hit_frames": 0,
            }

        elif name == "compliant_twist_or_insert":
            side = "left" if args.get("arm") == "left" else "right"
            dyaw = float(np.clip(args.get("delta_yaw_deg", 0.0), -120.0, 120.0))
            dz_m = float(np.clip(args.get("dz_m", 0.0), -0.10, 0.10))
            spiral_r = float(np.clip(args.get("spiral_radius_m", 0.0), 0.0, 0.025))
            dur = float(np.clip(args.get("duration_s", 2.0), 0.4, 6.0))
            cap = int(np.clip(args.get("target_tactile_cap", 12), 4, 24))
            self.hand_reg[side].target_tactile_cap = cap
            self.hand_reg[side].active_force_hold = True

            p0, R0 = self.kin.fk(side, self.q_last_cmd)
            sk.phase = "run"
            sk.extra = {
                "side": side,
                "p0": p0,
                "R0": R0,
                "dyaw": dyaw,
                "dz_m": dz_m,
                "spiral_r": spiral_r,
                "total_steps": max(12, int(round(dur * 30.0))),
                "stop_on_contact_loss": bool(args.get("stop_on_contact_loss", True)),
                "had_contact": int(state[f"{side}_tactile"]["max"]) >= 2,
                "lost_frames": 0,
            }

        elif name == "bimanual_transfer":
            acting: ArmSide = "left" if args.get("acting_arm") == "left" else "right"
            holding: ArmSide = _other(acting)
            rel = np.clip(
                np.asarray(args.get("relative_to_other_hand_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)[:3],
                -0.25,
                0.25,
            )
            other_gc = np.asarray(state[f"{holding}_grasp_xyz"], dtype=np.float64)
            target_gc = _clamp_grasp_xyz(other_gc + rel)

            approach = str(args.get("approach", "side_inward"))
            yaw_deg = float(args.get("yaw_deg", 0.0))
            grasp_after = str(args.get("grasp_after_mode", "none"))
            cap = int(np.clip(args.get("target_tactile_cap", 10), 4, 22))
            release_other = bool(args.get("release_other_after", False))

            R_tgt, app_vec = build_approach_rotation(acting, approach, yaw_deg=yaw_deg)  # type: ignore[arg-type]
            gm = grasp_after if grasp_after in ("pinch", "power", "gentle_cage") else self.active_grasp_mode[acting]
            hb_tgt = _clamp_hb(hand_base_for_grasp_target(acting, target_gc, R_tgt, gm))
            hb_pre = _clamp_hb(hb_tgt - 0.07 * app_vec)
            p0, R0 = self.kin.fk(acting, self.q_last_cmd)

            if grasp_after != "none":
                self.active_grasp_mode[acting] = gm
                pre_p = "open" if approach in ("side_inward", "front") else ("pre_pinch" if gm == "pinch" else "pre_cage")
                self.hand_reg[acting].configure(
                    mode=pre_p,
                    target_tactile_cap=cap,
                    active_force_hold=False,
                )

            dist_pre = float(np.linalg.norm(hb_pre - p0))
            steps_pre = max(12, min(75, int(math.ceil(dist_pre / 0.09 * 30.0))))
            steps_app = max(12, min(60, int(math.ceil(0.07 / 0.045 * 30.0))))

            sk.phase = "transit_pre"
            sk.extra = {
                "acting": acting,
                "holding": holding,
                "target_gc": target_gc,
                "p0": p0,
                "R0": R0,
                "hb_pre": hb_pre,
                "hb_tgt": hb_tgt,
                "R_tgt": R_tgt,
                "steps_pre": steps_pre,
                "steps_app": steps_app,
                "grasp_after": grasp_after,
                "cap": cap,
                "release_other": release_other,
                "overlap_frames": 0,
            }

        elif name == "hold_and_observe":
            dur = float(np.clip(args.get("duration_s", 2.0), 0.2, 25.0))
            if bool(args.get("slip_reflex", False)):
                for s in ("left", "right"):
                    if self.hand_reg[s].active_force_hold:  # type: ignore[index]
                        self.hand_reg[s].slip_reflex = True  # type: ignore[index]
            sk.phase = "hold"
            sk.extra = {
                "max_steps": max(6, int(round(dur * 30.0))),
                "stop_on_contact_loss": bool(args.get("stop_on_contact_loss", False)),
                "had_l": int(state["left_tactile"]["max"]) >= 2,
                "had_r": int(state["right_tactile"]["max"]) >= 2,
                "lost_frames": 0,
            }
        else:
            return {"skill": name, "status": f"unknown_skill:{name}"}

        self.active_skill = sk
        return None

    def _finish(self, status: str, state: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        sk = self.active_skill
        assert sk is not None
        rec: dict[str, Any] = {
            "skill": sk.name,
            "status": status,
            "steps_run": sk.steps_elapsed,
            "time_s": state["time_s"],
            "left_grasp_xyz": state["left_grasp_xyz"],
            "right_grasp_xyz": state["right_grasp_xyz"],
            "left_tac_max": state["left_tactile"]["max"],
            "right_tac_max": state["right_tactile"]["max"],
            "left_finger_max": state["left_tactile"]["finger_max"],
            "right_finger_max": state["right_tactile"]["finger_max"],
        }
        if extra:
            rec.update(extra)
        self.active_skill = None
        return rec

    def step(self, state: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Advance active skill by one 30 Hz step; returns (q_cmd_26, receipt_if_finished)."""
        assert self.q_last_cmd is not None
        q_cmd = self.q_last_cmd.copy()
        # Default: hold both arms steady unless active skill moves one
        q_cmd[LEFT_ARM_SLICE] = self.q_hold_arm["left"]
        q_cmd[RIGHT_ARM_SLICE] = self.q_hold_arm["right"]

        sk = self.active_skill
        if sk is None:
            self._step_hands(state, q_cmd)
            self.q_last_cmd = q_cmd.copy()
            return q_cmd, None

        sk.steps_elapsed += 1
        sk.phase_step += 1
        ex = sk.extra
        receipt: dict[str, Any] | None = None

        if sk.name == "grasp_at_pixel":
            side: ArmSide = ex["side"]
            tac_max = int(state[f"{side}_tactile"]["max"])

            if sk.phase == "lift_clear":
                a = min(1.0, sk.phase_step / max(1, ex["steps_lift_clr"]))
                p_des = (1.0 - a) * ex["p0"] + a * ex["hb_lift"]
                self._step_arm_toward(q_cmd, side, p_des, ex["R0"], max_joint_rad_step=0.05)
                if sk.phase_step >= ex["steps_lift_clr"]:
                    sk.phase = "transit_xy" if ex["steps_xy"] > 0 else "descend_pre"
                    sk.phase_step = 0
                    ex["p_xy0"], ex["R_xy0"] = self.kin.fk(side, q_cmd)

            elif sk.phase == "transit_xy":
                p_start = ex.get("p_xy0", ex["p0"])
                R_start = ex.get("R_xy0", ex["R0"])
                a = min(1.0, sk.phase_step / max(1, ex["steps_xy"]))
                p_des = (1.0 - a) * p_start + a * ex["hb_over"]
                R_des = _slerp_rot(R_start, ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.065)
                p_now, R_now = self.kin.fk(side, q_cmd)
                pos_err = float(np.linalg.norm(p_now - ex["hb_over"]))
                rot_err = float(Rotation.from_matrix(R_now.T @ ex["R_tgt"]).magnitude())
                if (sk.phase_step >= ex["steps_xy"] and pos_err < 0.015 and rot_err < 0.08) or sk.phase_step >= ex["steps_xy"] + 65:
                    sk.phase = "descend_pre"
                    sk.phase_step = 0
                    ex["p_d0"], ex["R_d0"] = p_now, R_now

            elif sk.phase == "descend_pre":
                p_start = ex.get("p_d0", ex["p0"])
                R_start = ex.get("R_d0", ex["R0"])
                a = min(1.0, sk.phase_step / max(1, ex["steps_desc"]))
                p_des = (1.0 - a) * p_start + a * ex["hb_pre"]
                R_des = _slerp_rot(R_start, ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.04)
                p_now, R_now = self.kin.fk(side, q_cmd)
                pos_err = float(np.linalg.norm(p_now - ex["hb_pre"]))
                rot_err = float(Rotation.from_matrix(R_now.T @ ex["R_tgt"]).magnitude())
                if (sk.phase_step >= ex["steps_desc"] and pos_err < 0.012 and rot_err < 0.08) or sk.phase_step >= ex["steps_desc"] + 25 or tac_max >= 3:
                    sk.phase = "approach"
                    sk.phase_step = 0
                    ex["p_app0"], ex["R_app0"] = p_now, R_now

            elif sk.phase == "approach":
                a = min(1.0, sk.phase_step / max(1, ex["steps_app"]))
                p_des = (1.0 - a) * ex["p_app0"] + a * ex["hb_target"]
                R_des = _slerp_rot(ex["R_app0"], ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.025)
                # For side/front grasps, ignore tiny 1-taxel fingertip grazes early in approach so the
                # grasp cavity slides all the way to center around the cylinder instead of stopping 4cm short!
                if ex["approach"] in ("side_inward", "front"):
                    early_stop = bool(a >= 0.85 and tac_max >= 6)
                else:
                    early_stop = bool(tac_max >= 2)
                if sk.phase_step >= ex["steps_app"] or early_stop:
                    ex["approach_stopped_early"] = early_stop
                    sk.phase = "close_tactile"
                    sk.phase_step = 0
                    self.hand_reg[side].configure(
                        mode=ex["grasp_mode"],
                        target_tactile_cap=ex["cap"],
                        slip_reflex=ex["slip"],
                        active_force_hold=True,
                    )

            elif sk.phase == "close_tactile":
                hinfo = self._step_hands(state, q_cmd)[side]
                secured = bool(hinfo["grasp_secured"])
                max_close_steps = 92 if ex["cap"] <= 8 else 70
                if (secured and sk.phase_step >= 12) or sk.phase_step >= max_close_steps:
                    any_contact = bool(tac_max >= 2)
                    thumb_hit = bool(hinfo["thumb_hit"])
                    opposing_hits = int(hinfo["opposing_hits"])
                    # Prevent skewering soft/deformable objects on one finger; allow full 3+ finger palm wrap on side cylinder grasps
                    palm_wrap = bool(ex["approach"] in ("side_inward", "front") and opposing_hits >= 3)
                    valid_lift = bool(secured or palm_wrap or (ex["cap"] > 8 and any_contact))
                    if ex["lift_m"] > 0.005 and valid_lift:
                        sk.phase = "lift"
                        sk.phase_step = 0
                        p_l0, R_l0 = self.kin.fk(side, q_cmd)
                        ex["p_l0"] = p_l0
                        ex["R_l0"] = R_l0
                        ex["p_l1"] = _clamp_hb(p_l0 + np.array([0.0, 0.0, ex["lift_m"]]))
                        lift_speed = 0.035 if ex["cap"] <= 8 else 0.06
                        ex["steps_lift"] = max(14, int(math.ceil(ex["lift_m"] / lift_speed * 30.0)))
                    else:
                        if any_contact and not valid_lift:
                            # Release single-sided poke gently so fingers never impale soft mesh!
                            self.hand_reg[side].configure(mode="open", active_force_hold=False)
                            st = "GRASP_NO_OPPOSITION"
                        else:
                            st = "GRASP_SECURED" if secured else ("GRASP_PARTIAL_CONTACT" if any_contact else "GRASP_EMPTY")
                        receipt = self._finish(
                            st,
                            state,
                            {
                                **ex["pinfo"],
                                "arm": side,
                                "thumb_hit": thumb_hit,
                                "opposing_hits": opposing_hits,
                                "grasp_secured": secured,
                                "approach_stopped_early": ex["approach_stopped_early"],
                                "slip_events": self.hand_reg[side].slip_events_count,
                            },
                        )
                self.q_last_cmd = q_cmd.copy()
                return q_cmd, receipt

            elif sk.phase == "lift":
                a = min(1.0, sk.phase_step / max(1, ex["steps_lift"]))
                p_des = (1.0 - a) * ex["p_l0"] + a * ex["p_l1"]
                self._step_arm_toward(q_cmd, side, p_des, ex["R_l0"], max_joint_rad_step=0.03)
                hinfo = self._step_hands(state, q_cmd)[side]
                if sk.phase_step >= ex["steps_lift"]:
                    st = "GRASP_AND_LIFT_OK" if int(state[f"{side}_tactile"]["max"]) >= 2 else "CONTACT_LOST_ON_LIFT"
                    receipt = self._finish(
                        st,
                        state,
                        {
                            **ex["pinfo"],
                            "arm": side,
                            "grasp_secured": bool(hinfo["grasp_secured"]),
                            "slip_events": self.hand_reg[side].slip_events_count,
                        },
                    )
                self.q_last_cmd = q_cmd.copy()
                return q_cmd, receipt

            self._step_hands(state, q_cmd)

        elif sk.name == "move_grasp_to_3d":
            side = ex["side"]
            tac_max = int(state[f"{side}_tactile"]["max"])
            if sk.phase == "move_over":
                a = min(1.0, sk.phase_step / max(1, ex["steps_over"]))
                p_des = (1.0 - a) * ex["p0"] + a * ex["hb_over"]
                R_des = _slerp_rot(ex["R0"], ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.045)
                if sk.phase_step >= ex["steps_over"]:
                    sk.phase = "move"
                    sk.phase_step = 0
                    ex["p_m0"], ex["R_m0"] = self.kin.fk(side, q_cmd)
            elif sk.phase == "move":
                p_start = ex.get("p_m0", ex["p0"])
                R_start = ex.get("R_m0", ex["R0"])
                a = min(1.0, sk.phase_step / max(1, ex["total_steps"]))
                p_des = (1.0 - a) * p_start + a * ex["hb_tgt"]
                R_des = _slerp_rot(R_start, ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.032)
                if ex["stop_on_tactile"] and tac_max >= 2:
                    ex["tac_frames"] += 1
                else:
                    ex["tac_frames"] = 0

                if ex["stop_on_tactile"] and ex["tac_frames"] >= 2:
                    receipt = self._finish("TACTILE_CONTACT", state, {**ex["pinfo"], "arm": side})
                elif sk.phase_step >= ex["total_steps"]:
                    if ex["release_at_target"]:
                        sk.phase = "release"
                        sk.phase_step = 0
                        self.hand_reg[side].configure(mode="release", active_force_hold=False)
                        ex["p_rel0"], ex["R_rel0"] = self.kin.fk(side, q_cmd)
                    else:
                        receipt = self._finish("completed", state, {**ex["pinfo"], "arm": side})
            elif sk.phase == "release":
                if sk.phase_step >= 24:
                    # Gentle 10cm upward retract AFTER full 0.8s wide-open finger release!
                    a = min(1.0, (sk.phase_step - 24) / 20.0)
                    p_des = _clamp_hb(ex["p_rel0"] + np.array([0.0, 0.0, 0.10 * a]))
                    self._step_arm_toward(q_cmd, side, p_des, ex["R_rel0"], max_joint_rad_step=0.03)
                if sk.phase_step >= 44:
                    receipt = self._finish("placed_and_released", state, {**ex["pinfo"], "arm": side})
            self._step_hands(state, q_cmd)

        elif sk.name == "move_ee_delta":
            side = ex["side"]
            tac_max = int(state[f"{side}_tactile"]["max"])
            a = min(1.0, sk.phase_step / max(1, ex["total_steps"]))
            p_des = (1.0 - a) * ex["p0"] + a * ex["hb_tgt"]
            R_des = _slerp_rot(ex["R0"], ex["R_tgt"], a)
            self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.04)
            if ex["stop_on_tactile"] and tac_max >= 3:
                ex["tac_frames"] += 1
            else:
                ex["tac_frames"] = 0
            if ex["stop_on_tactile"] and ex["tac_frames"] >= 2:
                receipt = self._finish("TACTILE_CONTACT", state, {"arm": side})
            elif sk.phase_step >= ex["total_steps"]:
                receipt = self._finish("completed", state, {"arm": side})
            self._step_hands(state, q_cmd)

        elif sk.name == "execute_hand_control":
            side = ex["side"]
            hinfo = self._step_hands(state, q_cmd)[side]
            if ex["is_closing"] and bool(hinfo["grasp_secured"]) and sk.phase_step >= 12:
                receipt = self._finish("GRASP_SECURED", state, {"hand": side, "mode": ex["mode"], **hinfo})
            elif sk.phase_step >= ex["max_steps"]:
                st = "GRASP_SECURED" if (ex["is_closing"] and bool(hinfo["grasp_secured"])) else "completed"
                receipt = self._finish(st, state, {"hand": side, "mode": ex["mode"], **hinfo})

        elif sk.name == "tactile_search":
            side = ex["side"]
            tac_max = int(state[f"{side}_tactile"]["max"])
            if sk.phase == "sweep":
                idx = min(sk.phase_step - 1, len(ex["waypoints"]) - 1)
                a_rot = min(1.0, sk.phase_step / 12.0)
                R_des = _slerp_rot(ex["R0"], ex["R_sweep"], a_rot)
                self._step_arm_toward(q_cmd, side, ex["waypoints"][idx], R_des, max_joint_rad_step=0.03)
                if tac_max >= 2:
                    ex["hit_frames"] += 1
                else:
                    ex["hit_frames"] = 0
                if ex["stop_on_tactile"] and ex["hit_frames"] >= ex["confirm"]:
                    if ex["auto_grasp"] in ("gentle_cage", "pinch", "power"):
                        # Exact URDF-calibrated centering around the touched object!
                        # When volar fingertip pads touch a ~60mm object during sweep, object center sits
                        # at [+0.048, +-0.015, +0.167] in hand_base_link; pitching to 38-deg level-opposition
                        # with exact sphere cavity [+0.072, +-0.013, +0.126] centers BOTH thumb and 4 fingers
                        # symmetrically on opposite equators (verified to <= 2mm on O6 kinematics!).
                        sk.phase = "auto_center"
                        sk.phase_step = 0
                        p_c0, R_c0 = self.kin.fk(side, q_cmd)
                        fmax_now = state[f"{side}_tactile"]["finger_max"]
                        sign_y = 1.0 if side == "right" else -1.0
                        if fmax_now[0] >= 2 and max(fmax_now[1:]) < 2:
                            obj_in_hand = np.array([0.082, 0.055 * sign_y, 0.088], dtype=np.float64)
                        else:
                            obj_in_hand = np.array([0.048, 0.015 * sign_y, 0.167], dtype=np.float64)
                        p_obj_est = p_c0 + R_c0 @ obj_in_hand
                        R_c1, _ = build_approach_rotation(side, "top")
                        sphere_cavity = np.array([0.072, 0.013 * sign_y, 0.126], dtype=np.float64)
                        p_c1 = _clamp_hb(p_obj_est - R_c1 @ sphere_cavity)
                        ex["p_c0"] = p_c0
                        ex["R_c0"] = R_c0
                        ex["p_c1"] = p_c1
                        ex["R_c1"] = R_c1
                        # Contact is ALREADY confirmed, so pre-oppose thumb into wide pre_cage now!
                        self.hand_reg[side].configure(mode="pre_cage", target_tactile_cap=ex["cap"], active_force_hold=False)
                    else:
                        receipt = self._finish("TACTILE_CONTACT", state, {"arm": side, "confirm_frames": ex["hit_frames"]})
                elif sk.phase_step >= len(ex["waypoints"]):
                    receipt = self._finish("span_exhausted_no_contact", state, {"arm": side})
                self._step_hands(state, q_cmd)

            elif sk.phase == "auto_center":
                a = min(1.0, sk.phase_step / 24.0)
                p_des = (1.0 - a) * ex["p_c0"] + a * ex["p_c1"]
                R_des = _slerp_rot(ex["R_c0"], ex["R_c1"], a)
                self._step_arm_toward(q_cmd, side, p_des, R_des, max_joint_rad_step=0.025)
                self._step_hands(state, q_cmd)
                if sk.phase_step >= 24:
                    sk.phase = "auto_close"
                    sk.phase_step = 0
                    self.active_grasp_mode[side] = ex["auto_grasp"]
                    self.hand_reg[side].configure(
                        mode=ex["auto_grasp"],
                        target_tactile_cap=ex["cap"],
                        active_force_hold=True,
                    )

            elif sk.phase == "auto_close":
                hinfo = self._step_hands(state, q_cmd)[side]
                secured = bool(hinfo["grasp_secured"])
                max_close_steps = 92 if ex["cap"] <= 8 else 65
                if (secured and sk.phase_step >= 14) or sk.phase_step >= max_close_steps:
                    # STRICT opposition check (thumb_hit + >=1 opposing finger): NEVER lift a skewered ball!
                    if ex["lift_m"] > 0.005 and secured:
                        sk.phase = "auto_lift"
                        sk.phase_step = 0
                        ex["p_l0"], ex["R_l0"] = self.kin.fk(side, q_cmd)
                        lift_eff = max(ex["lift_m"], 0.19) if ex["lift_m"] >= 0.12 else ex["lift_m"]
                        ex["p_l1"] = _clamp_hb(ex["p_l0"] + np.array([0.0, 0.0, lift_eff]))
                        # Slow 0.035 m/s vertical lift clears bin rubber flaps smoothly without penetration!
                        ex["steps_lift"] = max(20, int(math.ceil(lift_eff / 0.035 * 30.0)))
                    elif not secured:
                        self.hand_reg[side].configure(mode="open", active_force_hold=False)
                        receipt = self._finish("GRASP_NO_OPPOSITION", state, {"arm": side, **hinfo})
                    else:
                        receipt = self._finish("TACTILE_SEARCH_GRASPED", state, {"arm": side, **hinfo})

            elif sk.phase == "auto_lift":
                a = min(1.0, sk.phase_step / max(1, ex["steps_lift"]))
                p_des = (1.0 - a) * ex["p_l0"] + a * ex["p_l1"]
                self._step_arm_toward(q_cmd, side, p_des, ex["R_l0"], max_joint_rad_step=0.022)
                hinfo = self._step_hands(state, q_cmd)[side]
                if sk.phase_step >= ex["steps_lift"]:
                    st = "TACTILE_SEARCH_AND_LIFT_OK" if bool(hinfo["thumb_hit"] and int(hinfo["opposing_hits"]) >= 1) else "CONTACT_LOST_ON_LIFT"
                    receipt = self._finish(st, state, {"arm": side, **hinfo})

        elif sk.name == "compliant_twist_or_insert":
            side = ex["side"]
            a = min(1.0, sk.phase_step / max(1, ex["total_steps"]))
            ang = ex["dyaw"] * a
            R_des = Rotation.from_euler("z", ang, degrees=True).as_matrix() @ ex["R0"]
            dp = np.array([0.0, 0.0, ex["dz_m"] * a], dtype=np.float64)
            if ex["spiral_r"] > 1e-4:
                r = ex["spiral_r"] * a
                th = 6.0 * math.pi * a
                dp[0] += r * math.cos(th)
                dp[1] += r * math.sin(th)
            self._step_arm_toward(q_cmd, side, ex["p0"] + dp, R_des, max_joint_rad_step=0.032)
            self._step_hands(state, q_cmd)
            tac_max = int(state[f"{side}_tactile"]["max"])
            if ex["stop_on_contact_loss"] and ex["had_contact"]:
                if tac_max == 0:
                    ex["lost_frames"] += 1
                else:
                    ex["lost_frames"] = 0
                if ex["lost_frames"] >= 6:
                    receipt = self._finish("CONTACT_LOST", state, {"arm": side, "progress_frac": round(a, 2)})
            if receipt is None and sk.phase_step >= ex["total_steps"]:
                receipt = self._finish("completed", state, {"arm": side, "delta_yaw_deg": ex["dyaw"], "dz_m": ex["dz_m"]})

        elif sk.name == "bimanual_transfer":
            acting: ArmSide = ex["acting"]
            holding: ArmSide = ex["holding"]
            if sk.phase == "transit_pre":
                a = min(1.0, sk.phase_step / max(1, ex["steps_pre"]))
                p_des = (1.0 - a) * ex["p0"] + a * ex["hb_pre"]
                R_des = _slerp_rot(ex["R0"], ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, acting, p_des, R_des, max_joint_rad_step=0.045)
                if sk.phase_step >= ex["steps_pre"]:
                    sk.phase = "approach"
                    sk.phase_step = 0
                    ex["p_a0"], ex["R_a0"] = self.kin.fk(acting, q_cmd)
                self._step_hands(state, q_cmd)

            elif sk.phase == "approach":
                a = min(1.0, sk.phase_step / max(1, ex["steps_app"]))
                p_des = (1.0 - a) * ex["p_a0"] + a * ex["hb_tgt"]
                R_des = _slerp_rot(ex["R_a0"], ex["R_tgt"], a)
                self._step_arm_toward(q_cmd, acting, p_des, R_des, max_joint_rad_step=0.03)
                if sk.phase_step >= ex["steps_app"]:
                    if ex["grasp_after"] != "none":
                        sk.phase = "close_receiver"
                        sk.phase_step = 0
                        self.hand_reg[acting].configure(
                            mode=ex["grasp_after"],
                            target_tactile_cap=ex["cap"],
                            active_force_hold=True,
                        )
                    else:
                        receipt = self._finish("aligned", state, {"acting_arm": acting, "holding_arm": holding})
                self._step_hands(state, q_cmd)

            elif sk.phase == "close_receiver":
                hinfo = self._step_hands(state, q_cmd)[acting]
                act_hit = int(state[f"{acting}_tactile"]["max"]) >= 2
                hold_hit = int(state[f"{holding}_tactile"]["max"]) >= 2
                if act_hit and hold_hit:
                    ex["overlap_frames"] += 1
                if ex["release_other"] and ex["overlap_frames"] >= 18:  # >= 0.6s clean dual-hand overlap!
                    sk.phase = "release_holder"
                    sk.phase_step = 0
                    self.hand_reg[holding].configure(mode="release", active_force_hold=False)
                elif sk.phase_step >= 54:
                    receipt = self._finish(
                        "RECEIVER_GRASPED" if act_hit else "RECEIVER_EMPTY",
                        state,
                        {"acting_arm": acting, "overlap_s": round(ex["overlap_frames"] / 30.0, 2), **hinfo},
                    )

            elif sk.phase == "release_holder":
                self._step_hands(state, q_cmd)
                if sk.phase_step >= 18:
                    receipt = self._finish(
                        "HANDOVER_COMPLETE",
                        state,
                        {"acting_arm": acting, "holding_arm": holding, "overlap_s": round(ex["overlap_frames"] / 30.0, 2)},
                    )

        elif sk.name == "hold_and_observe":
            self._step_hands(state, q_cmd)
            if ex["stop_on_contact_loss"]:
                lost_l = ex["had_l"] and int(state["left_tactile"]["max"]) == 0
                lost_r = ex["had_r"] and int(state["right_tactile"]["max"]) == 0
                if lost_l or lost_r:
                    ex["lost_frames"] += 1
                else:
                    ex["lost_frames"] = 0
                if ex["lost_frames"] >= 5:
                    receipt = self._finish("CONTACT_LOST", state)
            if receipt is None and sk.phase_step >= ex["max_steps"]:
                receipt = self._finish(
                    "completed",
                    state,
                    {
                        "left_slip_events": self.hand_reg["left"].slip_events_count,
                        "right_slip_events": self.hand_reg["right"].slip_events_count,
                    },
                )

        self.q_last_cmd = q_cmd.copy()
        return q_cmd, receipt
