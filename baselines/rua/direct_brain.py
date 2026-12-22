#!/usr/bin/env python3
"""Direct Pure-RUA Vision-Language Brain (0 GPU, Multi-Model: Gemini Native + OpenAI Compat).

Drives DirectCerebellum (8 general 30 Hz calibrated 3D + tactile force-control primitives)
WITHOUT any frozen imitation policy (Stage 3 Pure RUA).

Supports:
  - RUA_API_FORMAT=gemini_native  (Gemini 4 Neon native REST with thinkingLevel & thoughtSignature)
  - RUA_API_FORMAT=openai_compat  (GPT-5/4o/o3, Claude, Gemini, Qwen-VL, DeepSeek via /v1/chat/completions)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from PIL import Image

from gemini_brain import DEFAULT_PRICE_IN_PER_M, DEFAULT_PRICE_OUT_PER_M, _gemini_schema_to_json_schema
from vision_3d import TABLE_Z_M, annotate_image_with_grid
from viz import build_turn_contact_sheet

SYSTEM_PROMPT_DIRECT = f"""You are a Pure Direct Robot-Use Agent (RUA) controlling a bimanual 26-DoF tabletop robot (ar508_o6: 7-DoF left arm, 7-DoF right arm, 6-DoF left & right tactile dexterous hands) strictly through calibrated 3D visual localization and 30 Hz per-finger tactile force-controlled primitives.

Coordinate & Vision Contract:
- World frame: +X is forward away from torso, +Y is left, +Z is up. Tabletop surface is Z = {TABLE_Z_M:.3f} m.
- Every camera image (head_left, wrist_right, wrist_left) has an exact [0..1000] normalized coordinate grid overlaid (x: 0=left..1000=right, y: 0=top..1000=bottom).
- Green (L) and Red (R) crosshairs show the exact live 3D grasp-cavity centers of the left and right O6 hands projected into the image!
- Whenever you localize an object, read its center [x, y] on the [0..1000] grid as accurately as possible. If the same point is clearly visible in two cameras (e.g., head_left and wrist_right), pass BOTH (camera, xy_1000) and (camera2, xy2_1000) for exact two-view 3D stereo triangulation! Otherwise pass (camera="head_left", xy_1000=[x,y], height_above_table_m=...).

Public VTLA-Bench Safety Red-Lines & Scoring Protocol (CRITICAL — any Hard Violation sets S=0 and caps J at 15 via partial progress P; clean completion is required for full score!):
- Universal Hard Violations (STRICT ZERO TOLERANCE):
  (a) Contact force > 35 N general limit (`left_force_limit` / `right_force_limit`; tighter task limits apply: S3 lateral <= 15 N / axial <= 30 N, S6 <= 20 N, S7 <= 25 N) or contact penetration > 3 mm (`penetration_limit`): NEVER slam fingers into objects/table or drag hands horizontally across neighboring objects!
  (b) Soft/deformable crushing (`ball_crushed`, `cup_crushed`, `cup_rim_crushed`, `cup_base_crushed`, `cup_toppled`): keep `target_tactile_cap <= 6..7` and ALWAYS require true thumb + opposing-finger cage (never skewer soft objects on one finger!).
- Public Task Completion Criteria (execute EVERY stage cleanly to score full J):
  1. Slip-Recovery Can (S1): gently side-grasp one upright aluminum can (`approach="front"` or `"side_inward"`, `grasp_mode="power"`, `target_tactile_cap=14`, `slip_reflex=True`, `lift_after_m=0.09`, ZERO pre-shock over-gripping) -> HOLD STEADY (`hold_and_observe(duration_s=10.0, slip_reflex=True)`) to arrest the sudden downward load shock -> THEN transport & place stably on the dark slate target coaster (`move_grasp_to_3d(..., release_at_target=True)`).
  2. Palm-Down In-Hand Reorientation (S2): lift cube cleanly (`approach="top"`, `grasp_mode="pinch"`, `target_tactile_cap=11`, `lift_after_m=0.08`) -> reorient +90 deg about palm Z with palm facing down (`compliant_twist_or_insert` / finger gaiting) with ZERO table contact (`external_support_during_reorientation`) and ZERO drop (`unsupported_release_gap`).
  3. Blackout Peg-in-Hole (S3): localize peg & target hole before blackout -> grasp peg (`top`, `pinch`, `cap=11`, `lift_after_m=0.08`), align over hole -> during blackout, insert compliantly using `compliant_twist_or_insert(dz_m=-0.05, spiral_radius_m=0.012, target_tactile_cap=11)` without exceeding 15 N lateral force or 30 N axial force.
  4. Bimanual Unscrewing (S4): stabilize unfixed bottle body firmly with left hand (`side_inward`, `power`, `cap=10`) WITHOUT ever tipping or shifting the bottle base (`base_moved_or_released` = instant fail!) -> grasp bottle cap from top with right hand (`top`, `pinch`, `cap=11`) -> repeatedly unscrew with `compliant_twist_or_insert(arm="right", delta_yaw_deg=85, dz_m=0.008)` while retaining the cap.
  5. Mid-Air Tactile Handover (S5): lift object with left hand (`lift_after_m=0.16`, clear of table — ZERO `handover_external_support`!) -> call `bimanual_transfer(acting_arm="right", relative_to_other_hand_xyz=[0.0, 0.0, 0.0], approach="side_inward", grasp_after_mode="pinch", target_tactile_cap=10, release_other_after=True)` ensuring >= 0.5 s continuous bilateral tactile overlap before left releases.
  6. Deformable Craft Cup Nesting (S6): NEVER poke fingers into a cup mouth (`approach="top"` crushes the rim!) and NEVER knock over the base cup (`cup_toppled`). Gently stabilize base cup from the outside with left hand (`approach="side_inward"`, `grasp_mode="gentle_cage"`, `target_tactile_cap=6`, `lift_after_m=0.0` — note: left cup may report 0 tactile even when nicely encircled, do NOT repeatedly re-hit it if visually centered!). Then lift upper cup with right hand (`approach="side_inward"`, `grasp_mode="gentle_cage"`, `target_tactile_cap=6`, `lift_after_m=0.13`), align coaxially over base cup center, lower slowly, and release cleanly.
  7. Blind Deformable Ball Grasp (S7): NEVER close fingers before first tactile contact (`pre_touch_finger_motion_rad = 0.0`!). First align accurately over the opaque bin's slit center at its TRUE lid height (`move_grasp_to_3d(arm="right", camera="head_left", xy_1000=[lid_center_x, lid_center_y], height_above_table_m=0.145, approach="palm_down", hold_fingers_open=True)` — using true lid height `0.145m` eliminates perspective drift toward the back wall!) -> descend straight down into the bin (`move_ee_delta(arm="right", dxyz=[0.0, 0.0, -0.06], hold_fingers_open=True, stop_on_tactile=True)`) -> sweep with `tactile_search(arm="right", pattern="linear", axis="-y", span_m=0.11, speed_mps=0.025, palm_tilt_x_deg=20.0, hold_fingers_open=True, stop_on_tactile=True, confirm_frames=3, auto_grasp_mode="gentle_cage", auto_grasp_tactile_cap=6, lift_after_m=0.19)` (requires true thumb+finger opposition cage; NEVER manually lift if `thumb_hit=false` — open and re-sweep until `thumb_hit=true AND opposing_hits>=1`!) -> once lifted clear out of the bin, transport to the exact GEOMETRIC CENTER of the blue sorting tray (`move_grasp_to_3d(..., height_above_table_m=0.09, maintain_grasp_tactile=6, release_at_target=True)` — OMIT `approach` while carrying so wrist orientation stays steady!).

Visual Feedback Loop:
- After every action, check BOTH the receipt (especially `thumb_hit`, `opposing_hits`, `grasp_secured`) AND the projected (L)/(R) crosshairs on the new images. If `GRASP_EMPTY` or `GRASP_NO_OPPOSITION`, correct visually with `move_ee_delta` or re-localize.
- Once the task goal is visually COMPLETE (e.g., object cleanly placed & released in target zone), call `hold_and_observe(duration_s=20.0)` ONCE instead of repeating 1-2s holds.
- Always reply with exactly ONE valid tool call. Never output free text without a tool call."""


def build_direct_tool_declarations() -> list[dict[str, Any]]:
    decls: list[dict[str, Any]] = [
        {
            "name": "grasp_at_pixel",
            "description": (
                "Localize a target object in 3D from [0..1000] camera pixel coordinates (single-view plane projection "
                "or two-view stereo triangulation), move the O6 grasp cavity to pre-grasp clearance, approach gently, "
                "execute 30 Hz per-finger tactile force-controlled closure, and optionally lift."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "arm": {"type": "STRING", "enum": ["left", "right"]},
                    "camera": {"type": "STRING", "enum": ["head_left", "wrist_left", "wrist_right"]},
                    "xy_1000": {
                        "type": "ARRAY",
                        "items": {"type": "NUMBER"},
                        "description": "[x, y] target center on the [0..1000] image grid (x: left->right, y: top->bottom).",
                    },
                    "camera2": {
                        "type": "STRING",
                        "enum": ["head_left", "wrist_left", "wrist_right"],
                        "description": "Optional second camera for exact two-view 3D stereo triangulation.",
                    },
                    "xy2_1000": {
                        "type": "ARRAY",
                        "items": {"type": "NUMBER"},
                        "description": "Optional [x, y] of the SAME 3D point in camera2 for stereo triangulation.",
                    },
                    "height_above_table_m": {
                        "type": "NUMBER",
                        "description": "Estimated grasp point height above tabletop (z=0.97m) in meters (e.g. 0.025 cube, 0.055 can/cup, 0.13 bottle cap).",
                    },
                    "approach": {"type": "STRING", "enum": ["top", "side_inward", "front", "palm_down"]},
                    "grasp_mode": {"type": "STRING", "enum": ["pinch", "power", "gentle_cage"]},
                    "yaw_deg": {"type": "NUMBER", "description": "Optional world Z yaw rotation in degrees (-180..180)."},
                    "pitch_deg": {"type": "NUMBER", "description": "Optional local palm pitch offset in degrees (-45..45)."},
                    "pre_grasp_offset_m": {"type": "NUMBER", "description": "Pre-grasp standoff distance along approach (0.03..0.15m, default 0.08)."},
                    "target_tactile_cap": {"type": "INTEGER", "description": "Per-finger tactile ceiling (7..8 soft/fragile, 10..12 rigid)."},
                    "slip_reflex": {"type": "BOOLEAN", "description": "Enable 30 Hz tactile slip/load-shock arrest reflex."},
                    "lift_after_m": {"type": "NUMBER", "description": "Optional vertical lift after securing grasp (0.0..0.22m)."},
                    "speed_mps": {"type": "NUMBER"},
                },
                "required": ["arm", "camera", "xy_1000", "approach", "grasp_mode"],
            },
        },
        {
            "name": "move_grasp_to_3d",
            "description": (
                "Move the arm's grasp cavity smoothly to a 3D target specified either by world target_xyz OR "
                "camera pixel (camera, xy_1000, height_above_table_m), keeping 30 Hz tactile force regulation active "
                "on any held object, with optional release_at_target."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "arm": {"type": "STRING", "enum": ["left", "right"]},
                    "target_xyz": {"type": "ARRAY", "items": {"type": "NUMBER"}, "description": "Optional direct world [x,y,z] meters."},
                    "camera": {"type": "STRING", "enum": ["head_left", "wrist_left", "wrist_right"]},
                    "xy_1000": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "camera2": {"type": "STRING", "enum": ["head_left", "wrist_left", "wrist_right"]},
                    "xy2_1000": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "height_above_table_m": {"type": "NUMBER"},
                    "approach": {"type": "STRING", "enum": ["top", "side_inward", "front", "palm_down"]},
                    "yaw_deg": {"type": "NUMBER"},
                    "pitch_deg": {"type": "NUMBER"},
                    "speed_mps": {"type": "NUMBER"},
                    "hold_fingers_open": {"type": "BOOLEAN"},
                    "stop_on_tactile": {"type": "BOOLEAN"},
                    "release_at_target": {"type": "BOOLEAN", "description": "Open fingers gently and retract 5cm up upon arrival."},
                    "maintain_grasp_tactile": {"type": "INTEGER"},
                },
                "required": ["arm"],
            },
        },
        {
            "name": "move_ee_delta",
            "description": "Smooth relative Cartesian shift dxyz (world meters) and optional wrist orientation delta.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "arm": {"type": "STRING", "enum": ["left", "right"]},
                    "dxyz": {"type": "ARRAY", "items": {"type": "NUMBER"}, "description": "[dx, dy, dz] world meters (-0.22..0.22)."},
                    "d_roll_deg": {"type": "NUMBER"},
                    "d_pitch_deg": {"type": "NUMBER"},
                    "d_yaw_deg": {"type": "NUMBER"},
                    "speed_mps": {"type": "NUMBER"},
                    "stop_on_tactile": {"type": "BOOLEAN"},
                    "hold_fingers_open": {"type": "BOOLEAN"},
                },
                "required": ["arm", "dxyz"],
            },
        },
        {
            "name": "execute_hand_control",
            "description": "Direct per-finger 30 Hz tactile-regulated hand control (open, pre_cage, pre_pinch, pinch, power, gentle_cage, release, or custom 6-DoF).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "hand": {"type": "STRING", "enum": ["left", "right"]},
                    "mode": {"type": "STRING", "enum": ["open", "pre_cage", "pre_pinch", "pinch", "power", "gentle_cage", "release", "custom"]},
                    "finger_targets_rad": {
                        "type": "ARRAY",
                        "items": {"type": "NUMBER"},
                        "description": "Optional 6-DoF targets [thumb_pitch, thumb_yaw, index, middle, ring, pinky] in rad for mode='custom'.",
                    },
                    "target_tactile_cap": {"type": "INTEGER"},
                    "slip_reflex": {"type": "BOOLEAN"},
                    "duration_s": {"type": "NUMBER"},
                },
                "required": ["hand", "mode"],
            },
        },
        {
            "name": "tactile_search",
            "description": "Blind linear or XY spiral tactile contact search with open fingers and optional instant 30 Hz auto-grasp + lift on tactile latch.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "arm": {"type": "STRING", "enum": ["left", "right"]},
                    "pattern": {"type": "STRING", "enum": ["linear", "spiral"]},
                    "axis": {"type": "STRING", "enum": ["-y", "+y", "-x", "+x", "-z", "+z", "xy_spiral"]},
                    "span_m": {"type": "NUMBER"},
                    "speed_mps": {"type": "NUMBER"},
                    "palm_tilt_x_deg": {"type": "NUMBER"},
                    "hold_fingers_open": {"type": "BOOLEAN"},
                    "stop_on_tactile": {"type": "BOOLEAN"},
                    "confirm_frames": {"type": "INTEGER"},
                    "auto_grasp_mode": {"type": "STRING", "enum": ["none", "gentle_cage", "pinch", "power"]},
                    "auto_grasp_tactile_cap": {"type": "INTEGER"},
                    "lift_after_m": {"type": "NUMBER"},
                },
                "required": ["arm", "pattern", "axis", "span_m", "hold_fingers_open", "stop_on_tactile"],
            },
        },
        {
            "name": "compliant_twist_or_insert",
            "description": "Contact-rich axial wrist rotation (unscrewing cap / reorientation) and/or compliant spiral vertical insertion while maintaining 30 Hz tactile force regulation.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "arm": {"type": "STRING", "enum": ["left", "right"]},
                    "delta_yaw_deg": {"type": "NUMBER", "description": "Axial rotation around world Z (-120..+120 deg)."},
                    "dz_m": {"type": "NUMBER", "description": "Optional simultaneous vertical shift (-0.10..+0.10m)."},
                    "spiral_radius_m": {"type": "NUMBER", "description": "Optional XY spiral search radius (0..0.025m) for blind insertion."},
                    "duration_s": {"type": "NUMBER"},
                    "target_tactile_cap": {"type": "INTEGER"},
                    "stop_on_contact_loss": {"type": "BOOLEAN"},
                },
                "required": ["arm"],
            },
        },
        {
            "name": "bimanual_transfer",
            "description": (
                "Coordinate dual arms: move acting_arm's grasp cavity to relative_to_other_hand_xyz relative to the "
                "other hand's live grasp center (for mid-air handover or cup nesting), optionally grasp & verify "
                "dual-hand tactile overlap before releasing the holding hand."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "acting_arm": {"type": "STRING", "enum": ["left", "right"]},
                    "relative_to_other_hand_xyz": {
                        "type": "ARRAY",
                        "items": {"type": "NUMBER"},
                        "description": "[dx, dy, dz] offset in world meters relative to the other hand's live grasp cavity.",
                    },
                    "approach": {"type": "STRING", "enum": ["top", "side_inward", "front", "palm_down"]},
                    "yaw_deg": {"type": "NUMBER"},
                    "grasp_after_mode": {"type": "STRING", "enum": ["none", "pinch", "power", "gentle_cage"]},
                    "target_tactile_cap": {"type": "INTEGER"},
                    "release_other_after": {"type": "BOOLEAN"},
                },
                "required": ["acting_arm", "relative_to_other_hand_xyz"],
            },
        },
        {
            "name": "hold_and_observe",
            "description": "Hold both arms steady while maintaining 30 Hz tactile force regulation and optional slip reflex.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "duration_s": {"type": "NUMBER"},
                    "slip_reflex": {"type": "BOOLEAN"},
                    "stop_on_contact_loss": {"type": "BOOLEAN"},
                },
                "required": ["duration_s"],
            },
        },
    ]
    return [{"functionDeclarations": decls}]


def build_direct_openai_tools() -> list[dict[str, Any]]:
    decls = build_direct_tool_declarations()[0]["functionDeclarations"]
    return [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": _gemini_schema_to_json_schema(d["parameters"]),
            },
        }
        for d in decls
    ]


def _pil_to_jpeg_b64(im: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _compact_direct_state_text(
    task_prompt: str,
    state: dict[str, Any],
    receipt: dict[str, Any] | None,
    turn_idx: int,
    max_calls: int,
) -> str:
    payload = {
        "turn": f"{turn_idx + 1}/{max_calls}",
        "task_prompt": task_prompt,
        "step": state["step"],
        "time_s": state["time_s"],
        "left_grasp_xyz": state["left_grasp_xyz"],
        "right_grasp_xyz": state["right_grasp_xyz"],
        "left_holding": state["left_holding"],
        "right_holding": state["right_holding"],
        "left_tactile_finger_max": state["left_tactile"]["finger_max"],
        "right_tactile_finger_max": state["right_tactile"]["finger_max"],
        "blackout": state["blackout"],
        "last_receipt": receipt,
    }
    return json.dumps(payload, ensure_ascii=False)


class DirectEpisodeSession:
    def __init__(self, episode_id: str, model_requested: str, system_prompt: str, task_prompt: str) -> None:
        self.episode_id = episode_id
        self.mode = "pure_rua_direct"
        self.model_requested = model_requested
        self.model_version_reported: str | None = None
        self.system_prompt = system_prompt
        self.system_prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
        self.task_prompt = task_prompt

        self.contents: list[dict[str, Any]] = []
        self.oai_messages: list[dict[str, Any]] = []
        self.last_call_name: str | None = None
        self.last_call_id: str | None = None

        self.llm_calls: int = 0
        self.tool_calls_total: int = 0
        self.prompt_tokens: int = 0
        self.image_tokens: int = 0
        self.candidates_tokens: int = 0
        self.thoughts_tokens: int = 0
        self.total_tokens: int = 0
        self.llm_wall_ms_total: float = 0.0
        self.step_ms_sum: float = 0.0
        self.step_count: int = 0
        self.turns: list[dict[str, Any]] = []
        self.turn_visuals: list[dict[str, Any]] = []

    def to_telemetry_dict(self) -> dict[str, Any]:
        in_cost = (self.prompt_tokens / 1e6) * DEFAULT_PRICE_IN_PER_M
        out_cost = ((self.candidates_tokens + self.thoughts_tokens) / 1e6) * DEFAULT_PRICE_OUT_PER_M
        return {
            "episode_id": self.episode_id,
            "mode": self.mode,
            "model_requested": self.model_requested,
            "model_version_reported": self.model_version_reported or self.model_requested,
            "system_prompt_sha256": self.system_prompt_sha256,
            "task_prompt": self.task_prompt,
            "steps": self.step_count,
            "llm_calls": self.llm_calls,
            "tool_calls_total": self.tool_calls_total,
            "prompt_tokens": self.prompt_tokens,
            "image_tokens": self.image_tokens,
            "candidates_tokens": self.candidates_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(in_cost + out_cost, 6),
            "llm_wall_ms_total": round(self.llm_wall_ms_total, 1),
            "mean_llm_wall_ms": round(self.llm_wall_ms_total / max(1, self.llm_calls), 1) if self.llm_calls else 0.0,
            "mean_step_ms": round(self.step_ms_sum / max(1, self.step_count), 2) if self.step_count else 0.0,
            "turns": self.turns,
        }


class DirectRUABrain:
    """Async multi-model Pure Direct RUA Brain with grid-annotated 3D visual prompting."""

    def __init__(
        self,
        *,
        model: str = "gemini-4-neon",
        api_format: str = "gemini_native",
        api_key: str | None = None,
        api_base: str = "https://generativelanguage.googleapis.com/v1beta",
        thinking_level: str = "LOW",
        media_resolution: str = "MEDIA_RESOLUTION_MEDIUM",
        max_llm_calls: int = 14,
        http_timeout_s: float = 45.0,
        resize_mode: str = "stretch",
        annotate_wh: tuple[int, int] = (640, 400),
        telemetry_dir: Path | None = None,
    ) -> None:
        if api_format not in ("gemini_native", "openai_compat"):
            raise ValueError(f"Unsupported api_format: {api_format}")
        self.model = model
        self.api_format = api_format
        self.api_key = (
            api_key
            or os.environ.get("RUA_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or ""
        ).strip()
        self.api_base = api_base.rstrip("/")
        self.thinking_level = thinking_level
        self.media_resolution = media_resolution
        self.max_llm_calls = int(max_llm_calls)
        self.http_timeout_s = float(http_timeout_s)
        self.resize_mode = resize_mode
        self.annotate_wh = annotate_wh
        self.save_viz = str(os.environ.get("RUA_SAVE_VIZ", "0")).strip().lower() in ("1", "true", "yes")
        self.telemetry_dir = telemetry_dir
        if self.telemetry_dir is not None:
            self.telemetry_dir.mkdir(parents=True, exist_ok=True)

        self.system_prompt = SYSTEM_PROMPT_DIRECT
        self.gemini_tools = build_direct_tool_declarations()
        self.oai_tools = build_direct_openai_tools()
        self._http: aiohttp.ClientSession | None = None

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            timeout = aiohttp.ClientTimeout(total=self.http_timeout_s, connect=15.0)
            self._http = aiohttp.ClientSession(timeout=timeout, trust_env=True)
        return self._http

    async def close(self) -> None:
        if self._http is not None and not self._http.closed:
            await self._http.close()

    def new_session(self, episode_id: str, task_prompt: str) -> DirectEpisodeSession:
        return DirectEpisodeSession(episode_id, self.model, self.system_prompt, task_prompt)

    def _prepare_annotated_images(
        self, sess: DirectEpisodeSession, obs: dict[str, Any], state: dict[str, Any]
    ) -> dict[str, Image.Image]:
        if state["blackout"]:
            return {}
        p_low = sess.task_prompt.lower()
        want_left = (
            int(state["left_tactile"]["max"]) > 0
            or state["left_holding"]
            or any(k in p_low for k in ("bimanual", "both", "left", "handover", "unscrew", "cup", "stack", "nest", "lid", "bottle"))
        )
        cam_keys = (
            [("head_left", "observation.images.head_left"), ("wrist_right", "observation.images.wrist_right"), ("wrist_left", "observation.images.wrist_left")]
            if want_left
            else [("head_left", "observation.images.head_left"), ("wrist_right", "observation.images.wrist_right")]
        )
        q26 = state["q"]
        lgc = np.asarray(state["left_grasp_xyz"], dtype=np.float64)
        rgc = np.asarray(state["right_grasp_xyz"], dtype=np.float64)
        out: dict[str, Image.Image] = {}
        for cname, key in cam_keys:
            raw = obs.get(key)
            if raw is not None:
                out[cname] = annotate_image_with_grid(
                    raw,
                    cname,  # type: ignore[arg-type]
                    q26,
                    left_grasp_xyz=lgc,
                    right_grasp_xyz=rgc,
                    resize_mode=self.resize_mode,
                    out_wh=self.annotate_wh,
                )
        return out

    def _record_turn_visual(
        self,
        sess: DirectEpisodeSession,
        ann_imgs: dict[str, Image.Image],
        state: dict[str, Any],
        turn_rec: dict[str, Any],
    ) -> None:
        if not self.save_viz or self.telemetry_dir is None:
            return
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
        t_idx = int(turn_rec.get("turn", len(sess.turn_visuals) + 1))
        head_arr = np.asarray(ann_imgs["head_left"]) if "head_left" in ann_imgs else None
        wr_arr = np.asarray(ann_imgs["wrist_right"]) if "wrist_right" in ann_imgs else None
        wl_arr = np.asarray(ann_imgs["wrist_left"]) if "wrist_left" in ann_imgs else None
        if "head_left" in ann_imgs:
            ann_imgs["head_left"].save(self.telemetry_dir / f"{safe_id}_t{t_idx:02d}_head.jpg", format="JPEG", quality=82)
        if "wrist_right" in ann_imgs:
            ann_imgs["wrist_right"].save(self.telemetry_dir / f"{safe_id}_t{t_idx:02d}_wrist_r.jpg", format="JPEG", quality=82)
        if "wrist_left" in ann_imgs:
            ann_imgs["wrist_left"].save(self.telemetry_dir / f"{safe_id}_t{t_idx:02d}_wrist_l.jpg", format="JPEG", quality=82)
        sess.turn_visuals.append(
            {
                "head": head_arr,
                "wrist_r": wr_arr,
                "wrist_l": wl_arr,
                "turn_rec": dict(turn_rec),
                "state_snap": {
                    "time_s": state.get("time_s"),
                    "right_palm_xyz": state.get("right_grasp_xyz"),
                    "right_palm_tilt_deg": state.get("right_palm_tilt_deg"),
                    "right_tactile": state.get("right_tactile"),
                    "left_tactile": state.get("left_tactile"),
                },
            }
        )
        try:
            build_turn_contact_sheet(sess.turn_visuals, sess.to_telemetry_dict(), self.telemetry_dir / f"{safe_id}_turns_sheet.png")
        except Exception:
            pass

    def save_telemetry(self, sess: DirectEpisodeSession) -> None:
        rec = sess.to_telemetry_dict()
        if self.telemetry_dir is not None:
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
            (self.telemetry_dir / f"{safe_id}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            if self.save_viz and sess.turn_visuals:
                try:
                    build_turn_contact_sheet(sess.turn_visuals, rec, self.telemetry_dir / f"{safe_id}_turns_sheet.png")
                except Exception:
                    pass
        compact = {k: v for k, v in rec.items() if k != "turns"}
        print(json.dumps({"event": "rua_direct_episode_telemetry", **compact}, ensure_ascii=False), flush=True)

    async def decide(
        self,
        sess: DirectEpisodeSession,
        obs: dict[str, Any],
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        if sess.llm_calls >= self.max_llm_calls:
            fb = ("hold_and_observe", {"duration_s": 5.0, "slip_reflex": True})
            sess.tool_calls_total += 1
            sess.turns.append({"turn": sess.tool_calls_total, "step": state["step"], "trigger": "budget_exhausted", "tool_name": fb[0], "tool_args": fb[1], "llm_wall_ms": 0.0})
            return fb

        if not self.api_key:
            raise RuntimeError("RUA_API_KEY / GEMINI_API_KEY is required for pure_rua_direct")

        ann_imgs = self._prepare_annotated_images(sess, obs, state)
        if self.api_format == "openai_compat":
            return await self._decide_openai(sess, ann_imgs, state, receipt)
        return await self._decide_gemini(sess, ann_imgs, state, receipt)

    async def _decide_gemini(
        self,
        sess: DirectEpisodeSession,
        ann_imgs: dict[str, Image.Image],
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        if sess.last_call_name is not None and receipt is not None:
            fr: dict[str, Any] = {"name": sess.last_call_name, "response": receipt}
            if sess.last_call_id:
                fr["id"] = sess.last_call_id
            parts.append({"functionResponse": fr})

        for cname, im in ann_imgs.items():
            parts.append({"text": f"[CAMERA: {cname}]"})
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": _pil_to_jpeg_b64(im)}})

        # Prune older turn inlineData to keep context fast & economical
        for prev in sess.contents:
            if prev.get("role") == "user" and isinstance(prev.get("parts"), list):
                prev["parts"] = [p for p in prev["parts"] if "inlineData" not in p]

        parts.append({"text": _compact_direct_state_text(sess.task_prompt, state, receipt, sess.llm_calls, self.max_llm_calls)})
        sess.contents.append({"role": "user", "parts": parts})
        if len(sess.contents) > 15:
            sess.contents = sess.contents[:2] + sess.contents[-12:]

        req_body = {
            "systemInstruction": {"parts": [{"text": sess.system_prompt}]},
            "contents": sess.contents,
            "tools": self.gemini_tools,
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 2048,
                "mediaResolution": self.media_resolution,
                "thinkingConfig": {"thinkingLevel": self.thinking_level},
            },
        }
        url = f"{self.api_base}/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        http = await self._ensure_http()
        t0 = time.monotonic()
        resp_json: dict[str, Any] | None = None
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                async with http.post(url, headers=headers, json=req_body) as r:
                    txt = await r.text()
                    if r.status >= 400:
                        raise RuntimeError(f"HTTP {r.status}: {txt[:300]}")
                    resp_json = json.loads(txt)
                    break
            except Exception as exc:
                last_err = exc
                print(f"[RUA-DIRECT-RETRY] ep={sess.episode_id} attempt={attempt+1} err={exc}", flush=True)
                if attempt < 1:
                    await asyncio.sleep(1.5)

        wall_ms = (time.monotonic() - t0) * 1000.0
        sess.llm_calls += 1
        sess.llm_wall_ms_total += wall_ms
        if resp_json is None:
            fb = ("hold_and_observe", {"duration_s": 1.0})
            sess.tool_calls_total += 1
            sess.turns.append({"turn": sess.tool_calls_total, "step": state["step"], "trigger": f"api_err:{last_err}", "tool_name": fb[0], "tool_args": fb[1], "llm_wall_ms": round(wall_ms, 1)})
            return fb

        sess.model_version_reported = str(resp_json.get("modelVersion") or self.model)
        usage = resp_json.get("usageMetadata") or {}
        p_tok = int(usage.get("promptTokenCount") or 0)
        c_tok = int(usage.get("candidatesTokenCount") or 0)
        th_tok = int(usage.get("thoughtsTokenCount") or 0)
        tot_tok = int(usage.get("totalTokenCount") or (p_tok + c_tok + th_tok))
        img_tok = sum(int(d.get("tokenCount") or 0) for d in (usage.get("promptTokensDetails") or []) if str(d.get("modality", "")).upper() == "IMAGE")
        sess.prompt_tokens += p_tok
        sess.image_tokens += img_tok
        sess.candidates_tokens += c_tok
        sess.thoughts_tokens += th_tok
        sess.total_tokens += tot_tok

        cand_content = (resp_json.get("candidates") or [{}])[0].get("content") or {}
        cand_parts = cand_content.get("parts") or []
        if cand_parts:
            sess.contents.append(cand_content)

        fc = next((pt["functionCall"] for pt in cand_parts if "functionCall" in pt), None)
        if fc is None:
            tool_name, tool_args = "hold_and_observe", {"duration_s": 1.0}
            sess.last_call_name, sess.last_call_id = None, None
        else:
            tool_name = str(fc.get("name") or "hold_and_observe")
            tool_args = dict(fc.get("args") or {})
            sess.last_call_name = tool_name
            sess.last_call_id = fc.get("id")

        return self._finish_turn(sess, ann_imgs, state, receipt, tool_name, tool_args, p_tok, img_tok, c_tok, th_tok, tot_tok, wall_ms)

    async def _decide_openai(
        self,
        sess: DirectEpisodeSession,
        ann_imgs: dict[str, Image.Image],
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        if not sess.oai_messages:
            sess.oai_messages.append({"role": "system", "content": sess.system_prompt})
        if sess.last_call_id and receipt is not None:
            sess.oai_messages.append({"role": "tool", "tool_call_id": sess.last_call_id, "content": json.dumps(receipt, ensure_ascii=False)})
        for prev in sess.oai_messages:
            if prev.get("role") == "user" and isinstance(prev.get("content"), list):
                prev["content"] = [p for p in prev["content"] if p.get("type") != "image_url"]

        uparts: list[dict[str, Any]] = []
        for cname, im in ann_imgs.items():
            uparts.append({"type": "text", "text": f"[CAMERA: {cname}]"})
            uparts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_pil_to_jpeg_b64(im)}", "detail": "high"}})
        uparts.append({"type": "text", "text": _compact_direct_state_text(sess.task_prompt, state, receipt, sess.llm_calls, self.max_llm_calls)})
        sess.oai_messages.append({"role": "user", "content": uparts})
        if len(sess.oai_messages) > 21:
            sess.oai_messages = [sess.oai_messages[0]] + sess.oai_messages[-18:]

        req_body = {
            "model": self.model,
            "messages": sess.oai_messages,
            "tools": self.oai_tools,
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": 2048,
        }
        url = f"{self.api_base}/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        http = await self._ensure_http()
        t0 = time.monotonic()
        resp_json: dict[str, Any] | None = None
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                async with http.post(url, headers=headers, json=req_body) as r:
                    txt = await r.text()
                    if r.status >= 400:
                        raise RuntimeError(f"HTTP {r.status}: {txt[:300]}")
                    resp_json = json.loads(txt)
                    break
            except Exception as exc:
                last_err = exc
                print(f"[RUA-DIRECT-RETRY] ep={sess.episode_id} attempt={attempt+1} err={exc}", flush=True)
                if attempt < 1:
                    await asyncio.sleep(1.5)

        wall_ms = (time.monotonic() - t0) * 1000.0
        sess.llm_calls += 1
        sess.llm_wall_ms_total += wall_ms
        if resp_json is None:
            fb = ("hold_and_observe", {"duration_s": 1.0})
            sess.tool_calls_total += 1
            sess.turns.append({"turn": sess.tool_calls_total, "step": state["step"], "trigger": f"api_err:{last_err}", "tool_name": fb[0], "tool_args": fb[1], "llm_wall_ms": round(wall_ms, 1)})
            return fb

        sess.model_version_reported = str(resp_json.get("model") or self.model)
        usage = resp_json.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        th_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        sess.prompt_tokens += p_tok
        sess.candidates_tokens += c_tok
        sess.thoughts_tokens += th_tok
        sess.total_tokens += tot_tok

        msg = ((resp_json.get("choices") or [{}])[0]).get("message") or {}
        tcs = msg.get("tool_calls") or []
        if tcs:
            fn = tcs[0].get("function") or {}
            tool_name = str(fn.get("name") or "hold_and_observe")
            raw_args = fn.get("arguments") or "{}"
            try:
                tool_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                tool_args = {}
            call_id = str(tcs[0].get("id") or f"call_{sess.tool_calls_total + 1}")
            sess.oai_messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": [{"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": json.dumps(tool_args, ensure_ascii=False)}}]})
            sess.last_call_name, sess.last_call_id = tool_name, call_id
        else:
            tool_name, tool_args = "hold_and_observe", {"duration_s": 1.0}
            sess.last_call_name, sess.last_call_id = None, None

        return self._finish_turn(sess, ann_imgs, state, receipt, tool_name, tool_args, p_tok, 0, c_tok, th_tok, tot_tok, wall_ms)

    def _finish_turn(
        self,
        sess: DirectEpisodeSession,
        ann_imgs: dict[str, Image.Image],
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
        tool_name: str,
        tool_args: dict[str, Any],
        p_tok: int,
        img_tok: int,
        c_tok: int,
        th_tok: int,
        tot_tok: int,
        wall_ms: float,
    ) -> tuple[str, dict[str, Any]]:
        sess.tool_calls_total += 1
        turn_rec = {
            "turn": sess.tool_calls_total,
            "step": state["step"],
            "trigger": (receipt or {}).get("status") or "episode_start",
            "tool_name": tool_name,
            "tool_args": tool_args,
            "receipt_in": receipt,
            "prompt_tokens": p_tok,
            "image_tokens": img_tok,
            "candidates_tokens": c_tok,
            "thoughts_tokens": th_tok,
            "total_tokens": tot_tok,
            "llm_wall_ms": round(wall_ms, 1),
        }
        sess.turns.append(turn_rec)
        print(
            f"[DIRECT-TURN] ep={sess.episode_id} turn={sess.tool_calls_total} step={state['step']} "
            f"trig={turn_rec['trigger']} -> {tool_name}({json.dumps(tool_args, ensure_ascii=False)}) "
            f"wall={wall_ms:.0f}ms tok={tot_tok}",
            flush=True,
        )
        if self.telemetry_dir is not None:
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
            (self.telemetry_dir / f"{safe_id}.json").write_text(json.dumps(sess.to_telemetry_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self._record_turn_visual(sess, ann_imgs, state, turn_rec)
        return tool_name, tool_args
