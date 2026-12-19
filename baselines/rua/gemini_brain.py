#!/usr/bin/env python3
"""Async Gemini 4 Neon RUA Brain + deterministic No-LLM ablation scheduler.

Implements the slow-loop (event-driven, ~0.2-1 Hz) Robot-Use Agent harness:
  - hybrid_rua:      Gemini 4 Neon + 6 task-agnostic skills (incl. frozen ACT-Touch)
  - pure_rua:        Gemini 4 Neon + 5 skills (frozen ACT-Touch disabled)
  - no_llm_ablation: Deterministic rule scheduler over the exact same 6 skills (0 LLM calls)

Logs structured benchmark audit telemetry per episode:
  model_version, system_prompt_sha256, tool_calls, prompt/image/candidates/thoughts/total tokens,
  estimated_cost_usd, llm_wall_ms, low_level_step_ms, and complete per-turn trace.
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

from viz import build_turn_contact_sheet

SYSTEM_PROMPT_HYBRID = """You are a Robot-Use Agent (RUA) supervising a bimanual 26-DoF tabletop robot (ar508_o6: 7-DoF left arm, 7-DoF right arm, 6-DoF left & right dexterous tactile hands) on contact-rich manipulation tasks.

Architecture:
- You are the low-frequency high-level planner (event-driven). A 30 Hz low-level cerebellum executes your chosen skill and interrupts you only when a skill finishes or a physical/tactile event occurs (ARM_STALL, TACTILE_CONTACT, TACTILE_LOST, BLACKOUT).
- You have access to a frozen visuotactile imitation policy (`run_frozen_policy`) PLUS general kinematics/tactile skills (`tactile_search`, `move_ee`, `adjust_grasp`, `wrist_rotate`, `hold_and_observe`).
- On `run_frozen_policy`, you can configure three general 30 Hz tactile safety guards:
  (a) `tactile_gate_hand`: locks fingers open until tactile contact latches (prevents premature finger closure before touching an occluded target).
  (b) `force_compliance_cap` (int, 0=off, 10..20=per-finger tactile count ceiling) & `slip_reflex` (bool): caps each finger's PD closing penetration error independently as its own tactile count rises (preventing >35 N force spikes, >3 mm penetration, pre-load overgrip, and fragile crushing), and when `slip_reflex=True` automatically boosts grip within safe force bounds upon sudden tactile load/slip transients.
  (c) `stop_on_empty_grasp` (bool): interrupts immediately with `EMPTY_GRASP(arm="left"|"right")` if either active hand closes its fingers on empty air (`tactile_max == 0`) instead of touching the target object.

General physical principles (task-agnostic):
1. Frozen imitation policies are strong at closed-loop trajectories ONCE BOTH/ACTIVE HANDS are in clean tactile contact, but have three systematic failure modes:
   (i) Premature finger closure / spatial stall on occluded or displaced targets;
   (ii) Closing a hand on empty air (`EMPTY_GRASP`) when an object is shifted by 2-5 cm (especially on bimanual or precision tasks);
   (iii) Stiff PD over-gripping / force spikes (>35 N) / penetration (>3 mm) on rigid or slip-sensitive objects.
2. Occluded / blind pre-touch tasks (when the task instructs NOT closing fingers before tactile contact):
   - Start with `run_frozen_policy(duration_s=10.0, tactile_gate_hand="right", force_compliance_cap=0, stop_on_stall=True, stop_on_contact=True)`.
   - If interrupted by `ARM_STALL` with `right_tactile_max == 0`: call `tactile_search(arm="right", pattern="linear", axis="-y", realign_to_approach=True, palm_tilt_x_deg=20.0, span_m=0.088, speed_mps=0.025, hold_fingers_open=True, stop_on_tactile=True, confirm_frames=3)`.
   - If a linear sweep exhausts span with no contact, shift slightly laterally (`move_ee` with `dxyz=[-0.012, 0.0, 0.02]`) and search again, or try `pattern="spiral"`.
   - Once `TACTILE_CONTACT` / `contact_latched` occurs, immediately delegate execution to `run_frozen_policy(duration_s=28.0, tactile_gate_hand="none", force_compliance_cap=0, stop_on_stall=False)` so the frozen policy smoothly grasps, lifts, and places the object.
3. Slip-recovery / gentle pre-load grasp tasks (when the task warns against pre-shock over-gripping or mentions arresting slip under load):
   - Start with `run_frozen_policy(duration_s=28.0, tactile_gate_hand="none", force_compliance_cap=12, slip_reflex=True, stop_on_stall=True, stop_on_contact_loss=True)`.
4. Bimanual soft/deformable cup stacking & general bimanual / rigid precision tasks (in-hand reorientation, blackout peg insertion, unscrewing, mid-air handover):
   - For deformable cup stacking: start with `run_frozen_policy(duration_s=25.0, tactile_gate_hand="none", force_compliance_cap=0, stop_on_empty_grasp=False, stop_on_stall=True, stop_on_contact_loss=False)`.
   - For rigid precision / bimanual tasks: start with `run_frozen_policy(duration_s=22.0, tactile_gate_hand="none", force_compliance_cap=12, stop_on_empty_grasp=True, stop_on_stall=True, stop_on_blackout=True if blackout/blind insertion is mentioned else False, stop_on_contact_loss=True)`.
5. Active `EMPTY_GRASP` & `ARM_STALL` Recovery (CRITICAL):
   - Note that `tactile_search` and `move_ee` on one arm automatically HOLD the other arm & hand rock-steady so you never drop an object already held in the other hand!
   - If interrupted by `EMPTY_GRASP(arm=...)` or `ARM_STALL(arm=...)` when that hand has `tactile_max == 0`: NEVER blindly repeat `run_frozen_policy(stop_on_stall=False)`! Instead, inspect `wrist_left` / `wrist_right` / `head_left` (robot +X is forward away from torso, +Y is left, +Z is up) and use `tactile_search(arm=..., hold_fingers_open=True, stop_on_tactile=True, confirm_frames=3)` or a small Cartesian `move_ee(arm=..., hold_fingers_open=True, stop_on_tactile=True)` toward the missed object until `TACTILE_CONTACT` fires, THEN immediately resume `run_frozen_policy` (with `stop_on_empty_grasp=False` once both/active hands have contact).
   - If `BLACKOUT` occurs during insertion, use small compliant `tactile_search(arm="right", pattern="spiral", span_m=0.025, speed_mps=0.015, hold_fingers_open=False, stop_on_tactile=True)` or small `move_ee` adjustments before re-engaging `run_frozen_policy`.
   - When using `move_ee` while already holding an object (`tactile_max > 0`), keep `hold_fingers_open=False` so you do not drop it.
6. Always reply with exactly ONE valid tool call. Never output free text without a tool call."""

SYSTEM_PROMPT_PURE = """You are a Pure Robot-Use Agent (RUA) controlling a bimanual 26-DoF tabletop robot (ar508_o6) directly via general kinematics and tactile skill primitives (NO imitation policy available).
Use camera views, FK palm coordinates (world Z table surface ~0.97 m), and per-finger tactile arrays to plan and execute safe, gentle, contact-aware manipulation steps. Always respect task constraints (e.g., never close fingers before contact on blind grasps, avoid crushing deformable objects by setting max_tactile_count <= 12).
Always respond with exactly ONE valid tool call."""

# Gemini 4 Neon illustrative standard API pricing (USD per 1M tokens) for transparent cost accounting;
# exact raw token counts are always logged separately in telemetry JSON.
DEFAULT_PRICE_IN_PER_M = float(os.environ.get("RUA_PRICE_IN_PER_M", "2.50"))
DEFAULT_PRICE_OUT_PER_M = float(os.environ.get("RUA_PRICE_OUT_PER_M", "15.00"))


def build_tool_declarations(include_frozen_policy: bool) -> list[dict[str, Any]]:
    decls: list[dict[str, Any]] = []
    if include_frozen_policy:
        decls.append(
            {
                "name": "run_frozen_policy",
                "description": (
                    "Execute the frozen visuotactile imitation policy (ACT-Touch) at 30 Hz for up to duration_s, "
                    "optionally guarding finger closure until tactile contact (tactile_gate_hand) and interrupting "
                    "on high-frequency events (stall, tactile contact, contact loss, blackout)."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "duration_s": {"type": "NUMBER", "description": "Max execution duration in seconds (1.0 to 35.0)."},
                        "tactile_gate_hand": {
                            "type": "STRING",
                            "enum": ["none", "right", "left", "both"],
                            "description": "Hold specified hand fingers open until tactile contact latches.",
                        },
                        "stop_on_stall": {"type": "BOOLEAN", "description": "Interrupt if right arm stalls without progress."},
                        "stop_on_contact": {"type": "BOOLEAN", "description": "Interrupt immediately when tactile contact latches."},
                        "stop_on_contact_loss": {"type": "BOOLEAN", "description": "Interrupt if contact drops completely after holding."},
                        "stop_on_blackout": {"type": "BOOLEAN", "description": "Interrupt if camera feeds go completely black."},
                        "tactile_confirm_frames": {"type": "INTEGER", "description": "Consecutive 30Hz tactile frames to latch (default 2)."},
                        "force_compliance_cap": {
                            "type": "INTEGER",
                            "description": (
                                "General 30Hz per-finger tactile impedance ceiling (0=off, 8..20=tactile count cap). "
                                "Prevents stiff PD finger drives from exceeding force/penetration/crush limits."
                            ),
                        },
                        "slip_reflex": {
                            "type": "BOOLEAN",
                            "description": (
                                "Enable 30Hz tactile disturbance/slip-arrest reflex (starts gently at force_compliance_cap, "
                                "then reinforces grip within safe bounds upon sudden tactile load/slip shift)."
                            ),
                        },
                        "stop_on_empty_grasp": {
                            "type": "BOOLEAN",
                            "description": (
                                "Interrupt with EMPTY_GRASP(arm) if an active hand closes its fingers on empty air "
                                "with zero tactile contact for >=0.35s."
                            ),
                        },
                    },
                    "required": ["duration_s", "tactile_gate_hand"],
                },
            }
        )

    decls.extend(
        [
            {
                "name": "tactile_search",
                "description": (
                    "Execute a slow, bounded Cartesian tactile contact search (linear sweep or XY spiral) using "
                    "kinematic IK with instant 30 Hz tactile stop and confirmation dwell."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "arm": {"type": "STRING", "enum": ["left", "right"]},
                        "pattern": {"type": "STRING", "enum": ["linear", "spiral"]},
                        "axis": {"type": "STRING", "enum": ["-y", "+y", "-x", "+x", "-z", "+z", "xy_spiral"]},
                        "span_m": {"type": "NUMBER", "description": "Search distance in meters (0.015 to 0.12)."},
                        "speed_mps": {"type": "NUMBER", "description": "Search speed in m/s (0.015 to 0.045; use 0.025 for gentle sweep)."},
                        "realign_to_approach": {
                            "type": "BOOLEAN",
                            "description": "If true, smoothly realign to the arm's observed approach height/corridor before sweeping.",
                        },
                        "palm_tilt_x_deg": {
                            "type": "NUMBER",
                            "description": "Optional palm pitch relative to palm-down in degrees (e.g., 20.0 for vertical open-finger sweep).",
                        },
                        "hold_fingers_open": {"type": "BOOLEAN", "description": "Keep fingers locked open during search."},
                        "stop_on_tactile": {"type": "BOOLEAN", "description": "Stop and dwell-confirm on tactile contact."},
                        "confirm_frames": {"type": "INTEGER", "description": "Consecutive 30Hz contact dwell frames (default 3 = 105ms)."},
                    },
                    "required": ["arm", "pattern", "axis", "span_m", "hold_fingers_open", "stop_on_tactile"],
                },
            },
            {
                "name": "move_ee",
                "description": "Move left or right palm smoothly by relative Cartesian delta dxyz (meters) and optional palm tilt/yaw (degrees).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "arm": {"type": "STRING", "enum": ["left", "right"]},
                        "dxyz": {
                            "type": "ARRAY",
                            "items": {"type": "NUMBER"},
                            "description": "Relative [dx, dy, dz] displacement in world meters (each clamped to [-0.20, 0.20]).",
                        },
                        "palm_tilt_x_deg": {"type": "NUMBER"},
                        "palm_tilt_y_deg": {"type": "NUMBER"},
                        "palm_yaw_z_deg": {"type": "NUMBER"},
                        "speed_mps": {"type": "NUMBER"},
                        "stop_on_tactile": {"type": "BOOLEAN"},
                        "hold_fingers_open": {"type": "BOOLEAN"},
                    },
                    "required": ["arm", "dxyz"],
                },
            },
            {
                "name": "adjust_grasp",
                "description": "Smoothly adjust left or right O6 dexterous hand fingers to a preset posture with optional tactile force cap.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "hand": {"type": "STRING", "enum": ["left", "right"]},
                        "preset": {"type": "STRING", "enum": ["open", "pre_cage", "gentle_grasp", "firm_grasp", "release"]},
                        "duration_s": {"type": "NUMBER"},
                        "max_tactile_count": {
                            "type": "INTEGER",
                            "description": "Optional soft tactile peak cap (1-30) to stop closing gently on deformable objects.",
                        },
                    },
                    "required": ["hand", "preset"],
                },
            },
            {
                "name": "wrist_rotate",
                "description": "Rotate left or right wrist smoothly by delta_yaw_deg (-90 to +90 deg) while monitoring tactile contact.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "arm": {"type": "STRING", "enum": ["left", "right"]},
                        "delta_yaw_deg": {"type": "NUMBER"},
                        "duration_s": {"type": "NUMBER"},
                        "stop_on_tactile_drop": {"type": "BOOLEAN"},
                    },
                    "required": ["arm", "delta_yaw_deg"],
                },
            },
            {
                "name": "hold_and_observe",
                "description": "Hold current robot joint configuration steady for duration_s and observe state/tactile feedback.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "duration_s": {"type": "NUMBER"},
                        "stop_on_contact": {"type": "BOOLEAN"},
                        "stop_on_contact_loss": {"type": "BOOLEAN"},
                    },
                    "required": ["duration_s"],
                },
            },
        ]
    )
    return [{"functionDeclarations": decls}]


def _gemini_schema_to_json_schema(schema: Any) -> Any:
    """Recursively lowercase Gemini OpenAPI type names (OBJECT -> object) for OpenAI tools."""
    if isinstance(schema, list):
        return [_gemini_schema_to_json_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.lower()
        else:
            out[k] = _gemini_schema_to_json_schema(v)
    return out


def build_openai_tools(include_frozen_policy: bool) -> list[dict[str, Any]]:
    decls = build_tool_declarations(include_frozen_policy)[0]["functionDeclarations"]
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


def _encode_jpeg_b64(img_hwc: np.ndarray, size: int = 384, quality: int = 75) -> str:
    im = Image.fromarray(np.asarray(img_hwc, dtype=np.uint8))
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _compact_obs_text(task_prompt: str, state: dict[str, Any], receipt: dict[str, Any] | None, turn_idx: int, max_calls: int) -> str:
    payload = {
        "turn": f"{turn_idx + 1}/{max_calls}",
        "task_prompt": task_prompt,
        "step": state["step"],
        "time_s": state["time_s"],
        "right_palm_xyz": state["right_palm_xyz"],
        "right_palm_tilt_deg": state["right_palm_tilt_deg"],
        "right_approach_xyz": state["right_approach_xyz"],
        "left_palm_xyz": state["left_palm_xyz"],
        "right_tactile": state["right_tactile"],
        "left_tactile": state["left_tactile"],
        "right_latched": state["right_latched"],
        "right_stalled": state["right_stalled"],
        "blackout": state["blackout"],
        "last_receipt": receipt,
    }
    return json.dumps(payload, ensure_ascii=False)


class EpisodeBrainSession:
    """Per-episode conversation history + structured benchmark audit telemetry."""

    def __init__(
        self,
        episode_id: str,
        mode: str,
        model_requested: str,
        system_prompt: str,
        task_prompt: str,
    ) -> None:
        self.episode_id = episode_id
        self.mode = mode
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
        self.no_llm_stage: int = 0

    def to_telemetry_dict(self) -> dict[str, Any]:
        in_cost = (self.prompt_tokens / 1e6) * DEFAULT_PRICE_IN_PER_M
        out_cost = ((self.candidates_tokens + self.thoughts_tokens) / 1e6) * DEFAULT_PRICE_OUT_PER_M
        return {
            "episode_id": self.episode_id,
            "mode": self.mode,
            "model_requested": self.model_requested,
            "model_version_reported": self.model_version_reported or ("none" if self.mode == "no_llm_ablation" else self.model_requested),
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


class RUABrain:
    """Async multi-mode RUA planner supporting Gemini 4 Neon and No-LLM ablation."""

    def __init__(
        self,
        *,
        mode: str = "hybrid_rua",
        model: str = "gemini-4-neon",
        api_format: str = "gemini_native",
        api_key: str | None = None,
        api_base: str = "https://generativelanguage.googleapis.com/v1beta",
        thinking_level: str = "LOW",
        media_resolution: str = "MEDIA_RESOLUTION_LOW",
        max_llm_calls: int = 10,
        http_timeout_s: float = 45.0,
        telemetry_dir: Path | None = None,
    ) -> None:
        if mode not in ("hybrid_rua", "pure_rua", "no_llm_ablation"):
            raise ValueError(f"Unsupported RUA mode: {mode}")
        if api_format not in ("gemini_native", "openai_compat"):
            raise ValueError(f"Unsupported api_format: {api_format}")
        self.mode = mode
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
        self.save_viz = str(os.environ.get("RUA_SAVE_VIZ", "0")).strip().lower() in ("1", "true", "yes")
        self.telemetry_dir = telemetry_dir
        if self.telemetry_dir is not None:
            self.telemetry_dir.mkdir(parents=True, exist_ok=True)

        self.system_prompt = SYSTEM_PROMPT_PURE if mode == "pure_rua" else SYSTEM_PROMPT_HYBRID
        self.tools = build_tool_declarations(include_frozen_policy=(mode != "pure_rua"))
        self.oai_tools = build_openai_tools(include_frozen_policy=(mode != "pure_rua"))
        self._http: aiohttp.ClientSession | None = None

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            timeout = aiohttp.ClientTimeout(total=self.http_timeout_s, connect=15.0)
            self._http = aiohttp.ClientSession(timeout=timeout, trust_env=True)
        return self._http

    async def close(self) -> None:
        if self._http is not None and not self._http.closed:
            await self._http.close()

    def new_session(self, episode_id: str, task_prompt: str) -> EpisodeBrainSession:
        return EpisodeBrainSession(
            episode_id=episode_id,
            mode=self.mode,
            model_requested=self.model,
            system_prompt=self.system_prompt,
            task_prompt=task_prompt,
        )

    def _record_turn_visual(
        self,
        sess: EpisodeBrainSession,
        obs: dict[str, Any],
        state: dict[str, Any],
        turn_rec: dict[str, Any],
    ) -> None:
        if not self.save_viz or self.telemetry_dir is None:
            return
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
        head = obs.get("observation.images.head_left")
        wr = obs.get("observation.images.wrist_right")
        wl = obs.get("observation.images.wrist_left")
        head_cp = None if (head is None or state.get("blackout")) else np.asarray(head, dtype=np.uint8).copy()
        wr_cp = None if (wr is None or state.get("blackout")) else np.asarray(wr, dtype=np.uint8).copy()
        p_low = sess.task_prompt.lower()
        want_left = (
            int((state.get("left_tactile") or {}).get("max") or 0) > 0
            or any(k in p_low for k in ("bimanual", "both", "left", "handover", "unscrew", "cup", "stack", "nest", "lid", "bottle"))
        )
        wl_cp = None if (not want_left or wl is None or state.get("blackout")) else np.asarray(wl, dtype=np.uint8).copy()
        t_idx = int(turn_rec.get("turn", len(sess.turn_visuals) + 1))
        if head_cp is not None:
            Image.fromarray(head_cp).save(self.telemetry_dir / f"{safe_id}_t{t_idx:02d}_head.jpg", format="JPEG", quality=82)
        if wr_cp is not None:
            Image.fromarray(wr_cp).save(self.telemetry_dir / f"{safe_id}_t{t_idx:02d}_wrist_r.jpg", format="JPEG", quality=82)
        if wl_cp is not None:
            Image.fromarray(wl_cp).save(self.telemetry_dir / f"{safe_id}_t{t_idx:02d}_wrist_l.jpg", format="JPEG", quality=82)
        sess.turn_visuals.append(
            {
                "head": head_cp,
                "wrist_r": wr_cp,
                "wrist_l": wl_cp,
                "turn_rec": dict(turn_rec),
                "state_snap": {
                    "time_s": state.get("time_s"),
                    "right_palm_xyz": state.get("right_palm_xyz"),
                    "right_palm_tilt_deg": state.get("right_palm_tilt_deg"),
                    "right_tactile": state.get("right_tactile"),
                    "left_tactile": state.get("left_tactile"),
                },
            }
        )
        try:
            build_turn_contact_sheet(
                sess.turn_visuals,
                sess.to_telemetry_dict(),
                self.telemetry_dir / f"{safe_id}_turns_sheet.png",
            )
        except Exception as exc:
            print(f"[RUA-VIZ-WARN] failed building contact sheet: {exc}", flush=True)

    def save_telemetry(self, sess: EpisodeBrainSession) -> None:
        rec = sess.to_telemetry_dict()
        if self.telemetry_dir is not None:
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
            out_path = self.telemetry_dir / f"{safe_id}.json"
            out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            if self.save_viz and sess.turn_visuals:
                try:
                    build_turn_contact_sheet(
                        sess.turn_visuals,
                        rec,
                        self.telemetry_dir / f"{safe_id}_turns_sheet.png",
                    )
                except Exception:
                    pass
        # Compact one-line summary to stdout
        compact = {k: v for k, v in rec.items() if k != "turns"}
        print(json.dumps({"event": "rua_episode_telemetry", **compact}, ensure_ascii=False), flush=True)

    def _decide_no_llm_ablation(
        self,
        sess: EpisodeBrainSession,
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        """Stage 4 deterministic rule scheduler over the exact same 6-skill library (0 LLM calls)."""
        p_low = sess.task_prompt.lower()
        is_blind_no_preclose = ("without pre-closing" in p_low) or ("opaque bin" in p_low)
        if sess.no_llm_stage == 0:
            sess.no_llm_stage = 1
            if is_blind_no_preclose:
                return "run_frozen_policy", {
                    "duration_s": 10.0,
                    "tactile_gate_hand": "right",
                    "stop_on_stall": True,
                    "stop_on_contact": True,
                    "tactile_confirm_frames": 2,
                }
            return "run_frozen_policy", {
                "duration_s": 35.0,
                "tactile_gate_hand": "none",
                "stop_on_stall": False,
            }

        ev = (receipt or {}).get("event")
        st = (receipt or {}).get("status")
        if ev == "ARM_STALL" and is_blind_no_preclose and not state["right_latched"]:
            sess.no_llm_stage = 2
            return "tactile_search", {
                "arm": "right",
                "pattern": "linear",
                "axis": "-y",
                "span_m": 0.088,
                "speed_mps": 0.025,
                "realign_to_approach": True,
                "palm_tilt_x_deg": 20.0,
                "hold_fingers_open": True,
                "stop_on_tactile": True,
                "confirm_frames": 3,
            }
        if st == "span_exhausted_no_contact" and sess.no_llm_stage == 2:
            sess.no_llm_stage = 3
            return "tactile_search", {
                "arm": "right",
                "pattern": "spiral",
                "axis": "xy_spiral",
                "span_m": 0.05,
                "speed_mps": 0.025,
                "realign_to_approach": False,
                "hold_fingers_open": True,
                "stop_on_tactile": True,
                "confirm_frames": 3,
            }
        return "run_frozen_policy", {
            "duration_s": 30.0,
            "tactile_gate_hand": "none",
            "stop_on_stall": False,
        }

    async def decide(
        self,
        sess: EpisodeBrainSession,
        obs: dict[str, Any],
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        if self.mode == "no_llm_ablation":
            tool_name, tool_args = self._decide_no_llm_ablation(sess, state, receipt)
            sess.tool_calls_total += 1
            turn_rec = {
                "turn": sess.tool_calls_total,
                "step": state["step"],
                "trigger": (receipt or {}).get("event") or (receipt or {}).get("status") or "episode_start",
                "tool_name": tool_name,
                "tool_args": tool_args,
                "receipt_in": receipt,
                "llm_wall_ms": 0.0,
            }
            sess.turns.append(turn_rec)
            self._record_turn_visual(sess, obs, state, turn_rec)
            return tool_name, tool_args

        # Budget guard: if max LLM calls reached, gracefully run frozen policy (or hold in pure_rua)
        if sess.llm_calls >= self.max_llm_calls:
            fallback = (
                ("run_frozen_policy", {"duration_s": 30.0, "tactile_gate_hand": "none", "stop_on_stall": False})
                if self.mode == "hybrid_rua"
                else ("hold_and_observe", {"duration_s": 2.0})
            )
            sess.tool_calls_total += 1
            sess.turns.append(
                {
                    "turn": sess.tool_calls_total,
                    "step": state["step"],
                    "trigger": "budget_exhausted_fallback",
                    "tool_name": fallback[0],
                    "tool_args": fallback[1],
                    "receipt_in": receipt,
                    "llm_wall_ms": 0.0,
                }
            )
            return fallback

        if not self.api_key:
            raise RuntimeError("RUA_API_KEY / GEMINI_API_KEY is required for hybrid_rua / pure_rua modes")

        if self.api_format == "openai_compat":
            return await self._decide_openai_compat(sess, obs, state, receipt)

        # Build compact multimodal user parts (head + right wrist; add left wrist only if not blackout)
        parts: list[dict[str, Any]] = []
        if sess.last_call_name is not None and receipt is not None:
            fr: dict[str, Any] = {"name": sess.last_call_name, "response": receipt}
            if sess.last_call_id:
                fr["id"] = sess.last_call_id
            parts.append({"functionResponse": fr})

        if not state["blackout"]:
            p_low = sess.task_prompt.lower()
            want_left = (
                int((state.get("left_tactile") or {}).get("max") or 0) > 0
                or any(k in p_low for k in ("bimanual", "both", "left", "handover", "unscrew", "cup", "stack", "nest", "lid", "bottle"))
            )
            cams = ("observation.images.head_left", "observation.images.wrist_right", "observation.images.wrist_left") if want_left else ("observation.images.head_left", "observation.images.wrist_right")
            for cam_key in cams:
                img = obs.get(cam_key)
                if img is not None:
                    parts.append({"inlineData": {"mimeType": "image/jpeg", "data": _encode_jpeg_b64(img)}})

        # Prune older inlineData image blobs from previous user turns (keep fresh RGB on current turn
        # + full text/functionCall/thoughtSignature/functionResponse history) to keep latency ~3-6s & save tokens.
        for prev_msg in sess.contents:
            if prev_msg.get("role") == "user" and isinstance(prev_msg.get("parts"), list):
                prev_msg["parts"] = [p for p in prev_msg["parts"] if "inlineData" not in p]

        parts.append({"text": _compact_obs_text(sess.task_prompt, state, receipt, sess.llm_calls, self.max_llm_calls)})
        sess.contents.append({"role": "user", "parts": parts})

        # Keep initial turn + rolling window of last 6 model/user turn pairs to cap context tokens
        if len(sess.contents) > 13:
            sess.contents = sess.contents[:2] + sess.contents[-10:]

        req_body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": sess.system_prompt}]},
            "contents": sess.contents,
            "tools": self.tools,
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 2048,
                "mediaResolution": self.media_resolution,
                "thinkingConfig": {"thinkingLevel": self.thinking_level},
            },
        }

        url = f"{self.api_base}/models/{self.model}:generateContent"
        req_headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        http = await self._ensure_http()
        t0 = time.monotonic()
        resp_json: dict[str, Any] | None = None
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                async with http.post(url, headers=req_headers, json=req_body) as r:
                    txt = await r.text()
                    if r.status >= 400:
                        raise RuntimeError(f"HTTP {r.status}: {txt[:300]}")
                    resp_json = json.loads(txt)
                    break
            except Exception as exc:
                last_err = exc
                print(f"[RUA-API-RETRY] ep={sess.episode_id} attempt={attempt+1} err={exc}", flush=True)
                if attempt < 1:
                    await asyncio.sleep(1.5)

        wall_ms = (time.monotonic() - t0) * 1000.0
        sess.llm_calls += 1
        sess.llm_wall_ms_total += wall_ms

        if resp_json is None:
            # Safe fallback without disconnecting WebSocket
            fallback = (
                ("run_frozen_policy", {"duration_s": 10.0, "tactile_gate_hand": "none"})
                if self.mode == "hybrid_rua"
                else ("hold_and_observe", {"duration_s": 1.0})
            )
            sess.tool_calls_total += 1
            sess.turns.append(
                {
                    "turn": sess.tool_calls_total,
                    "step": state["step"],
                    "trigger": f"api_error_fallback: {last_err}",
                    "tool_name": fallback[0],
                    "tool_args": fallback[1],
                    "llm_wall_ms": round(wall_ms, 1),
                }
            )
            return fallback

        sess.model_version_reported = str(resp_json.get("modelVersion") or self.model)
        usage = resp_json.get("usageMetadata") or {}
        p_tok = int(usage.get("promptTokenCount") or 0)
        c_tok = int(usage.get("candidatesTokenCount") or 0)
        th_tok = int(usage.get("thoughtsTokenCount") or 0)
        tot_tok = int(usage.get("totalTokenCount") or (p_tok + c_tok + th_tok))
        img_tok = sum(
            int(d.get("tokenCount") or 0)
            for d in (usage.get("promptTokensDetails") or [])
            if str(d.get("modality", "")).upper() == "IMAGE"
        )
        sess.prompt_tokens += p_tok
        sess.image_tokens += img_tok
        sess.candidates_tokens += c_tok
        sess.thoughts_tokens += th_tok
        sess.total_tokens += tot_tok

        cand_content = (resp_json.get("candidates") or [{}])[0].get("content") or {}
        cand_parts = cand_content.get("parts") or []
        # Preserve exact model turn (including Gemini 4 thoughtSignature!)
        if cand_parts:
            sess.contents.append(cand_content)

        fc = None
        for pt in cand_parts:
            if "functionCall" in pt:
                fc = pt["functionCall"]
                break

        if fc is None:
            tool_name = "run_frozen_policy" if self.mode == "hybrid_rua" else "hold_and_observe"
            tool_args = {"duration_s": 10.0, "tactile_gate_hand": "none"} if self.mode == "hybrid_rua" else {"duration_s": 1.0}
            sess.last_call_name = None
            sess.last_call_id = None
        else:
            tool_name = str(fc.get("name") or "hold_and_observe")
            tool_args = dict(fc.get("args") or {})
            sess.last_call_name = tool_name
            sess.last_call_id = fc.get("id")

        sess.tool_calls_total += 1
        turn_rec = {
            "turn": sess.tool_calls_total,
            "step": state["step"],
            "trigger": (receipt or {}).get("event") or (receipt or {}).get("status") or "episode_start",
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
            f"[RUA-TURN] ep={sess.episode_id} turn={sess.tool_calls_total} step={state['step']} "
            f"trig={turn_rec['trigger']} -> {tool_name}({json.dumps(tool_args, ensure_ascii=False)}) "
            f"wall={wall_ms:.0f}ms tok={tot_tok}",
            flush=True,
        )
        # Incrementally persist telemetry JSON + contact sheet on every turn so it survives any abort
        if self.telemetry_dir is not None:
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
            (self.telemetry_dir / f"{safe_id}.json").write_text(
                json.dumps(sess.to_telemetry_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        self._record_turn_visual(sess, obs, state, turn_rec)
        return tool_name, tool_args

    async def _decide_openai_compat(
        self,
        sess: EpisodeBrainSession,
        obs: dict[str, Any],
        state: dict[str, Any],
        receipt: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        """OpenAI-compatible /chat/completions branch for GPT, Claude, Gemini, Qwen, DeepSeek, etc."""
        if not sess.oai_messages:
            sess.oai_messages.append({"role": "system", "content": sess.system_prompt})

        if sess.last_call_id and receipt is not None:
            sess.oai_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": sess.last_call_id,
                    "content": json.dumps(receipt, ensure_ascii=False),
                }
            )

        # Prune older turn base64 images to keep context small and latency low
        for prev_msg in sess.oai_messages:
            if prev_msg.get("role") == "user" and isinstance(prev_msg.get("content"), list):
                prev_msg["content"] = [p for p in prev_msg["content"] if p.get("type") != "image_url"]

        user_parts: list[dict[str, Any]] = []
        if not state["blackout"]:
            p_low = sess.task_prompt.lower()
            want_left = (
                int((state.get("left_tactile") or {}).get("max") or 0) > 0
                or any(k in p_low for k in ("bimanual", "both", "left", "handover", "unscrew", "cup", "stack", "nest", "lid", "bottle"))
            )
            cams = (
                ("observation.images.head_left", "observation.images.wrist_right", "observation.images.wrist_left")
                if want_left
                else ("observation.images.head_left", "observation.images.wrist_right")
            )
            for cam_key in cams:
                img = obs.get(cam_key)
                if img is not None:
                    b64 = _encode_jpeg_b64(img)
                    user_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}}
                    )

        user_parts.append(
            {"type": "text", "text": _compact_obs_text(sess.task_prompt, state, receipt, sess.llm_calls, self.max_llm_calls)}
        )
        sess.oai_messages.append({"role": "user", "content": user_parts})

        # Keep system message + rolling window of recent turns
        if len(sess.oai_messages) > 19:
            sess.oai_messages = [sess.oai_messages[0]] + sess.oai_messages[-16:]

        req_body: dict[str, Any] = {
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
                print(f"[RUA-API-RETRY] ep={sess.episode_id} attempt={attempt+1} err={exc}", flush=True)
                if attempt < 1:
                    await asyncio.sleep(1.5)

        wall_ms = (time.monotonic() - t0) * 1000.0
        sess.llm_calls += 1
        sess.llm_wall_ms_total += wall_ms

        if resp_json is None:
            fallback = (
                ("run_frozen_policy", {"duration_s": 10.0, "tactile_gate_hand": "none"})
                if self.mode == "hybrid_rua"
                else ("hold_and_observe", {"duration_s": 1.0})
            )
            sess.tool_calls_total += 1
            sess.turns.append(
                {
                    "turn": sess.tool_calls_total,
                    "step": state["step"],
                    "trigger": f"api_error_fallback: {last_err}",
                    "tool_name": fallback[0],
                    "tool_args": fallback[1],
                    "llm_wall_ms": round(wall_ms, 1),
                }
            )
            return fallback

        sess.model_version_reported = str(resp_json.get("model") or self.model)
        usage = resp_json.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        th_tok = int(details.get("reasoning_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        sess.prompt_tokens += p_tok
        sess.candidates_tokens += c_tok
        sess.thoughts_tokens += th_tok
        sess.total_tokens += tot_tok

        msg = ((resp_json.get("choices") or [{}])[0]).get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            tc = tool_calls[0]
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "hold_and_observe")
            raw_args = fn.get("arguments") or "{}"
            try:
                tool_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                tool_args = {}
            call_id = str(tc.get("id") or f"call_{sess.tool_calls_total + 1}")
            sess.oai_messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content"),
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(tool_args, ensure_ascii=False)},
                        }
                    ],
                }
            )
            sess.last_call_name = tool_name
            sess.last_call_id = call_id
        else:
            tool_name = "run_frozen_policy" if self.mode == "hybrid_rua" else "hold_and_observe"
            tool_args = {"duration_s": 10.0, "tactile_gate_hand": "none"} if self.mode == "hybrid_rua" else {"duration_s": 1.0}
            sess.last_call_name = None
            sess.last_call_id = None

        sess.tool_calls_total += 1
        turn_rec = {
            "turn": sess.tool_calls_total,
            "step": state["step"],
            "trigger": (receipt or {}).get("event") or (receipt or {}).get("status") or "episode_start",
            "tool_name": tool_name,
            "tool_args": tool_args,
            "receipt_in": receipt,
            "prompt_tokens": p_tok,
            "image_tokens": 0,
            "candidates_tokens": c_tok,
            "thoughts_tokens": th_tok,
            "total_tokens": tot_tok,
            "llm_wall_ms": round(wall_ms, 1),
        }
        sess.turns.append(turn_rec)
        print(
            f"[RUA-TURN] ep={sess.episode_id} turn={sess.tool_calls_total} step={state['step']} "
            f"trig={turn_rec['trigger']} -> {tool_name}({json.dumps(tool_args, ensure_ascii=False)}) "
            f"wall={wall_ms:.0f}ms tok={tot_tok}",
            flush=True,
        )
        if self.telemetry_dir is not None:
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in sess.episode_id)
            (self.telemetry_dir / f"{safe_id}.json").write_text(
                json.dumps(sess.to_telemetry_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        self._record_turn_visual(sess, obs, state, turn_rec)
        return tool_name, tool_args
