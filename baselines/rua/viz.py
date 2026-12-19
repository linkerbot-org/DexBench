#!/usr/bin/env python3
"""Automatic per-episode visualization for VTLA Hybrid / Pure / No-LLM RUA.

Provides:
  1. build_turn_contact_sheet(): PIL-only (zero matplotlib dependency inside policy
     containers) multi-turn RGB keyframe + Gemini tool-call decision contact sheet PNG.
  2. plot_episode_timeline(): Task-agnostic (S1-S7) 4-panel closed-loop kinematics,
     tactile/deformation, finger Δq, and LLM turn timeline PNG.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import textwrap
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_turn_contact_sheet(
    turns_visuals: list[dict[str, Any]],
    telemetry: dict[str, Any],
    out_png: Path,
) -> Path | None:
    """Compose a clean multi-turn RGB keyframe + tool decision contact sheet PNG."""
    if not turns_visuals:
        return None
    has_wl = any(item.get("wrist_l") is not None for item in turns_visuals)
    cams = [("head", "head_left"), ("wrist_l", "wrist_left"), ("wrist_r", "wrist_right")] if has_wl else [("head", "head_left"), ("wrist_r", "wrist_right")]
    thumb = 270 if has_wl else 300
    pad = 14
    card_w = 480
    row_h = thumb + 2 * pad
    header_h = 74
    total_w = pad + len(cams) * (thumb + pad) + card_w + pad
    total_h = header_h + len(turns_visuals) * row_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18, bold=True)
    f_sub = _load_font(13, bold=False)
    f_h = _load_font(15, bold=True)
    f_body = _load_font(12, bold=False)

    # Header bar
    draw.rectangle([0, 0, total_w, header_h], fill=(15, 23, 42))
    ep_short = str(telemetry.get("episode_id", ""))[:16]
    title = (
        f"VTLA-RUA Keyframes | mode={telemetry.get('mode')} | "
        f"model={telemetry.get('model_version_reported')} | ep={ep_short}"
    )
    sub = (
        f"LLM calls={telemetry.get('llm_calls')} | total_tokens={telemetry.get('total_tokens')} "
        f"(img={telemetry.get('image_tokens')}, think={telemetry.get('thoughts_tokens')}) | "
        f"est_cost=${telemetry.get('estimated_cost_usd')} | mean_llm={telemetry.get('mean_llm_wall_ms')}ms"
    )
    draw.text((pad, 12), title, fill=(248, 250, 252), font=f_title)
    draw.text((pad, 42), sub, fill=(148, 163, 184), font=f_sub)

    badge_colors = [
        (37, 99, 235),
        (234, 88, 12),
        (22, 163, 74),
        (124, 58, 237),
        (219, 39, 119),
        (13, 148, 136),
    ]

    for idx, item in enumerate(turns_visuals):
        y0 = header_h + idx * row_h + pad
        col = badge_colors[idx % len(badge_colors)]

        # White row card background
        draw.rounded_rectangle(
            [pad // 2, y0 - 6, total_w - pad // 2, y0 + thumb + 6],
            radius=8,
            fill=(255, 255, 255),
            outline=(226, 232, 240),
            width=1,
        )

        # Camera RGB frames
        for cam_i, (cam_key, cam_lbl) in enumerate(cams):
            x0 = pad + cam_i * (thumb + pad)
            img_arr = item.get(cam_key)
            if img_arr is not None:
                im = Image.fromarray(np.asarray(img_arr, dtype=np.uint8)).resize((thumb, thumb), Image.BILINEAR)
            else:
                im = Image.new("RGB", (thumb, thumb), (15, 23, 42))
                d_im = ImageDraw.Draw(im)
                d_im.text((thumb // 2 - 42, thumb // 2 - 8), "BLACKOUT", fill=(248, 113, 113), font=f_h)
            canvas.paste(im, (x0, y0))
            draw.rectangle([x0, y0, x0 + 96, y0 + 22], fill=(15, 23, 42))
            draw.text((x0 + 6, y0 + 4), cam_lbl, fill=(241, 245, 249), font=f_body)

        # Decision info card
        cx = pad + len(cams) * (thumb + pad)
        rec = item.get("turn_rec") or {}
        st = item.get("state_snap") or {}
        hdr_txt = (
            f"Turn {rec.get('turn', idx + 1)}  |  step={rec.get('step')} "
            f"(t={st.get('time_s', 0):.2f}s)  |  trig={rec.get('trigger')}"
        )
        draw.rounded_rectangle([cx, y0, cx + card_w, y0 + 28], radius=5, fill=col)
        draw.text((cx + 8, y0 + 6), hdr_txt[:66], fill=(255, 255, 255), font=f_h)

        lines: list[str] = []
        lines.append(f"Tool: {rec.get('tool_name')}")
        args_str = json.dumps(rec.get("tool_args") or {}, ensure_ascii=False)
        for ln in textwrap.wrap(f"Args: {args_str}", width=64)[:4]:
            lines.append(ln)
        lines.append("")
        lines.append(f"Right Palm XYZ: {st.get('right_palm_xyz')}  tilt={st.get('right_palm_tilt_deg')}")
        rtac = st.get("right_tactile") or {}
        ltac = st.get("left_tactile") or {}
        lines.append(f"Tactile R: max={rtac.get('max', 0)} fingers={rtac.get('contact_fingers', [])} | L: max={ltac.get('max', 0)}")
        rcpt = rec.get("receipt_in")
        if rcpt is not None:
            r_str = json.dumps(rcpt, ensure_ascii=False)
            for ln in textwrap.wrap(f"Receipt: {r_str}", width=64)[:3]:
                lines.append(ln)
        lines.append("")
        lines.append(
            f"LLM wall={rec.get('llm_wall_ms', 0)}ms | tok={rec.get('total_tokens', 0)} "
            f"(in={rec.get('prompt_tokens', 0)}, think={rec.get('thoughts_tokens', 0)}, out={rec.get('candidates_tokens', 0)})"
        )

        ty = y0 + 36
        for ln in lines:
            if ty > y0 + thumb - 14:
                break
            draw.text((cx + 6, ty), ln, fill=(30, 41, 59), font=f_body)
            ty += 17

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def plot_episode_timeline(
    ep_dir: Path,
    report_path: Path,
    tel_path: Path | None,
    out_png: Path,
) -> Path | None:
    """Generate a clean 4-panel closed-loop trajectory & Gemini turn timeline PNG (S1-S7)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr_p = ep_dir / "arrays.npz"
    tr_p = ep_dir / "truth.npz"
    sm_p = ep_dir / "scene_manifest.json"
    if not (arr_p.exists() and tr_p.exists() and sm_p.exists() and report_path.exists()):
        return None

    ar = np.load(arr_p)
    tr = np.load(tr_p)
    sm = json.loads(sm_p.read_text(encoding="utf-8")).get("evaluation") or {}
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    tel = json.loads(tel_path.read_text(encoding="utf-8")) if (tel_path and tel_path.exists()) else {}

    t_obs = ar["obs_capture_tick"] / 200.0
    t_tr = tr["tick"] / 200.0
    bp = tr["body_pose"]
    roles = sm.get("roles") or {}
    p_idx = (roles.get("palm_right") or {}).get("body_index")
    b_idx = (roles.get("target") or {}).get("body_index")

    floor_z = float((sm.get("source_box") or {}).get("floor_z_m", 0.9732))
    box_y0 = float(((sm.get("source_box") or {}).get("center_world_m") or [0.49, 0.44, 0.97])[1])
    rim_z = (sm.get("source_box") or {}).get("rim_z_m")

    tac_r = ar["obs_tactile_counts"][:, 1].reshape(len(t_obs), -1).max(axis=1)
    tac_l = ar["obs_tactile_counts"][:, 0].reshape(len(t_obs), -1).max(axis=1)
    q_rh = ar["obs_q_rad"][:, 20:26]
    dq_flex = np.mean(np.abs(q_rh[:, 2:6] - q_rh[0, 2:6]), axis=1)
    dq_thumb_yaw = q_rh[:, 1] - q_rh[0, 1]

    fig, axes = plt.subplots(4, 1, figsize=(12.2, 9.5), sharex=True, dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    sc = rep.get("score") or {}
    j_val = float(sc.get("value", 0.0)) if isinstance(sc, dict) else float(sc)
    p_val = float(sc.get("P", 0.0)) if isinstance(sc, dict) else 0.0
    viols = [v.get("name") for v in (rep.get("violations") or [])]
    outcome = str(rep.get("outcome", "")).upper()
    seed = rep.get("seed")
    task_id = rep.get("task_id", "")

    # Panel 1: Y trajectory (clip fallen-off-table outliers to [-400, 600] mm for readability)
    ax = axes[0]
    y_vals = []
    if p_idx is not None and p_idx < bp.shape[1]:
        py = np.clip((bp[:, p_idx, 1] - box_y0) * 1000.0, -400.0, 600.0)
        ax.plot(t_tr, py, label="Right Palm Y - Ref (mm)", color="#1D4ED8", lw=2.0)
        y_vals.extend([float(py.min()), float(py.max())])
    if b_idx is not None and b_idx < bp.shape[1]:
        by = np.clip((bp[:, b_idx, 1] - box_y0) * 1000.0, -400.0, 600.0)
        ax.plot(t_tr, by, label="Target Object Y - Ref (mm)", color="#059669", lw=1.8, ls="--")
        y_vals.extend([float(by.min()), float(by.max())])
    if y_vals:
        lo, hi = min(y_vals), max(y_vals)
        span = max(80.0, hi - lo)
        ax.set_ylim(lo - 0.15 * span, hi + 0.42 * span)
    ax.set_ylabel("Y Pos (mm)", fontsize=10, fontweight="bold")
    llm_info = (
        f" · {tel.get('llm_calls', 0)} calls · ${tel.get('estimated_cost_usd', 0.0):.3f}"
        if tel
        else ""
    )
    v_str = ", ".join(viols[:3]) + (f" (+{len(viols)-3})" if len(viols) > 3 else "")
    ax.set_title(
        f"{tel.get('mode', 'RUA')} ({tel.get('model_version_reported', 'n/a')}) — {task_id} seed={seed}\n"
        f"{outcome} · J={j_val:.2f} · P={p_val:.2f} · viol=[{v_str}]{llm_info}",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    # Panel 2: Z height (clip below -150mm so table drop doesn't crush the y-axis)
    ax = axes[1]
    if p_idx is not None and p_idx < bp.shape[1]:
        ax.plot(t_tr, np.clip((bp[:, p_idx, 2] - floor_z) * 1000.0, -150.0, 700.0), label="Right Palm Z above floor (mm)", color="#0284C7", lw=2.0)
    if b_idx is not None and b_idx < bp.shape[1]:
        ax.plot(t_tr, np.clip((bp[:, b_idx, 2] - floor_z) * 1000.0, -150.0, 700.0), label="Target Z above floor (mm)", color="#10B981", lw=2.0)
    if rim_z is not None:
        ax.axhline((float(rim_z) - floor_z) * 1000.0, color="#64748B", ls=":", lw=1.2, label="Box Rim")
    ax.set_ylabel("Height Z (mm)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    # Panel 3: Tactile & optional VBD deformation
    ax = axes[2]
    ax.fill_between(t_obs, 0, tac_r, color="#F59E0B", alpha=0.35, label="Right Max Tactile")
    ax.plot(t_obs, tac_r, color="#D97706", lw=1.4)
    if tac_l.max() > 0:
        ax.plot(t_obs, tac_l, color="#0EA5E9", lw=1.3, ls="--", label="Left Max Tactile")
    ax.set_ylabel("Tactile Count", fontsize=10, fontweight="bold", color="#B45309")
    ax.set_ylim(-0.5, max(16.0, float(max(tac_r.max(), tac_l.max())) + 2.0))
    ax.grid(True, alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    if "ball_max_deform_m" in tr.files:
        ax2 = ax.twinx()
        ax2.plot(t_tr, tr["ball_max_deform_m"] * 1000.0, color="#DC2626", lw=1.8, label="VBD Max Deform (mm)")
        ax2.axhline(12.0, color="#DC2626", ls=":", lw=1.0, alpha=0.6, label="Crush Limit (12mm)")
        ax2.set_ylabel("Deform (mm)", fontsize=10, fontweight="bold", color="#B91C1C")
        ax2.set_ylim(-0.3, 13.5)
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + l2, labels1 + lb2, loc="upper right", fontsize=8.2, framealpha=0.95)
    else:
        ax.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    # Panel 4: Finger Δq
    ax = axes[3]
    ax.plot(t_obs, dq_flex, color="#7C3AED", lw=2.0, label="Right 4-Finger Mean Δq (rad)")
    ax.plot(t_obs, dq_thumb_yaw, color="#EC4899", lw=1.5, ls="--", label="Right Thumb Yaw Δq (rad)")
    ft = (rep.get("metrics") or {}).get("first_touch_s")
    pq = (rep.get("metrics") or {}).get("pre_touch_finger_motion_rad")
    if ft is not None:
        pq_s = f" (pre_q={pq:.3f})" if pq is not None else ""
        ax.axvline(float(ft), color="#16A34A", ls="-.", lw=1.4, label=f"first_touch_s={float(ft):.2f}s{pq_s}")
    ax.set_ylabel("Finger Δq (rad)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Simulation Time (s)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.95)

    # Annotate Gemini 4 Neon decision turns
    turns = tel.get("turns") or []
    t_colors = ["#2563EB", "#EA580C", "#16A34A", "#7C3AED", "#DB2777", "#0D9488"]
    y_lo, y_hi = axes[0].get_ylim()
    t_max = float(t_tr[-1]) if len(t_tr) else 35.0
    for idx, trn in enumerate(turns):
        ts = float(trn.get("step", 0)) * 0.035
        col = t_colors[idx % len(t_colors)]
        for a in axes:
            a.axvline(ts, color=col, ls="--", lw=1.2, alpha=0.8)
        if trn.get("tool_name") == "tactile_search":
            t_end = float(turns[idx + 1]["step"]) * 0.035 if idx + 1 < len(turns) else t_max
            for a in axes:
                a.axvspan(ts, t_end, color="#FED7AA", alpha=0.22)
        lbl = f"T{idx + 1} ({ts:.1f}s, {trn.get('trigger', '')}):\n{trn.get('tool_name')}"
        x_txt = ts + 0.25 if ts < t_max * 0.78 else max(0.2, ts - t_max * 0.21)
        y_frac = 0.96 - 0.17 * (idx % 3)
        axes[0].text(
            x_txt,
            y_lo + y_frac * (y_hi - y_lo),
            lbl,
            fontsize=7.6,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=col, alpha=0.92),
            va="top",
        )

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png


def generate_task_timelines(task_dir: Path, task_id: str) -> list[Path]:
    """Batch-generate per-episode timeline PNGs for all episodes in a task_dir."""
    reports = sorted((task_dir / "reports").glob(f"{task_id}_slot-*.json"))
    ep_metas = sorted(task_dir.glob("episodes/**/meta.json"))
    # Map episode_uuid -> telemetry json (by mtime order fallback if ids differ)
    tel_files = sorted((task_dir / "telemetry").glob("*.json"), key=lambda p: p.stat().st_mtime)
    tel_by_id: dict[str, Path] = {}
    for tf in tel_files:
        try:
            d = json.loads(tf.read_text(encoding="utf-8"))
            if d.get("episode_id"):
                tel_by_id[str(d["episode_id"])] = tf
        except Exception:
            pass

    plots_dir = task_dir / "plots"
    created: list[Path] = []
    for idx, (rp, mf) in enumerate(zip(reports, ep_metas)):
        ep_dir = mf.parent
        rep = json.loads(rp.read_text(encoding="utf-8"))
        seed = rep.get("seed", idx)
        # Match telemetry by episode_id or slot index
        tel_p = tel_by_id.get(str(rep.get("episode_uuid", "")))
        if tel_p is None and idx < len(tel_files):
            tel_p = tel_files[idx]
        out_png = plots_dir / f"{task_id}_slot-{idx:03d}_seed{seed}_timeline.png"
        res = plot_episode_timeline(ep_dir, rp, tel_p, out_png)
        if res is not None:
            created.append(res)
    return created


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: viz.py <task_dir> <task_id>")
        raise SystemExit(2)
    outs = generate_task_timelines(Path(sys.argv[1]), sys.argv[2])
    print(f"Generated {len(outs)} timeline PNGs:", [str(p) for p in outs])
