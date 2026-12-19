#!/usr/bin/env python3
"""Auto-segment VTLA-Bench episodes into per-episode `stages.json` from `audit.json` milestones.

Works on any single episode directory, a task directory (`s*_*/`), or a dataset root containing
multiple task directories (including `o6/`). Uses only Python stdlib + numpy.

Usage:
  # Dry-run on one episode and print JSON
  python3 scripts/generate_stages_json.py ./vtla_data/s6_vbd_cup_stack/episodes/s6-0001 --dry-run

  # Write stages.json into every episode of a task
  python3 scripts/generate_stages_json.py ./vtla_data/s6_vbd_cup_stack

  # Write stages.json into every episode across all tasks in a dataset root
  python3 scripts/generate_stages_json.py ./vtla_data
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_TASKS = (
    "s1_grasp_slip_recovery",
    "s2_inhand_reorient",
    "s3_blind_insertion",
    "s4_bimanual_screw",
    "s5_tactile_handover",
    "s6_vbd_cup_stack",
    "s7_vbd_blind_ball_grasp",
)


def _load_video_frame_times(ep_dir: Path, physics_hz: int) -> np.ndarray | None:
    fi_path = ep_dir / "cameras/frame-index.jsonl"
    if not fi_path.is_file():
        return None
    times: list[float] = []
    with fi_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "time_s" in row:
                times.append(float(row["time_s"]))
            elif "source_tick" in row:
                times.append(float(row["source_tick"]) / float(physics_hz))
    return np.asarray(times, dtype=np.float64) if times else None


def build_episode_stages(ep_dir: Path, *, split_post_tail: bool = False) -> dict[str, Any]:
    audit_path = ep_dir / "audit.json"
    ep_meta_path = (
        ep_dir / "episode.json" if (ep_dir / "episode.json").is_file() else ep_dir / "meta.json"
    )
    psa_path = (
        ep_dir / "public-state-action.npz"
        if (ep_dir / "public-state-action.npz").is_file()
        else ep_dir / "traj.npz"
    )
    if not audit_path.is_file() or not ep_meta_path.is_file() or not psa_path.is_file():
        raise FileNotFoundError(f"Missing required files in {ep_dir}")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    ep_meta = json.loads(ep_meta_path.read_text(encoding="utf-8"))
    physics_hz = int(ep_meta.get("physics_hz", 2000))
    control_hz = int(ep_meta.get("control_hz", ep_meta.get("fps", 100)))
    if control_hz <= 0:
        raise ValueError(f"control_hz must be positive in {ep_meta_path}, got {control_hz}")

    with np.load(psa_path, allow_pickle=False) as psa:
        if "time_s" in psa:
            ctrl_time_s = np.asarray(psa["time_s"], dtype=np.float64)
        else:
            if "state" in psa:
                n_steps = int(psa["state"].shape[0])
            elif "action" in psa:
                n_steps = int(psa["action"].shape[0])
            else:
                n_steps = int(ep_meta.get("n_frames", 0))
            ctrl_time_s = np.arange(n_steps, dtype=np.float64) / float(control_hz)

    n_ctrl = int(len(ctrl_time_s))
    duration_s = float(ep_meta.get("duration_s", float(ctrl_time_s[-1]) if n_ctrl else 0.0))

    vid_time_s = _load_video_frame_times(ep_dir, physics_hz)
    n_vid = int(len(vid_time_s)) if vid_time_s is not None else None

    raw_checks = sorted(
        (c for c in (audit.get("checks") or []) if c.get("time_s") is not None),
        key=lambda c: float(c["time_s"]),
    )
    stages: list[dict[str, Any]] = []
    prev_t = 0.0
    prev_c = 0
    prev_v = 0 if vid_time_s is not None else None
    for i, chk in enumerate(raw_checks):
        t_milestone = float(chk["time_s"])
        is_last = i == len(raw_checks) - 1
        end_t = (
            duration_s
            if (is_last and not split_post_tail)
            else max(prev_t, min(t_milestone, duration_s))
        )

        c_start = prev_c
        c_end = (
            n_ctrl
            if (is_last and not split_post_tail)
            else int(np.searchsorted(ctrl_time_s, end_t, side="right"))
        )
        c_end = max(c_start, min(c_end, n_ctrl))

        if vid_time_s is not None and n_vid is not None and prev_v is not None:
            v_start: int | None = prev_v
            v_end: int | None = (
                n_vid
                if (is_last and not split_post_tail)
                else int(np.searchsorted(vid_time_s, end_t, side="right"))
            )
            v_end = max(v_start, min(v_end, n_vid))
        else:
            v_start, v_end = None, None

        stages.append(
            {
                "index": i,
                "name": str(chk.get("name", f"stage_{i}")),
                "status": str(chk.get("status", "unknown")),
                "start_s": round(prev_t, 6),
                "end_s": round(end_t, 6),
                "duration_s": round(max(0.0, end_t - prev_t), 6),
                "milestone_time_s": round(t_milestone, 6),
                "start_control_idx": c_start,
                "end_control_idx": c_end,
                "start_video_frame": v_start,
                "end_video_frame": v_end,
            }
        )
        prev_t = end_t
        prev_c = c_end
        if v_end is not None:
            prev_v = v_end

    if split_post_tail and raw_checks and prev_t < duration_s - 1e-6:
        stages.append(
            {
                "index": len(stages),
                "name": "post_settle",
                "status": "tail",
                "start_s": round(prev_t, 6),
                "end_s": round(duration_s, 6),
                "duration_s": round(max(0.0, duration_s - prev_t), 6),
                "milestone_time_s": round(duration_s, 6),
                "start_control_idx": prev_c,
                "end_control_idx": n_ctrl,
                "start_video_frame": prev_v,
                "end_video_frame": n_vid,
            }
        )

    resolved_ep = ep_dir.resolve()
    default_task_id = (
        resolved_ep.parent.parent.name
        if resolved_ep.parent.name == "episodes"
        else resolved_ep.parent.name
    )
    return {
        "schema": "evolabs.vtla_bench.episode_stages.v1",
        "episode_id": str(ep_meta.get("episode_id", resolved_ep.name)),
        "task_id": str(ep_meta.get("task_id", default_task_id)),
        "duration_s": round(duration_s, 6),
        "physics_hz": physics_hz,
        "control_hz": control_hz,
        "num_control_steps": n_ctrl,
        "num_video_frames": n_vid,
        "num_stages": len(stages),
        "segmentation_source": "audit.json checks[].time_s",
        "stages": stages,
    }


def _collect_task_episodes(task_dir: Path) -> list[Path]:
    found: list[Path] = []
    ep_root = task_dir / "episodes"
    if ep_root.is_dir():
        found.extend(
            sorted(d for d in ep_root.iterdir() if d.is_dir() and (d / "audit.json").is_file())
        )
    found.extend(
        sorted(
            d
            for d in task_dir.iterdir()
            if d.is_dir() and d.name not in ("episodes", "o6") and (d / "audit.json").is_file()
        )
    )
    return found


def discover_episode_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    if (root / "audit.json").is_file():
        return [root]
    if not root.is_dir():
        return []

    direct_task_eps = _collect_task_episodes(root)
    if direct_task_eps:
        return direct_task_eps

    search_root = (
        root / "o6"
        if (not any((root / p).is_dir() for p in EXPECTED_TASKS) and (root / "o6").is_dir())
        else root
    )
    out: list[Path] = []
    for task_dir in sorted(search_root.iterdir()):
        if not task_dir.is_dir() or task_dir.name == "o6":
            continue
        out.extend(_collect_task_episodes(task_dir))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate per-episode stages.json from audit.json milestones."
    )
    ap.add_argument("path", type=Path, help="Episode dir, task dir, or dataset root dir")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print generated JSON for first episode without writing",
    )
    ap.add_argument(
        "--split-post-tail",
        action="store_true",
        help="Emit separate post_settle segment after last milestone",
    )
    args = ap.parse_args(argv)

    ep_dirs = discover_episode_dirs(args.path)
    if not ep_dirs:
        raise SystemExit(f"No episode directories with audit.json found under {args.path}")

    if args.dry_run:
        payload = build_episode_stages(ep_dirs[0], split_post_tail=args.split_post_tail)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    by_task: dict[str, int] = {}
    for ep_dir in ep_dirs:
        payload = build_episode_stages(ep_dir, split_post_tail=args.split_post_tail)
        (ep_dir / "stages.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        tid = payload["task_id"]
        by_task[tid] = by_task.get(tid, 0) + 1

    print(f"Generated stages.json for {len(ep_dirs)} episodes:")
    for tid, cnt in sorted(by_task.items()):
        print(f"  - {tid}: {cnt} episodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
