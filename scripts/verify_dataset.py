#!/usr/bin/env python3
"""Verify a local VTLA-Bench dataset directory (L20 46-DoF or O6 26-DoF).

Usage:
    python3 scripts/verify_dataset.py --data-root ./vtla_data
    python3 scripts/verify_dataset.py --data-root ./vtla_o6_data --tasks s1_grasp_slip_recovery,s2_inhand_reorient,s3_blind_insertion,s6_vbd_cup_stack,s7_vbd_blind_ball_grasp --expected-dof 26
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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

EXPECTED_VIDEOS = ("head.mp4", "wrist_left.mp4", "wrist_right.mp4")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify VTLA-Bench dataset layout and trajectory contracts.")
    ap.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    ap.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Comma-separated task slugs to verify (default: all 7 S1-S7 tasks, or tasks present in index.json if --from-index).",
    )
    ap.add_argument("--min-episodes", type=int, default=50, help="Minimum episodes per task for OK status.")
    ap.add_argument("--expected-dof", type=int, default=0, help="Expected state/action DoF (26 for O6, 46 for L20, 0=auto).")
    ap.add_argument("--check-videos", action="store_true", help="Verify all 3 camera MP4 files exist and are non-empty.")
    args = ap.parse_args()

    root: Path = args.data_root
    if not root.is_dir():
        print(f"[FAIL] Dataset directory not found: {root}")
        return 1
    if not any((root / t).is_dir() for t in EXPECTED_TASKS) and (root / "o6").is_dir():
        root = root / "o6"
        print(f"[INFO] Auto-selected O6 cohort subdirectory: {root}")

    if args.tasks.strip():
        target_tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    else:
        target_tasks = EXPECTED_TASKS

    index_path = root / "index.json"
    detected_dof = args.expected_dof
    if index_path.is_file():
        idx_doc = json.loads(index_path.read_text(encoding="utf-8"))
        stats = idx_doc.get("stats", {})
        if "state_mean" in stats:
            stat_dof = len(stats["state_mean"])
            if detected_dof and stat_dof != detected_dof:
                print(f"[FAIL] index.json stats DoF={stat_dof} != expected {detected_dof}")
                return 1
            detected_dof = stat_dof
        emb = idx_doc.get("embodiment", "ar508_l20_bimanual.v1" if detected_dof == 46 else "unknown")
        print(f"[INFO] index.json: embodiment={emb}, episodes={len(idx_doc.get('episodes', []))}, dof={detected_dof}")

    total_eps = 0
    ok = True
    for task in target_tasks:
        tdir = root / task
        if not tdir.is_dir():
            print(f"[MISS] {task}: directory not found (did you unzip {task}.zip?)")
            ok = False
            continue
        metas = sorted(tdir.glob("*/meta.json"))
        total_eps += len(metas)
        sample_frames = 0
        sample_dof = 0
        sample_tac = None
        if metas:
            ep_dir = metas[0].parent
            doc = json.loads(metas[0].read_text(encoding="utf-8"))
            sample_frames = int(doc.get("n_frames", 0))
            npz_path = ep_dir / "traj.npz"
            if npz_path.is_file():
                d = np.load(npz_path)
                st = d["state"]
                ac = d["action"]
                tc = d["tactile"]
                sample_dof = int(st.shape[-1])
                sample_tac = tuple(tc.shape[1:])
                if detected_dof and sample_dof != detected_dof:
                    print(f"[FAIL] {task}: state DoF={sample_dof} != expected {detected_dof}")
                    ok = False
                if st.shape != ac.shape:
                    print(f"[FAIL] {task}: state shape {st.shape} != action shape {ac.shape}")
                    ok = False
                if not (np.isfinite(st).all() and np.isfinite(ac).all()):
                    print(f"[FAIL] {task}: non-finite values in traj.npz")
                    ok = False
            if args.check_videos:
                for vf in EXPECTED_VIDEOS:
                    vp = ep_dir / vf
                    if not vp.is_file() or vp.stat().st_size == 0:
                        print(f"[FAIL] {task}: missing or empty video {vp}")
                        ok = False
        status = "OK" if len(metas) >= args.min_episodes else "WARN"
        print(
            f"[{status:4s}] {task:26s}: {len(metas):3d} episodes "
            f"(sample n_frames={sample_frames}, dof={sample_dof}, tactile={sample_tac})"
        )
    print(f"Total verified episodes: {total_eps}")
    return 0 if ok and total_eps > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
