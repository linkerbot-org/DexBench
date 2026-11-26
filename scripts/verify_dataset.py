#!/usr/bin/env python3
"""Verify a locally downloaded VTLA-Bench dataset directory (S1-S7, 350 episodes).

Usage:
    python3 scripts/verify_dataset.py --data-root ./vtla_data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPECTED_TASKS = (
    "s1_grasp_slip_recovery",
    "s2_inhand_reorient",
    "s3_blind_insertion",
    "s4_bimanual_screw",
    "s5_tactile_handover",
    "s6_vbd_cup_stack",
    "s7_vbd_blind_ball_grasp",
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify downloaded VTLA-Bench dataset layout.")
    ap.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    args = ap.parse_args()

    root: Path = args.data_root
    if not root.is_dir():
        print(f"[FAIL] Dataset directory not found: {root}")
        return 1

    total_eps = 0
    ok = True
    for task in EXPECTED_TASKS:
        tdir = root / task
        if not tdir.is_dir():
            print(f"[MISS] {task}: directory not found (did you unzip {task}.zip?)")
            ok = False
            continue
        metas = sorted(tdir.glob("*/meta.json"))
        total_eps += len(metas)
        sample_frames = 0
        if metas:
            doc = json.loads(metas[0].read_text(encoding="utf-8"))
            sample_frames = int(doc.get("n_frames", 0))
        status = "OK" if len(metas) >= 50 else "WARN"
        print(f"[{status:4s}] {task:26s}: {len(metas):3d} episodes (sample n_frames={sample_frames})")
    print(f"Total verified episodes: {total_eps}")
    return 0 if ok and total_eps > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
