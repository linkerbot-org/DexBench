#!/usr/bin/env python3
"""Verify a local VTLA-Bench dataset directory (L20 46-DoF, O6 26-DoF, or O30 54-DoF).

Usage:
    python3 scripts/verify_dataset.py --data-root ./vtla_data
    python3 scripts/verify_dataset.py --data-root ./vtla_o6_data --expected-dof 26 --from-index
    python3 scripts/verify_dataset.py --data-root ./vtla_o30_data --expected-dof 54 --from-index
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
SHORT_TO_SLUG = {f"s{i}": slug for i, slug in enumerate(EXPECTED_TASKS, start=1)}
EXPECTED_VIDEOS = ("head.mp4", "wrist_left.mp4", "wrist_right.mp4")
VALID_TACTILE_BY_DOF: dict[int, tuple[tuple[int, ...], ...]] = {
    13: ((5, 10, 4),),
    26: ((5, 10, 4), (2, 5, 10, 4)),
    46: ((5, 12, 6), (2, 5, 12, 6)),
    54: ((5, 10, 7), (2, 5, 10, 7)),
}
EMBODIMENT_DOFS: dict[str, int] = {
    "ar508_o6_right.v1": 13,
    "ar508_o6_bimanual.v1": 26,
    "ar508_l20_bimanual.v1": 46,
    "ar508_o30_bimanual.v1": 54,
}


def _resolve_task_name(raw: str, root: Path) -> str:
    slug = SHORT_TO_SLUG.get(raw.strip().lower(), raw.strip())
    if (root / slug).is_dir():
        return slug
    if (root / raw.strip()).is_dir():
        return raw.strip()
    return slug


def _derive_tasks_from_index(idx_doc: dict[str, Any], root: Path) -> tuple[str, ...]:
    seen: list[str] = []
    for raw in idx_doc.get("tasks") or []:
        name = _resolve_task_name(str(raw), root)
        if name and name not in seen:
            seen.append(name)
    for ep in idx_doc.get("episodes") or []:
        if not isinstance(ep, dict):
            continue
        raw = ep.get("task_id") or ep.get("task")
        if not raw and isinstance(ep.get("rel_dir"), str) and ep["rel_dir"]:
            raw = Path(ep["rel_dir"]).parts[0]
        if raw:
            name = _resolve_task_name(str(raw), root)
            if name and name not in seen:
                seen.append(name)
    return tuple(seen)


def _discover_metas(tdir: Path) -> list[Path]:
    found = [p for p in sorted(tdir.glob("*/meta.json")) if p.parent.name != "episodes"]
    nested = tdir / "episodes"
    if nested.is_dir():
        found.extend(sorted(nested.glob("*/meta.json")))
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify VTLA-Bench dataset layout and trajectory contracts.")
    ap.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    ap.add_argument("--tasks", type=str, default="", help="Comma-separated task slugs to verify.")
    ap.add_argument("--from-index", action="store_true", help="Derive target tasks from index.json.")
    ap.add_argument("--min-episodes", type=int, default=50, help="Minimum episodes per task.")
    ap.add_argument("--allow-partial", action="store_true", help="Warn instead of fail when < min-episodes (still fails at 0).")
    ap.add_argument("--expected-dof", type=int, default=0, help="Expected state/action DoF (13/26 for O6, 46 for L20, 54 for O30, 0=auto).")
    ap.add_argument("--check-videos", action="store_true", help="Verify all 3 camera MP4 files exist and are non-empty.")
    args = ap.parse_args(argv)

    root: Path = args.data_root
    if not root.is_dir():
        print(f"[FAIL] Dataset directory not found: {root}")
        return 1
    if not any((root / t).is_dir() for t in EXPECTED_TASKS):
        for cohort in ("o30", "o6"):
            if (root / cohort).is_dir():
                root = root / cohort
                print(f"[INFO] Auto-selected {cohort.upper()} cohort subdirectory: {root}")
                break

    index_path = root / "index.json"
    idx_doc: dict[str, Any] | None = None
    detected_dof = args.expected_dof
    if index_path.is_file():
        idx_doc = json.loads(index_path.read_text(encoding="utf-8"))
        emb = idx_doc.get("embodiment")
        if isinstance(emb, str) and emb in EMBODIMENT_DOFS:
            emb_dof = EMBODIMENT_DOFS[emb]
            if detected_dof and emb_dof != detected_dof:
                print(f"[FAIL] index.json embodiment {emb} (DoF={emb_dof}) != expected {detected_dof}")
                return 1
            detected_dof = emb_dof
        stats = idx_doc.get("stats") or {}
        if "state_mean" in stats:
            if not isinstance(stats["state_mean"], list) or not stats["state_mean"]:
                print("[FAIL] index.json stats.state_mean must be a non-empty list")
                return 1
            stat_dof = len(stats["state_mean"])
            if detected_dof and stat_dof != detected_dof:
                print(f"[FAIL] index.json stats DoF={stat_dof} != expected {detected_dof}")
                return 1
            detected_dof = stat_dof
        print(f"[INFO] index.json: embodiment={emb or 'unknown'}, episodes={len(idx_doc.get('episodes', []))}, dof={detected_dof}")

    if args.tasks.strip():
        target_tasks = tuple(_resolve_task_name(t, root) for t in args.tasks.split(",") if t.strip())
    elif args.from_index:
        if idx_doc is None:
            print(f"[FAIL] --from-index specified but index.json not found under {root}")
            return 1
        target_tasks = _derive_tasks_from_index(idx_doc, root)
        if not target_tasks:
            print(f"[FAIL] --from-index found no tasks in {index_path}")
            return 1
    else:
        target_tasks = EXPECTED_TASKS

    total_eps = 0
    ok = True
    for task in target_tasks:
        tdir = root / task
        if not tdir.is_dir():
            print(f"[MISS] {task}: directory not found (did you unzip {task}.zip?)")
            ok = False
            continue
        metas = _discover_metas(tdir)
        total_eps += len(metas)
        task_ok = True
        sample_frames = sample_dof = 0
        sample_tac = None

        if not metas:
            print(f"[FAIL] {task}: no episodes found")
            ok = False
            continue

        for idx, meta_path in enumerate(metas):
            ep_dir = meta_path.parent
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            npz_path = ep_dir / "traj.npz"
            if not npz_path.is_file():
                print(f"[FAIL] {task}/{ep_dir.name}: missing traj.npz")
                task_ok = False
                continue
            with np.load(npz_path, allow_pickle=False) as d:
                st, ac, tc = d["state"], d["action"], d["tactile"]
                if st.ndim != 2 or ac.ndim != 2 or st.shape != ac.shape or st.shape[0] <= 0:
                    print(f"[FAIL] {task}/{ep_dir.name}: invalid state/action shape {st.shape} vs {ac.shape}")
                    task_ok = False
                    continue
                ep_frames, ep_dof = int(st.shape[0]), int(st.shape[-1])
                ep_tac = tuple(tc.shape[1:])
                if detected_dof and ep_dof != detected_dof:
                    print(f"[FAIL] {task}/{ep_dir.name}: state DoF={ep_dof} != expected {detected_dof}")
                    task_ok = False
                elif not detected_dof:
                    detected_dof = ep_dof
                if tc.shape[0] != ep_frames:
                    print(f"[FAIL] {task}/{ep_dir.name}: tactile length {tc.shape[0]} != state length {ep_frames}")
                    task_ok = False
                valid_grids = VALID_TACTILE_BY_DOF.get(detected_dof or ep_dof)
                if valid_grids and ep_tac not in valid_grids:
                    print(f"[FAIL] {task}/{ep_dir.name}: tactile grid {ep_tac} not in {valid_grids}")
                    task_ok = False
                if tc.dtype.kind not in ("u", "i") or (tc.size > 0 and (int(tc.min()) < 0 or int(tc.max()) > 255)):
                    print(f"[FAIL] {task}/{ep_dir.name}: tactile counts must be integers in [0, 255]")
                    task_ok = False
                if not (np.isfinite(st).all() and np.isfinite(ac).all()):
                    print(f"[FAIL] {task}/{ep_dir.name}: non-finite values in traj.npz")
                    task_ok = False
            if "n_frames" in doc:
                meta_frames = doc["n_frames"]
                if isinstance(meta_frames, bool) or not isinstance(meta_frames, int) or meta_frames != ep_frames:
                    print(f"[FAIL] {task}/{ep_dir.name}: meta.json n_frames={meta_frames!r} != traj.npz {ep_frames}")
                    task_ok = False
            if args.check_videos:
                for vf in EXPECTED_VIDEOS:
                    vp = ep_dir / vf
                    if not vp.is_file() or vp.stat().st_size == 0:
                        print(f"[FAIL] {task}/{ep_dir.name}: missing or empty video {vp}")
                        task_ok = False
            if idx == 0:
                sample_frames, sample_dof, sample_tac = ep_frames, ep_dof, ep_tac

        if len(metas) < args.min_episodes:
            if args.allow_partial:
                status = "WARN" if task_ok else "FAIL"
            else:
                status = "FAIL"
                task_ok = False
        else:
            status = "OK" if task_ok else "FAIL"
        if not task_ok:
            ok = False
        print(
            f"[{status:4s}] {task:28s} | episodes={len(metas):3d} | "
            f"sample_frames={sample_frames:4d} | dof={sample_dof:2d} | tactile={sample_tac}"
        )

    print(f"\nTotal verified episodes: {total_eps} across {len(target_tasks)} tasks (DoF={detected_dof})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
