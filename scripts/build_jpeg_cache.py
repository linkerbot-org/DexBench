#!/usr/bin/env python3
"""Build pre-extracted per-episode JPEG pack caches (`frames.jpack` + `offsets.npy`)
for high-throughput `--jpeg-cache-dir` training in `train_act_touch.py` and `train_smolvla_touch.py`.

Output layout per episode `<cache_dir>/<rel_dir>/`:
  - `frames.jpack`: concatenated raw JPEG blobs for (head, wrist_left, wrist_right) x T frames
  - `offsets.npy` : int64 array of shape (3, T, 2) storing [byte_offset, byte_length]

Usage:
  python3 scripts/build_jpeg_cache.py --data-root ./vtla_data --cache-dir ./vtla_data/.jpeg_cache --workers 8
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image

CAMERAS = ("head", "wrist_left", "wrist_right")


def _pack_one_episode(job: tuple[str, str, str, int, int]) -> str:
    data_root_s, cache_dir_s, rel_dir, image_size, quality = job
    ep_dir = Path(data_root_s) / rel_dir
    out_dir = Path(cache_dir_s) / rel_dir
    off_path = out_dir / "offsets.npy"
    jpack_path = out_dir / "frames.jpack"
    if off_path.is_file() and jpack_path.is_file():
        return rel_dir

    with np.load(ep_dir / "traj.npz", allow_pickle=False) as traj:
        T = int(traj["state"].shape[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros((len(CAMERAS), T, 2), dtype=np.int64)
    cursor = 0

    tmp_jpack = out_dir / "frames.jpack.tmp"
    with open(tmp_jpack, "wb") as jf:
        for ci, cam in enumerate(CAMERAS):
            blobs: list[bytes] = []
            with av.open(str(ep_dir / f"{cam}.mp4")) as container:
                for frame in container.decode(video=0):
                    if len(blobs) >= T:
                        break
                    arr = frame.to_ndarray(format="rgb24")
                    im = Image.fromarray(arr)
                    if image_size > 0 and im.size != (image_size, image_size):
                        im = im.resize((image_size, image_size), Image.BILINEAR)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=quality)
                    blobs.append(buf.getvalue())
            if not blobs:
                raise RuntimeError(f"Empty video stream: {ep_dir / f'{cam}.mp4'}")
            while len(blobs) < T:
                blobs.append(blobs[-1])
            for t, raw in enumerate(blobs[:T]):
                ln = len(raw)
                jf.write(raw)
                offsets[ci, t, 0] = cursor
                offsets[ci, t, 1] = ln
                cursor += ln

    tmp_jpack.replace(jpack_path)
    tmp_off = out_dir / "offsets.tmp.npy"
    with open(tmp_off, "wb") as of:
        np.save(of, offsets)
    tmp_off.replace(off_path)
    return rel_dir


def resolve_data_root_and_cache_dir(
    data_root: Path, cache_dir: Path | None
) -> tuple[Path, Path, Path]:
    """Resolve dataset root (auto-selecting ``o6/`` when top-level ``index.json`` is absent)."""

    resolved_root = data_root
    idx_path = resolved_root / "index.json"
    if not idx_path.is_file() and (resolved_root / "o6" / "index.json").is_file():
        resolved_root = resolved_root / "o6"
        idx_path = resolved_root / "index.json"
        print(
            f"[build_jpeg_cache] Auto-selected O6 cohort subdirectory: {resolved_root}",
            flush=True,
        )
    if not idx_path.is_file():
        raise SystemExit(f"index.json not found under {data_root}")
    resolved_cache = cache_dir if cache_dir is not None else (resolved_root / ".jpeg_cache")
    return resolved_root, idx_path, resolved_cache


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build JPEG pack cache for ACT / SmolVLA training.")
    ap.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Output cache directory (default: <resolved-data-root>/.jpeg_cache)",
    )
    ap.add_argument(
        "--image-size",
        type=int,
        default=384,
        help="Target square RGB size (0 = keep original frame size)",
    )
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality (1-95)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    data_root, idx_path, cache_dir = resolve_data_root_and_cache_dir(
        args.data_root, args.cache_dir
    )
    episodes = json.loads(idx_path.read_text(encoding="utf-8"))["episodes"]
    jobs = [
        (str(data_root), str(cache_dir), ep["rel_dir"], args.image_size, args.quality)
        for ep in episodes
    ]
    if not jobs:
        return 0

    t0 = time.perf_counter()
    done = 0
    if args.workers <= 1:
        for jb in jobs:
            _ = _pack_one_episode(jb)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(
                    f"[build_jpeg_cache] {done}/{len(jobs)} episodes ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_pack_one_episode, jb) for jb in jobs]
            for fut in as_completed(futs):
                _ = fut.result()
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    print(
                        f"[build_jpeg_cache] {done}/{len(jobs)} episodes ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
