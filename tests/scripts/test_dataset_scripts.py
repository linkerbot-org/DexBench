"""Tests for scripts/verify_dataset.py, generate_stages_json.py, and build_jpeg_cache.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_episode(ep_dir: Path, *, T: int = 5, dof: int = 26, tac_val: int = 10, n_frames: int | None = 5) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    meta = {"episode_id": ep_dir.name}
    if n_frames is not None:
        meta["n_frames"] = n_frames
    (ep_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    grid = (2, 5, 10, 4) if dof == 26 else (2, 5, 12, 6)
    np.savez(
        ep_dir / "traj.npz",
        state=np.zeros((T, dof), dtype=np.float32),
        action=np.zeros((T, dof), dtype=np.float32),
        tactile=np.full((T, *grid), tac_val, dtype=np.int16 if tac_val < 0 else np.uint8),
    )


def test_verify_dataset_checks_all_episodes_from_index_and_tactile_range(tmp_path: Path) -> None:
    verify = _load("verify_dataset")
    root = tmp_path / "o6"
    _make_episode(root / "s1_grasp_slip_recovery" / "ep0", dof=26)
    _make_episode(root / "s1_grasp_slip_recovery" / "ep1", dof=26)
    (root / "index.json").write_text(
        json.dumps({"embodiment": "ar508_o6_bimanual.v1", "episodes": [{"task_id": "S1", "rel_dir": "s1_grasp_slip_recovery/ep0"}]}),
        encoding="utf-8",
    )
    assert verify.main(["--data-root", str(tmp_path), "--from-index", "--min-episodes", "2"]) == 0

    # Corrupt second episode (previously missed when only metas[0] was checked)
    _make_episode(root / "s1_grasp_slip_recovery" / "ep1", dof=26, tac_val=-1)
    assert verify.main(["--data-root", str(tmp_path), "--from-index", "--min-episodes", "2"]) == 1

    # Strict --min-episodes vs --allow-partial
    _make_episode(root / "s1_grasp_slip_recovery" / "ep1", dof=26, tac_val=5)
    assert verify.main(["--data-root", str(tmp_path), "--from-index", "--min-episodes", "5"]) == 1
    assert verify.main(["--data-root", str(tmp_path), "--from-index", "--min-episodes", "5", "--allow-partial"]) == 0


def test_generate_stages_json_discovers_partial_tasks_and_sorts_milestones(tmp_path: Path) -> None:
    gen = _load("generate_stages_json")
    ep = tmp_path / "s6_vbd_cup_stack" / "ep0"
    _make_episode(ep, T=10, dof=46, n_frames=10)
    (ep / "audit.json").write_text(
        json.dumps({"checks": [{"name": "lift", "time_s": 0.06}, {"name": "grasp", "time_s": 0.02}]}),
        encoding="utf-8",
    )
    # Create an empty o6 dir alongside s6 to confirm s6 is NOT misrouted into o6/
    (tmp_path / "o6").mkdir()
    found = gen.discover_episode_dirs(tmp_path)
    assert found == [ep]
    assert gen.main([str(tmp_path)]) == 0
    stages = json.loads((ep / "stages.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in stages["stages"]] == ["grasp", "lift"]


def test_build_jpeg_cache_resolves_o6_root_and_writes_atomically(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    pytest.importorskip("PIL.Image")
    cache_mod = _load("build_jpeg_cache")

    o6_root = tmp_path / "o6"
    ep = o6_root / "s1_grasp_slip_recovery" / "ep0"
    _make_episode(ep, T=2, dof=26, n_frames=2)
    for cam in cache_mod.CAMERAS:
        with av.open(str(ep / f"{cam}.mp4"), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
            for _ in range(2):
                frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 80, dtype=np.uint8), format="rgb24")
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
    (o6_root / "index.json").write_text(
        json.dumps({"episodes": [{"rel_dir": "s1_grasp_slip_recovery/ep0"}]}),
        encoding="utf-8",
    )

    assert cache_mod.main(["--data-root", str(tmp_path), "--image-size", "32", "--workers", "1"]) == 0
    out_dir = o6_root / ".jpeg_cache" / "s1_grasp_slip_recovery" / "ep0"
    assert (out_dir / "frames.jpack").is_file()
    offsets = np.load(out_dir / "offsets.npy")
    assert offsets.shape == (3, 2, 2)
    assert not (out_dir / "offsets.tmp.npy").exists()
