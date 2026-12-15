"""Tests for scripts/tactile_perturb_proxy.py delay, dropout, reset, and JPEG handling."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("msgpack")
pytest.importorskip("websockets")

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "tactile_perturb_proxy.py"
_SPEC = importlib.util.spec_from_file_location("tactile_perturb_proxy", _SCRIPT)
assert _SPEC and _SPEC.loader
proxy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(proxy)


def _tac_obs(val: int, *, step: int | None = None, reset: bool = False, ep_id: str | None = None) -> dict:
    obs: dict = {
        "observation.tactile.left": np.full((5, 10, 4), val, dtype=np.uint8),
        "observation.tactile.right": np.full((5, 10, 4), val, dtype=np.uint8),
    }
    if step is not None:
        obs["vtla.step"] = step
    if reset:
        obs["vtla.reset"] = True
    if ep_id is not None:
        obs["vtla.episode_id"] = ep_id
    return obs


def test_l2_delay_is_exact_unclamped_three_frames() -> None:
    pert = proxy.EpisodePerturber(
        mode="perturb", factor="delay", level="L2", seed=7, instance_index=0, task_id="s1_grasp_slip_recovery"
    )
    vals = [10, 20, 30, 40, 50, 60]
    outs = [int(pert.apply(_tac_obs(v, step=i))["observation.tactile.left"][0, 0, 0]) for i, v in enumerate(vals)]
    assert pert.delay_frames == 3
    assert outs[:3] == [0, 0, 0]
    assert outs[3] > 0 and outs[4] > outs[3]


def test_delay_fifo_precedes_receiver_dropout_hold() -> None:
    pert = proxy.EpisodePerturber(
        mode="perturb", factor="delay", level="L1", seed=1, instance_index=0, task_id="s1_grasp_slip_recovery"
    )
    pert.delay_frames = 2
    delivered = [
        int(pert._deliver_tactile(np.full((2, 5, 10, 4), v, dtype=np.uint8), valid)[0, 0, 0, 0])
        for v, valid in ((10, True), (20, False), (30, True), (40, True))
    ]
    # Steps 0-1 buffered -> 0; step 2 delivers frame 0 (10); step 3 frame 1 dropped -> holds 10.
    assert delivered == [0, 0, 10, 10]


def test_episode_reset_on_step_rollover_and_episode_id_change() -> None:
    pert = proxy.EpisodePerturber(
        mode="perturb", factor="delay", level="L1", seed=3, instance_index=0, task_id="s1_grasp_slip_recovery"
    )
    for i in range(4):
        pert.apply(_tac_obs(50, step=i, ep_id="ep-a"))
    assert len(pert.delay_buf) == pert.delay_frames

    # Step 0 rollover resets buffered state
    out = pert.apply(_tac_obs(50, step=0, ep_id="ep-a"))
    assert int(out["observation.tactile.left"].max()) == 0
    assert pert.step_idx == 1

    # Episode ID change resets even with non-zero step
    for i in range(1, 4):
        pert.apply(_tac_obs(50, step=i, ep_id="ep-a"))
    out2 = pert.apply(_tac_obs(50, step=5, ep_id="ep-b"))
    assert int(out2["observation.tactile.left"].max()) == 0


def test_vis_app_handles_compressed_jpeg_bytes_and_arrays() -> None:
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)).save(buf, format="JPEG")
    raw_jpg = buf.getvalue()

    pert = proxy.EpisodePerturber(
        mode="vis_app", factor="noise", level="L1", seed=1, instance_index=0, task_id="s1_grasp_slip_recovery"
    )
    out = pert.apply(
        {
            "observation.images.head": raw_jpg,
            "observation.images.wrist_right": np.full((16, 16, 3), 120, dtype=np.uint8),
        }
    )
    assert isinstance(out["observation.images.head"], bytes)
    assert out["observation.images.head"] != raw_jpg
    assert out["observation.images.wrist_right"].dtype == np.uint8
    assert out["observation.images.wrist_right"][0, 0, 0] < 120


def test_msgpack_roundtrip_returns_writable_array() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    unpacked = proxy.unpackb(proxy.packb({"a": arr}))["a"]
    assert unpacked.flags.writeable
    np.testing.assert_array_equal(unpacked, arr)
