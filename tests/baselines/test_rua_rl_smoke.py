"""Smoke and security regression tests for baselines/rua_rl/ reference controllers."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

RUA_RL_DIR = Path(__file__).resolve().parents[2] / "baselines" / "rua_rl"


@pytest.fixture(autouse=True)
def _add_rua_rl_to_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(RUA_RL_DIR))


def test_step0_rgb_localizers_handle_blank_and_stretched_frames() -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")

    s2_vis = importlib.import_module("s2_vis")
    s3_vis = importlib.import_module("s3_vis")
    s4_vis = importlib.import_module("s4_vis")
    s5_vis = importlib.import_module("s5_vis")
    s6_vis = importlib.import_module("s6_vis")

    blank_384 = np.zeros((384, 384, 3), dtype=np.uint8)
    r2 = s2_vis.localize_prism_and_tray_from_head_rgb(blank_384)
    assert set(r2.keys()) == {"p_dx", "p_dy", "t_dx", "t_dy"}
    assert all(v == 0.0 for v in r2.values())

    r3 = s3_vis.localize_peg_and_socket_from_head_rgb(blank_384)
    assert {"peg_dx", "peg_dy", "sock_dx", "sock_dy"} <= set(r3.keys())
    assert r3["peg_dx"] == 0.0 and r3["sock_dx"] == 0.0

    r4 = s4_vis.localize_jar_from_head_rgb(blank_384)
    assert r4 == {"dx": 0.0, "dy": 0.0}

    r5 = s5_vis.localize_item_and_bin_from_head_rgb(blank_384)
    assert r5 == {"item_dx": 0.0, "item_dy": 0.0, "bin_dx": 0.0, "bin_dy": 0.0}

    r6 = s6_vis.localize_cups_from_head_rgb(blank_384)
    assert {"adx", "ady", "bdx", "bdy"} <= set(r6.keys())
    assert r6["adx"] == 0.0 and r6["bdx"] == 0.0


def test_rua_rl_server_prompt_router_and_msgpack_safety() -> None:
    pytest.importorskip("aiohttp")
    pytest.importorskip("websockets")

    # Import explicitly by file path to avoid colliding with baselines/rua/server.py
    spec = importlib.util.spec_from_file_location("rua_rl_server", RUA_RL_DIR / "server.py")
    assert spec is not None and spec.loader is not None
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)

    assert srv.route_task("Gently grasp the aluminum can and arrest slip under load impulse.") == "s1_grasp_slip_recovery"
    assert srv.route_task("Reorient the prism in-hand by +90 degrees with palm facing downward.") == "s2_inhand_reorient"
    assert srv.route_task("Under full camera blackout, seat the peg via blind insertion.") == "s3_blind_insertion"
    assert srv.route_task("Hold the unfixed bottle and unscrew the bottle cap.") == "s4_bimanual_screw"
    assert srv.route_task("Perform mid-air handover with bilateral tactile contact.") == "s5_tactile_handover"
    assert srv.route_task("Nest one deformable cup into the other craft cup.") == "s6_vbd_cup_stack"
    assert srv.route_task("Reach through the curtain into the opaque bin and grasp the therapy ball.") == "s7_vbd_blind_ball_grasp"
    assert srv.route_task("unrelated task prompt") == "unknown"

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    packed = srv.packb({"x": arr})
    unpacked = srv.unpackb(packed)["x"]
    assert unpacked.flags.writeable
    np.testing.assert_array_equal(unpacked, arr)

    bad_payload = {b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "|O", b"shape": (1,)}
    with pytest.raises(ValueError, match="Unsupported"):
        srv._unpack_array(bad_payload)


def test_s4_and_s6_controllers_step_with_synthetic_checkpoints(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    s4_ctrl = importlib.import_module("s4_controller")
    s6_ctrl = importlib.import_module("s6_controller")

    coords = [-0.02, 0.0, 0.02]
    T = 10
    torch.save({"u_nom": torch.zeros((T, 26), dtype=torch.float32)}, tmp_path / "u_nom_s4.pt")
    torch.save(
        {
            "coords": coords,
            "dq_grid_L": torch.zeros((3, 3, T, 7), dtype=torch.float32),
            "dq_grid_R": torch.zeros((3, 3, T, 7), dtype=torch.float32),
            "w_L": torch.ones((T,), dtype=torch.float32),
            "w_R": torch.ones((T,), dtype=torch.float32),
        },
        tmp_path / "vis_ik_grid_s4.pt",
    )

    s4 = s4_ctrl.S4BimanualSkillBackend(tmp_path).new_episode()
    obs = {
        "observation.state": np.zeros(26, dtype=np.float32),
        "observation.images.head_left": np.zeros((384, 384, 3), dtype=np.uint8),
        "observation.tactile.left": np.zeros((5, 10, 4), dtype=np.uint8),
        "observation.tactile.right": np.zeros((5, 10, 4), dtype=np.uint8),
    }
    act4 = s4.step(obs)
    assert act4.shape == (26,) and np.isfinite(act4).all()

    torch.save({"u_nom": torch.zeros((T, 26), dtype=torch.float32)}, tmp_path / "u_nom_s6.pt")
    torch.save(
        {
            "coords": coords,
            "dq_grid_L": torch.zeros((3, 3, T, 7), dtype=torch.float32),
            "dq_grid_R": torch.zeros((3, 3, T, 7), dtype=torch.float32),
            "w_a_R": torch.ones((T,), dtype=torch.float32),
            "w_b_R_x": torch.ones((T,), dtype=torch.float32),
            "w_b_L_x": torch.ones((T,), dtype=torch.float32),
            "w_b_L_y": torch.ones((T,), dtype=torch.float32),
        },
        tmp_path / "vis_ik_grid_s6.pt",
    )
    s6 = s6_ctrl.S6BimanualSkillBackend(tmp_path).new_episode()
    act6 = s6.step(obs)
    assert act6.shape == (26,) and np.isfinite(act6).all()
