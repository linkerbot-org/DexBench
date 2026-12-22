"""Smoke and security regression tests for baselines/rua_rl/l20/ (46-DoF L20) controllers."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

RUA_RL_DIR = Path(__file__).resolve().parents[2] / "baselines" / "rua_rl"
L20_DIR = RUA_RL_DIR / "l20"


@pytest.fixture(autouse=True)
def _add_l20_to_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(RUA_RL_DIR))
    monkeypatch.syspath_prepend(str(L20_DIR))


def test_l20_kinematics_fk_ik_and_wrist_offset() -> None:
    l20_kin_mod = importlib.import_module("l20_kinematics")
    o6_kin_mod = importlib.import_module("kinematics")

    l20_kin = l20_kin_mod.DualArmL20Kinematics()
    o6_kin = o6_kin_mod.DualArmO6Kinematics()

    for side in ("left", "right"):
        arm = l20_kin.arm(side)
        q_zero = np.zeros(7, dtype=np.float64)
        p_l20, r_l20 = l20_kin.fk(side, q_zero)
        p_o6, _ = o6_kin.fk(side, q_zero)
        # L20 flange z=0.096 m vs O6 flange z=0.1185 m -> exact 22.5 mm distance along link7 Z
        assert np.isclose(np.linalg.norm(p_o6 - p_l20), 0.0225, atol=1e-4)

        mid = 0.5 * (arm.lower + arm.upper)
        q_tgt = np.clip(mid + np.array([0.1, -0.15, 0.1, -0.2, 0.05, 0.15, -0.1]), arm.lower + 0.1, arm.upper - 0.1)
        pt, rt = l20_kin.fk(side, q_tgt)
        q_sol, pos_err, rot_err = arm.solve_ik(q_tgt + 0.03, pt, rt, max_iters=60)
        assert q_sol.shape == (7,) and np.isfinite(q_sol).all()
        assert pos_err < 2e-3 and rot_err < 2e-2


def test_l20_s1_vis_blank_frame() -> None:
    pytest.importorskip("scipy")
    s1_vis = importlib.import_module("l20_s1_vis")
    res = s1_vis.localize_can_and_pad_from_head_rgb(np.zeros((384, 384, 3), dtype=np.uint8))
    assert set(res.keys()) == {"dx_can", "dy_can", "dx_pad", "dy_pad", "lid_px", "pad_px"}
    assert res["dx_can"] == 0.0 and res["dx_pad"] == 0.0


def test_l20_common_and_skills_and_server_msgpack_safety(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("websockets")

    common = importlib.import_module("l20_common")
    tac = np.zeros((5, 12, 6), dtype=np.uint8)
    tac[0, 5, 3] = 25
    feat = common.tactile_features_from_grid_l20_np(tac)
    assert feat.shape == (20,) and np.isfinite(feat).all()
    assert feat[5] == 1.0 and feat[6] == 0.0

    z23 = torch.zeros((1, 23))
    z46 = torch.zeros((1, 46))
    zt = torch.zeros((1, 20))
    step = torch.tensor([0])
    assert common.build_single_arm_l20_actor_obs(z23, z23, z23, z23, z23, zt, zt, step).shape == (1, 149)
    assert common.build_bimanual_l20_actor_obs(z46, z46, z46, z46, z46, zt, zt, zt, zt, step).shape == (1, 297)

    spec = importlib.util.spec_from_file_location("rua_rl_l20_server", L20_DIR / "l20_server.py")
    assert spec is not None and spec.loader is not None
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)

    assert srv.route_task("Gently grasp the aluminum can and arrest slip.") == "s1_grasp_slip_recovery"
    assert srv.route_task("Perform mid-air handover with bilateral tactile contact.") == "s5_tactile_handover"
    assert srv.route_task("Nest one deformable cup into the other craft cup.") == "s6_vbd_cup_stack"
    assert srv.route_task("Reach through the curtain into the opaque bin and grasp the therapy ball.") == "s7_vbd_blind_ball_grasp"
    assert srv.route_task("other") == "unknown"

    arr = np.arange(8, dtype=np.float32)
    unp = srv.unpackb(srv.packb({"x": arr}))["x"]
    assert unp.flags.writeable
    np.testing.assert_array_equal(unp, arr)
    with pytest.raises(ValueError, match="Unsupported"):
        srv._unpack_array({b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "|O", b"shape": (1,)})

    # Synthetic L20 S1/S5/S6 + real S7 blind-ball skill stepping
    coords = [-0.02, 0.0, 0.02]
    T = 10
    torch.save({"u_nom": torch.zeros((T, 23), dtype=torch.float32)}, tmp_path / "u_nom_s1_l20.pt")
    torch.save({"coords": coords, "dq_grid": torch.zeros((3, 3, T, 7)), "w_can": torch.ones((T,)), "w_pad": torch.ones((T,))}, tmp_path / "vis_ik_grid_s1_l20.pt")
    torch.save({"u_nom": torch.zeros((T, 46), dtype=torch.float32)}, tmp_path / "u_nom_s5_l20.pt")
    torch.save({"coords": coords, "dq_grid_L": torch.zeros((3, 3, T, 7)), "dq_grid_R": torch.zeros((3, 3, T, 7)), "w_item_L": torch.ones((T,)), "w_bin_R": torch.ones((T,))}, tmp_path / "vis_ik_grid_s5_l20.pt")
    torch.save({"u_nom": torch.zeros((T, 46), dtype=torch.float32)}, tmp_path / "u_nom_s6_l20.pt")
    torch.save({"coords": coords, "dq_grid_L": torch.zeros((3, 3, T, 7)), "dq_grid_R": torch.zeros((3, 3, T, 7)), "w_a_R": torch.ones((T,)), "w_b_R_x": torch.ones((T,)), "w_b_L_x": torch.ones((T,)), "w_b_L_y": torch.ones((T,))}, tmp_path / "vis_ik_grid_s6_l20.pt")

    app = srv.L20ServerApp(tmp_path, None, None, "cpu")
    obs = {
        "observation.state": np.zeros(46, dtype=np.float32),
        "observation.images.head_left": np.zeros((384, 384, 3), dtype=np.uint8),
        "observation.tactile.left": np.zeros((5, 12, 6), dtype=np.uint8),
        "observation.tactile.right": np.zeros((5, 12, 6), dtype=np.uint8),
    }
    for backend in (app.s1, app.s5, app.s6, app.s7):
        assert backend is not None
        act = backend.new_episode().step(obs)
        assert act.shape == (46,) and np.isfinite(act).all()
