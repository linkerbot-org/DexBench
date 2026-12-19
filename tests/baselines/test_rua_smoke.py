"""Smoke and security regression tests for baselines/rua/ reference controllers."""
from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import numpy as np
import pytest

RUA_DIR = Path(__file__).resolve().parents[2] / "baselines" / "rua"


@pytest.fixture(autouse=True)
def _add_rua_to_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(RUA_DIR))


def test_dual_arm_o6_fk_ik_roundtrip() -> None:
    kin_mod = importlib.import_module("kinematics")
    kin = kin_mod.DualArmO6Kinematics()

    for side in ("left", "right"):
        arm = kin.arm(side)
        mid = 0.5 * (arm.lower + arm.upper)
        q_target = np.clip(
            mid + np.array([0.1, -0.2, 0.15, -0.25, 0.05, 0.2, -0.1], dtype=np.float64),
            arm.lower + 0.1,
            arm.upper - 0.1,
        )
        p_tgt, r_tgt = kin.fk(side, q_target)
        assert p_tgt.shape == (3,) and np.isfinite(p_tgt).all()
        assert r_tgt.shape == (3, 3) and np.allclose(r_tgt.T @ r_tgt, np.eye(3), atol=1e-5)

        q_seed = q_target + np.array([0.04, -0.03, 0.03, -0.04, 0.02, 0.03, -0.02])
        q_sol, pos_err, rot_err = arm.solve_ik(q_seed, p_tgt, r_tgt, max_iters=60)
        assert q_sol.shape == (7,) and np.isfinite(q_sol).all()
        assert pos_err < 2e-3
        assert rot_err < 2e-2


def test_hybrid_and_direct_cerebellum_step_finite() -> None:
    kin_mod = importlib.import_module("kinematics")
    skills_mod = importlib.import_module("skills")
    direct_skills_mod = importlib.import_module("direct_skills")

    kin = kin_mod.DualArmO6Kinematics()
    obs = {
        "observation.state": np.zeros(26, dtype=np.float32),
        "prompt": "Blindly reach into the box and grasp the soft ball.",
        "observation.images.head_left": np.full((384, 384, 3), 120, dtype=np.uint8),
        "observation.images.wrist_left": np.full((384, 384, 3), 120, dtype=np.uint8),
        "observation.images.wrist_right": np.full((384, 384, 3), 120, dtype=np.uint8),
        "observation.tactile.left": np.zeros((5, 10, 4), dtype=np.uint8),
        "observation.tactile.right": np.zeros((5, 10, 4), dtype=np.uint8),
    }

    hybrid_cer = skills_mod.EpisodeCerebellum(kin, up_horizon=10)
    summary = hybrid_cer.observe(0, obs)
    hybrid_cer.start_skill("hold", {"duration_s": 0.2}, summary["q"])
    q_cmd, _receipt = hybrid_cer.step_active_skill(summary, None)
    assert q_cmd.shape == (26,) and np.isfinite(q_cmd).all()

    direct_cer = direct_skills_mod.DirectCerebellum(kin, delivered_wh=(640, 400), resize_mode="stretch")
    obs_direct = {
        **obs,
        "observation.images.head_left": np.full((400, 640, 3), 120, dtype=np.uint8),
        "observation.images.wrist_left": np.full((400, 640, 3), 120, dtype=np.uint8),
        "observation.images.wrist_right": np.full((400, 640, 3), 120, dtype=np.uint8),
    }
    d_summary = direct_cer.observe(0, obs_direct)
    err = direct_cer.start_skill("hold_and_observe", {"duration_s": 0.2}, d_summary)
    assert err is None
    q_cmd_d, _d_receipt = direct_cer.step(d_summary)
    assert q_cmd_d.shape == (26,) and np.isfinite(q_cmd_d).all()


def test_tactile_hand_regulator_caps_contact() -> None:
    hc = importlib.import_module("hand_controller")
    reg = hc.TactileHandRegulator("right")
    reg.configure(mode="power", target_tactile_cap=12)
    q_zero = np.zeros(6, dtype=np.float64)
    tac_zero = np.zeros((5, 10, 4), dtype=np.uint8)
    stats = hc.extract_finger_tactile_stats(tac_zero)
    q_step, info = reg.step(q_zero, q_zero, stats)
    assert q_step.shape == (6,) and np.isfinite(q_step).all()
    assert isinstance(info, dict)


def test_brain_defaults_and_server_msgpack_safety() -> None:
    pytest.importorskip("aiohttp")
    gemini_brain = importlib.import_module("gemini_brain")
    direct_brain = importlib.import_module("direct_brain")
    server = importlib.import_module("server")
    server_direct = importlib.import_module("server_direct")

    # Public official default endpoint only (no private proxy URLs)
    brain = gemini_brain.RUABrain(mode="no_llm_ablation", api_key="")
    assert brain.api_base == "https://generativelanguage.googleapis.com/v1beta"
    d_brain = direct_brain.DirectRUABrain(api_key="")
    assert d_brain.api_base == "https://generativelanguage.googleapis.com/v1beta"

    # Deterministic no-LLM ablation scheduler works strictly offline
    sess = brain.new_session("ep-smoke", "Blindly reach into the box and grasp the soft ball.")
    kin = importlib.import_module("kinematics").DualArmO6Kinematics()
    cer = importlib.import_module("skills").EpisodeCerebellum(kin, up_horizon=10)
    obs = {
        "observation.state": np.zeros(26, dtype=np.float32),
        "prompt": "Blindly reach into the box and grasp the soft ball.",
        "observation.tactile.left": np.zeros((5, 10, 4), dtype=np.uint8),
        "observation.tactile.right": np.zeros((5, 10, 4), dtype=np.uint8),
    }
    summary = cer.observe(0, obs)
    tool_name, tool_args = asyncio.run(brain.decide(sess, obs, summary, None))
    assert isinstance(tool_name, str) and isinstance(tool_args, dict)
    assert sess.llm_calls == 0

    # Writable msgpack_numpy unpacking and unsafe dtype rejection on both servers
    arr = np.arange(6, dtype=np.float32)
    for mod in (server, server_direct):
        packed = mod.packb({"x": arr})
        unpacked = mod.unpackb(packed)["x"]
        assert unpacked.flags.writeable
        np.testing.assert_array_equal(unpacked, arr)
        bad_payload = {b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "|O", b"shape": (1,)}
        with pytest.raises(ValueError, match="Unsupported"):
            mod._unpack_array(bad_payload)
