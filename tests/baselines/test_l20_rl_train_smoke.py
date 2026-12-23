"""Unit & security regression tests for envs/l20_dex_s0_vec/ (L20 S1/S5/S6 priors & GRU Residual PPO)."""
from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
L20_VEC_DIR = REPO_ROOT / "envs" / "l20_dex_s0_vec"
RUA_RL_DIR = REPO_ROOT / "baselines" / "rua_rl"
L20_DIR = RUA_RL_DIR / "l20"


@pytest.fixture(autouse=True)
def _setup_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(RUA_RL_DIR))
    monkeypatch.syspath_prepend(str(L20_DIR))
    monkeypatch.syspath_prepend(str(L20_VEC_DIR))


def test_l20_train_seed_firewall_and_asset_root_rewriter() -> None:
    common = importlib.import_module("l20_common")
    boot = importlib.import_module("_bootstrap")

    assert common.assert_train_seed(1) == 1
    assert common.assert_train_seed(42) == 42
    assert common.assert_train_seed(19999) == 19999
    for forbidden in (0, -5, 20000, 20261, 20265, 30101):
        with pytest.raises(ValueError, match="seed"):
            common.assert_train_seed(forbidden)

    rewritten = boot.rewrite_runtime_asset_roots(
        '{"mesh": "/legacy/build/sil-source/parts/can.usd", "alt": "/opt/native-runtime-resolved/x.usd"}',
        "/workspace/deps/sil-source",
    )
    assert "/legacy/build" not in rewritten
    assert "/opt/native-runtime-resolved" not in rewritten
    assert rewritten.count("/workspace/deps/sil-source") == 2


def test_iter_public_demos_supports_episodes_subdir_and_zip(tmp_path: Path) -> None:
    boot = importlib.import_module("_bootstrap")

    # 1. <task_dir>/episodes/s1-0001 layout
    ep_dir = tmp_path / "s1_grasp_slip_recovery" / "episodes" / "s1-0001"
    ep_dir.mkdir(parents=True)
    meta = {"seed": 1001, "verdict": {"passed": True}, "layout_parameters": [1.0, 0.002, -0.001, 0.0, 0.0]}
    (ep_dir / "episode.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez(
        ep_dir / "public-state-action.npz",
        time_s=np.linspace(0.0, 1.0, 5),
        applied_joint_target_rad=np.zeros((5, 46), dtype=np.float32),
        joint_position_rad=np.zeros((5, 46), dtype=np.float32),
    )

    items_dir = list(boot.iter_public_demos(tmp_path / "s1_grasp_slip_recovery", ep_prefix="s1-", task_slug="s1_grasp_slip_recovery"))
    assert len(items_dir) == 1 and items_dir[0][0] == "s1-0001"

    # 2. Direct .zip archive layout (as downloaded from Hugging Face / ModelScope)
    zip_path = tmp_path / "s5_tactile_handover.zip"
    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        time_s=np.linspace(0.0, 1.0, 5),
        applied_joint_target_rad=np.zeros((5, 46), dtype=np.float32),
        joint_position_rad=np.zeros((5, 46), dtype=np.float32),
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("s5_tactile_handover/episodes/s5-0001/episode.json", json.dumps({"seed": 1005, "verdict": {"passed": True}}))
        zf.writestr("s5_tactile_handover/episodes/s5-0001/public-state-action.npz", npz_buf.getvalue())

    items_zip = list(boot.iter_public_demos(tmp_path, ep_prefix="s5-", task_slug="s5_tactile_handover"))
    assert len(items_zip) == 1 and items_zip[0][0] == "s5-0001"


def test_l20_prior_builders_and_ppo_ckpt_roundtrip_into_l20_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("websockets")

    b_s1 = importlib.import_module("build_l20_s1_prior")
    b_s5 = importlib.import_module("build_l20_s5_prior")
    b_s6 = importlib.import_module("build_l20_s6_prior")
    ppo_mod = importlib.import_module("l20_ppo_model")
    srv_mod = importlib.import_module("l20_server")

    # Shrink T_OUT in unit test so full 7x7 IK grids compute in < 0.3 s on CPU
    monkeypatch.setattr(b_s1, "T_OUT", 12)
    monkeypatch.setattr(b_s5, "T_OUT", 12)
    monkeypatch.setattr(b_s6, "T_OUT", 12)

    demo_base = tmp_path / "demos"
    for slug, pfx, lp in (
        ("s1_grasp_slip_recovery", "s1-0001", [1.0, 0.002, -0.002, 0.001, -0.001]),
        ("s5_tactile_handover", "s5-0001", [0.0] * 7),
        ("s6_vbd_cup_stack", "s6-0001", [0.522, 0.498, 0.518, 0.722]),
    ):
        ep = demo_base / slug / "episodes" / pfx
        ep.mkdir(parents=True)
        (ep / "episode.json").write_text(
            json.dumps({"seed": 1001, "verdict": {"passed": True}, "layout_parameters": lp}),
            encoding="utf-8",
        )
        np.savez(
            ep / "public-state-action.npz",
            time_s=np.linspace(0.0, 0.5, 8),
            applied_joint_target_rad=np.zeros((8, 46), dtype=np.float32),
            joint_position_rad=np.zeros((8, 46), dtype=np.float32),
        )

    out_dir = tmp_path / "ckpts"
    for mod, slug in ((b_s1, "s1_grasp_slip_recovery"), (b_s5, "s5_tactile_handover"), (b_s6, "s6_vbd_cup_stack")):
        monkeypatch.setattr(sys, "argv", ["prog", "--demo-root", str(demo_base / slug), "--out-dir", str(out_dir)])
        mod.main()

    # Train 1 synthetic GRU PPO gradient step for S1 (23-DoF) & S5 (46-DoF) and save best checkpoints
    for name, a_single, priv_dim, act_dim, arm_dim, c_uses_hist in (
        ("s1_l20_best.pt", 149, 36, 23, 7, True),
        ("s5_l20_best.pt", 297, 40, 46, 14, False),
    ):
        hist_len = 2
        actor_dim = hist_len * a_single
        critic_dim = (actor_dim if c_uses_hist else a_single) + priv_dim
        model = ppo_mod.L20ResidualActorCritic(
            actor_dim=actor_dim,
            critic_dim=critic_dim,
            act_dim=act_dim,
            arm_dim=arm_dim,
            hidden_dim=64,
            use_gru=True,
            gru_hidden=32,
        )
        norm_a = ppo_mod.RunningMeanStd(actor_dim)
        a_seq = torch.randn(4, 3, actor_dim)
        c_seq = torch.randn(4, 3, critic_dim)
        u_seq = torch.randn(4, 3, act_dim) * 0.1
        d_seq = torch.zeros(4, 3)
        d_seq[1, 0] = 1.0
        norm_a.update(a_seq)
        h0 = model.init_actor_hidden(3, torch.device("cpu"))
        lp, ent, val, mean_act = model.evaluate_sequences(a_seq, c_seq, u_seq, h0, d_seq)
        loss = -lp.mean() + 0.5 * val.pow(2).mean() - 0.01 * ent.mean() + 0.01 * mean_act.pow(2).mean()
        loss.backward()

        torch.save(
            {
                "embodiment": "ar508_l20_bimanual.v1",
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "actor_dim": actor_dim,
                "critic_dim": critic_dim,
                "act_dim": act_dim,
                "arm_dim": arm_dim,
                "hidden_dim": 64,
                "hist_len": hist_len,
                "use_gru": True,
                "gru_hidden": 32,
                "alpha_vec": [0.04] * act_dim,
                "ema_beta_vec": [0.2] * act_dim,
                "actor_obs_mean": norm_a.mean.detach().cpu().tolist(),
                "actor_obs_std": norm_a.std.detach().cpu().tolist(),
                "phase_clean_prior": False,
                "iteration": 1,
            },
            out_dir / name,
        )

    # Verify L20ServerApp loads both trained PPO checkpoints with weights_only=True and steps cleanly
    app = srv_mod.L20ServerApp(out_dir, out_dir / "s1_l20_best.pt", out_dir / "s5_l20_best.pt", "cpu")
    assert app.s1 is not None and app.s1.actor is not None
    assert app.s5 is not None and app.s5.actor is not None
    assert app.s6 is not None
    obs = {
        "observation.state": np.zeros(46, dtype=np.float32),
        "observation.images.head_left": np.zeros((384, 384, 3), dtype=np.uint8),
        "observation.tactile.left": np.zeros((5, 12, 6), dtype=np.uint8),
        "observation.tactile.right": np.zeros((5, 12, 6), dtype=np.uint8),
    }
    for backend in (app.s1, app.s5, app.s6, app.s7):
        ep = backend.new_episode()
        a0 = ep.step(obs)
        a1 = ep.step(obs)
        assert a0.shape == (46,) and a1.shape == (46,)
        assert np.isfinite(a0).all() and np.isfinite(a1).all()
