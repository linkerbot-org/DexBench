"""64-env GPU-vectorized MJWarp S1 (ar508_o6_bimanual.v1) DirectRLEnv for Residual PPO.

Matches official S1O6ClosedLoopEnv physics 1:1 (2000Hz MJWarp implicitfast/elliptic,
decimation=70 linear joint interpolation, vectorized O6 mimic followers, identical actuator
torque/kp/kd & geom_solref, identical dynamic shock trigger & downward force injection),
while running at ~1,300 env steps/s on a single RTX 5080 without RTX rendering.

ZERO privileged state is ever exposed in Actor observations (`actor_obs`);
privileged physics state is exposed ONLY in `critic_obs` for Asymmetric Actor-Critic PPO.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

from bc_base import BCBasePolicy
from features import (
    ACTOR_SINGLE_DIM,
    CTRL_DT_S,
    MAX_EP_STEPS,
    RIGHT_IDX,
    RIGHT_LOWER_NP,
    RIGHT_UPPER_NP,
    assert_train_seed,
    build_actor_obs_single_torch,
    build_bc_obs_torch,
    tactile_features_from_gpu_forces,
)

# Privileged Critic feature count (never fed to Actor)
PRIV_DIM = 36

# Exact O6 distal pad geometry (right hand, matching NewtonTactileO6 + common_tactile.py)
# Finger order: 0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Pinky
_PAD_ORIG_X = (0.0028, 0.0148, 0.0148, 0.0148, 0.0148)
_PAD_ORIG_Y = (-0.0001, -0.0002, -0.0002, -0.0002, -0.0002)
_PAD_ORIG_Z = (0.0355, 0.0269, 0.0269, 0.0269, 0.0269)
_PAD_ROW_HALF = (0.5 * 0.024347, 0.5 * 0.017616, 0.5 * 0.017616, 0.5 * 0.017616, 0.5 * 0.017616)
_PAD_COL_HALF = (0.5 * 0.015365, 0.5 * 0.011402, 0.5 * 0.011402, 0.5 * 0.011402, 0.5 * 0.011402)


@wp.kernel
def _k_s1_vec_inject_fz(
    target_body_idx: wp.array(dtype=int),
    ext_fz: wp.array(dtype=float),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    w = wp.tid()
    b = target_body_idx[w]
    fz = ext_fz[w]
    if b >= 0 and fz != 0.0:
        cur = body_f[b]
        body_f[b] = wp.spatial_vector(cur[0], cur[1], cur[2] + fz, cur[3], cur[4], cur[5])


@wp.kernel
def _k_s1_vec_contacts(
    n_con: wp.array(dtype=int),
    sa_arr: wp.array(dtype=int),
    sb_arr: wp.array(dtype=int),
    normal: wp.array(dtype=wp.vec3),
    point: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.spatial_vector),
    dist: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    shape_world: wp.array(dtype=int),
    shape_body: wp.array(dtype=int),
    shape_role: wp.array(dtype=int),
    is_external: wp.array(dtype=int),
    pad_orig_x: wp.array(dtype=float),
    pad_orig_y: wp.array(dtype=float),
    pad_orig_z: wp.array(dtype=float),
    pad_row_half: wp.array(dtype=float),
    pad_col_half: wp.array(dtype=float),
    nw: int,
    f_ext_pad: wp.array2d(dtype=float),
    row_num: wp.array2d(dtype=float),
    col_num: wp.array2d(dtype=float),
    f_can_pad: wp.array2d(dtype=float),
    f_hand_total: wp.array(dtype=float),
    f_can_support: wp.array(dtype=float),
    max_pen_substep: wp.array(dtype=float),
    max_pen_step: wp.array(dtype=float),
):
    i = wp.tid()
    if i >= n_con[0]:
        return
    sa = sa_arr[i]
    sb = sb_arr[i]
    if sa < 0 or sb < 0:
        return
    wa = shape_world[sa]
    wb = shape_world[sb]
    w = wa if wa >= 0 else wb
    if w < 0 or w >= nw:
        return

    # Penetration depth (positive when penetrating, matching judge.py max_penetration_m)
    pen = wp.max(0.0, -dist[i])
    if pen > 0.0:
        wp.atomic_max(max_pen_substep, w, pen)
        wp.atomic_max(max_pen_step, w, pen)

    f_lin = wp.spatial_top(force[i])
    mag = wp.max(0.0, -wp.dot(normal[i], f_lin))
    if mag <= 0.0:
        return

    ra = shape_role[sa]
    rb = shape_role[sb]

    # 1. Public right distal pad tactile sensors (any external contact, matching NewtonTactileO6)
    pad_s = -1
    pad_f = -1
    other_s = -1
    if ra >= 2 and ra <= 6 and is_external[sb] == 1:
        pad_s = sa
        pad_f = ra - 2
        other_s = sb
    elif rb >= 2 and rb <= 6 and is_external[sa] == 1:
        pad_s = sb
        pad_f = rb - 2
        other_s = sa

    if pad_f >= 0:
        b_pad = shape_body[pad_s]
        if b_pad >= 0:
            p_loc = wp.transform_point(wp.transform_inverse(body_q[b_pad]), point[i])
            if wp.abs(p_loc[0] - pad_orig_x[pad_f]) <= 0.008:
                r_n = wp.clamp((p_loc[2] - pad_orig_z[pad_f]) / pad_row_half[pad_f], -1.0, 1.0)
                c_n = wp.clamp((p_loc[1] - pad_orig_y[pad_f]) / pad_col_half[pad_f], -1.0, 1.0)
                wp.atomic_add(f_ext_pad, w, pad_f, mag)
                wp.atomic_add(row_num, w, pad_f, mag * r_n)
                wp.atomic_add(col_num, w, pad_f, mag * c_n)

    # 2. Target can (test_can_heavy -> role == 1) physics truth for Critic & judge-aligned reward
    other_r = -1
    if ra == 1:
        other_r = rb
    elif rb == 1:
        other_r = ra

    if other_r >= 2 and other_r <= 6:
        wp.atomic_add(f_can_pad, w, other_r - 2, mag)
        wp.atomic_add(f_hand_total, w, mag)
    elif other_r == 7:
        wp.atomic_add(f_hand_total, w, mag)
    elif other_r == 8:
        wp.atomic_add(f_can_support, w, mag)


@wp.kernel
def _k_s1_vec_step_peaks(
    f_hand_total: wp.array(dtype=float),
    max_pen_substep: wp.array(dtype=float),
    max_f_hand_step: wp.array(dtype=float),
    sum_f_hand_step: wp.array(dtype=float),
    consec_f_ticks: wp.array(dtype=int),
    consec_p_ticks: wp.array(dtype=int),
    viol_f_hit: wp.array(dtype=int),
    viol_p_hit: wp.array(dtype=int),
):
    w = wp.tid()
    f = f_hand_total[w]
    if f > max_f_hand_step[w]:
        max_f_hand_step[w] = f
    sum_f_hand_step[w] = sum_f_hand_step[w] + f

    # Exact 2000Hz sustained violation parity with judge.py sustained(..., 0.05s=100 ticks)
    # Use 85 ticks (42.5ms) for a 15% safety margin inside official 50ms judge!
    if f > 35.0:
        cf = consec_f_ticks[w] + 1
        consec_f_ticks[w] = cf
        if cf >= 85:
            viol_f_hit[w] = 1
    else:
        consec_f_ticks[w] = 0

    p = max_pen_substep[w]
    if p > 0.0030:
        cp = consec_p_ticks[w] + 1
        consec_p_ticks[w] = cp
        if cp >= 85:
            viol_p_hit[w] = 1
    else:
        consec_p_ticks[w] = 0


def _quat_inv_rotate_vec(q_xyzw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v (..., 3) by inverse of unit quaternion q_xyzw (..., 4)."""
    q_xyz = q_xyzw[..., :3]
    q_w = q_xyzw[..., 3:4]
    # Inverse rotation uses -q_xyz
    neg_q = -q_xyz
    t = 2.0 * torch.cross(neg_q, v, dim=-1)
    return v + q_w * t + torch.cross(neg_q, t, dim=-1)


class S1VecResidualEnv:
    """GPU-vectorized MJWarp S1 Residual PPO training environment."""

    def __init__(
        self,
        bc_model: BCBasePolicy,
        *,
        num_envs: int = 64,
        hist_len: int = 4,
        alpha_arm: float = 0.045,
        alpha_hand: float = 0.25,
        ema_beta_arm: float = 0.15,
        ema_beta_hand: float = 0.50,
        mask_tactile: bool = False,
        vision_align: bool = False,
        vis_noise_m: float = 0.0015,
        vis_grid_path: Path | None = None,
        seed: int = 42,
        decimation: int = 70,
        max_steps: int = MAX_EP_STEPS,
    ) -> None:
        import common_sim as csim
        import s1_rollout as s1
        from pxr import Usd, UsdPhysics
        from closed_loop.envs import _install_fast_implicit_actuators
        from common_paths import SIL_ROOT, TASK_CONFIGS
        from vtla_s1_s7_eval.o6_envs import (
            _ensure_rigid_usd_from_item,
            _rewrite_sil_paths,
            _setup_isaaclab_paths,
            harden_tabletop_authority_on_stage,
            is_o6_right_hand_label,
            load_o6_joint_rows_and_followers_eval,
            resolve_o6_robot_usda,
        )

        self.num_envs = int(num_envs)
        self.hist_len = int(hist_len)
        self.decimation = int(decimation)
        self.ctrl_dt_s = float(self.decimation) / 2000.0
        self.phase_scale = self.ctrl_dt_s / float(CTRL_DT_S)
        self.max_steps = int(max_steps)
        # Time-invariant step thresholds (exact seconds parity across 28.57 / 100 / 200 Hz)
        self._pre_ring_len = max(9, int(round(0.30 / self.ctrl_dt_s)))
        self._steps_grasp = max(1, int(round(0.10 / self.ctrl_dt_s)))
        self._steps_arrest = max(1, int(round(0.50 / self.ctrl_dt_s)))
        self._steps_hold = max(1, int(round(2.00 / self.ctrl_dt_s)))
        self._steps_place = max(1, int(round(2.00 / self.ctrl_dt_s)))
        self._steps_drop = max(1, int(round(0.14 / self.ctrl_dt_s)))
        self._steps_tipped_early = max(1, int(round(5.075 / self.ctrl_dt_s)))
        self._steps_missed_late = max(1, int(round(7.35 / self.ctrl_dt_s)))
        self.ema_beta_arm = float(ema_beta_arm)
        self.ema_beta_hand = float(ema_beta_hand)
        self.mask_tactile = bool(mask_tactile)
        self.vision_align = bool(vision_align)
        self.vis_noise_m = float(vis_noise_m)
        self.vis_grid_path = vis_grid_path
        self.can_xy_span = 0.006  # curriculum-controlled up to 0.017 m
        self.bc_model = bc_model
        self.bc_model.eval()
        self.train_seed = assert_train_seed(seed)
        self.rng = np.random.default_rng(self.train_seed)
        self._s1 = s1

        csim.ensure_sim_eula()
        os.environ["RL_FINGERTIP_TORSION_M"] = ".0025"
        _setup_isaaclab_paths()
        try:
            import rich  # noqa: F401
        except ModuleNotFoundError:
            for _prebundle in sorted(Path("/isaac-sim/extscache").glob("omni.cip.pip-*/pip_prebundle")):
                if _prebundle.is_dir() and str(_prebundle) not in sys.path:
                    sys.path.append(str(_prebundle))
        import newton_asset_adapter

        newton_asset_adapter.install()
        self._install_vec_hooks(is_o6_right_hand_label)

        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sim import (
            CollisionPropertiesCfg,
            MassPropertiesCfg,
            RigidBodyMaterialCfg,
            RigidBodyPropertiesCfg,
            SimulationCfg,
            UsdFileCfg,
        )
        from isaaclab.utils import configclass
        from isaaclab.utils.math import quat_mul as qmul_t
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
        from isaaclab_newton.physics.newton_manager import NewtonManager
        try:
            from isaaclab_tasks.utils.sim_launcher import launch_simulation
        except ModuleNotFoundError:
            from isaaclab.app.sim_launcher import launch_simulation
        try:
            from newton import ModelFlags as SolverNotifyFlags
        except ImportError:
            from newton.solvers import SolverNotifyFlags

        self._qmul_t = qmul_t
        self._NewtonManager = NewtonManager
        self._SolverNotifyFlags = SolverNotifyFlags

        world_json_path = Path(TASK_CONFIGS["s1_grasp_slip_recovery"]["world_json"])
        world_raw = json.loads(_rewrite_sil_paths(world_json_path.read_text(encoding="utf-8"), SIL_ROOT))
        rows, follower_rows, _, _ = load_o6_joint_rows_and_followers_eval()
        with Path(TASK_CONFIGS["s1_grasp_slip_recovery"]["physics_jsonl"]).open("r", encoding="utf-8") as fh:
            snap0 = json.loads(fh.readline())["snapshot"]
        saved_objs = {o["object_id"]: o for o in snap0["objects"] if "::" not in o["object_id"]}
        arm_q0_by_name = {
            r["runtime_name"]: float(snap0["runtime_dof_positions_rad"][r["runtime_index"]])
            for r in world_raw["world"]["joint_rows"]
            if r["runtime_name"].startswith("arm_")
        }

        robot_usd = resolve_o6_robot_usda()
        robot_stage = Usd.Stage.Open(str(robot_usd))
        initial: dict[str, float] = {}
        actuators: dict[str, Any] = {}
        snap0_pub = np.zeros(len(rows), dtype=np.float32)
        for row_i, row in enumerate(rows):
            rn = row["runtime_name"]
            is_hand = "hand_" in rn
            q_rt0 = arm_q0_by_name[rn] if rn in arm_q0_by_name else (float(row["zero_offset_rad"]) if is_hand else 0.0)
            initial[rn] = q_rt0
            snap0_pub[row_i] = (q_rt0 - row["zero_offset_rad"]) / row["public_to_runtime_sign"]
            prim = robot_stage.GetPrimAtPath(row["usd_prim"])
            drive = UsdPhysics.DriveAPI(prim, "angular") if prim and prim.IsValid() else None
            limit = float(drive.GetMaxForceAttr().Get()) if (drive and drive.GetMaxForceAttr().Get() is not None) else 4.0
            if not is_hand:
                cap = limit
            elif "thumb" in rn:
                cap = min(limit, float(os.environ.get("S1_THUMB_TORQUE_CAP", "1.42")))
            elif any(tok in rn for tok in ("index", "middle")):
                cap = min(limit, float(os.environ.get("S1_IM_TORQUE_CAP", "0.48")))
            elif "ring" in rn:
                cap = min(limit, float(os.environ.get("S1_RING_TORQUE_CAP", "0.42")))
            else:
                cap = min(limit, 0.16)
            actuators[rn] = ImplicitActuatorCfg(
                joint_names_expr=[rn],
                effort_limit_sim=cap,
                stiffness=row["runtime_kp"] * (float(os.environ.get("S1_HAND_KP_SCALE", "0.24")) if is_hand else 1.0),
                damping=row["runtime_kd"] * (float(os.environ.get("S1_HAND_KD_SCALE", "0.65")) if is_hand else 1.0),
            )
        for frow in follower_rows:
            fn = frow["runtime_name"]
            initial[fn] = 0.0
            f_cap = float(os.environ.get("S1_FOLLOWER_TORQUE_CAP", "1.15" if "thumb" in fn else "0.38"))
            actuators[fn] = ImplicitActuatorCfg(
                joint_names_expr=[fn],
                effort_limit_sim=f_cap,
                stiffness=float(os.environ.get("S1_FOLLOWER_KP", "46.0" if "thumb" in fn else "38.0")),
                damping=float(os.environ.get("S1_FOLLOWER_KD", "1.8")),
            )

        n_act = len(rows)
        nw = self.num_envs
        decim = self.decimation

        @configclass
        class _S1VecCfg(DirectRLEnvCfg):
            seed = 42
            decimation = decim
            episode_length_s = 30.0
            action_space = n_act
            observation_space = n_act
            state_space = 0
            sim = SimulationCfg(
                dt=0.0005,
                render_interval=decim,
                physics=NewtonCfg(
                    solver_cfg=MJWarpSolverCfg(
                        njmax=2048,
                        nconmax=1024,
                        integrator="implicitfast",
                        cone="elliptic",
                        impratio=10.0,
                        use_mujoco_contacts=False,
                    ),
                    use_cuda_graph=True,
                ),
                visualizer_cfgs=[],
            )
            scene = InteractiveSceneCfg(num_envs=nw, env_spacing=4.0, replicate_physics=True)
            robot_cfg = ArticulationCfg(
                prim_path="/World/envs/env_.*/Asset/Robot",
                spawn=None,
                init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial),
                actuators=actuators,
            )

        class _S1VecDirectEnv(DirectRLEnv):
            def __init__(self_env, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self_env.signs = torch.tensor([r["public_to_runtime_sign"] for r in rows], device=self_env.device, dtype=torch.float32)
                self_env.offsets = torch.tensor([r["zero_offset_rad"] for r in rows], device=self_env.device, dtype=torch.float32)
                self_env.lower = torch.tensor([r["public_command_range_rad"][0] for r in rows], device=self_env.device, dtype=torch.float32)
                self_env.upper = torch.tensor([r["public_command_range_rad"][1] for r in rows], device=self_env.device, dtype=torch.float32)
                self_env._pub_idx = [self_env.robot.joint_names.index(r["runtime_name"]) for r in rows]
                self_env._pub_idx_t = torch.tensor(self_env._pub_idx, device=self_env.device, dtype=torch.long)

                pub_to_rt = {r["public_name"]: r["runtime_name"] for r in rows}
                f_idx, l_idx, f_coef, f_off = [], [], [], []
                for fr in follower_rows:
                    f_idx.append(self_env.robot.joint_names.index(fr["runtime_name"]))
                    l_idx.append(self_env.robot.joint_names.index(pub_to_rt[fr["leader_public_name"]]))
                    f_coef.append(float(fr["mimic_coefficient"]))
                    f_off.append(float(fr["mimic_offset_rad"]))
                self_env._f_idx_t = torch.tensor(f_idx, device=self_env.device, dtype=torch.long)
                self_env._l_idx_t = torch.tensor(l_idx, device=self_env.device, dtype=torch.long)
                self_env._f_coef_t = torch.tensor(f_coef, device=self_env.device, dtype=torch.float32).unsqueeze(0)
                self_env._f_off_t = torch.tensor(f_off, device=self_env.device, dtype=torch.float32).unsqueeze(0)

                self_env.target = self_env.robot.data.default_joint_pos.torch.clone()
                self_env.applied_target = self_env.target.clone()
                self_env._interp_mode = False
                self_env._u0_rt = torch.zeros((nw, n_act), device=self_env.device, dtype=torch.float32)
                self_env._du_rt = torch.zeros((nw, n_act), device=self_env.device, dtype=torch.float32)
                self_env._substep_k = 0
                self_env._substep_n = decim

                solver = self_env.sim.physics_manager._solver
                mj, mw = solver.mj_model, solver.mjw_model
                flags = mw.jnt_actfrclimited.numpy()
                limits_arr = mw.jnt_actfrcrange.numpy()
                f = flags.reshape(-1, mj.njnt)
                r_arr = limits_arr.reshape(-1, mj.njnt, 2)
                for row in list(rows) + list(follower_rows):
                    rn = row["runtime_name"]
                    j = next(j for j in range(mj.njnt) if mj.joint(j).name.endswith(rn))
                    lim = float(actuators[rn].effort_limit_sim)
                    f[:, j] = True
                    r_arr[:, j, :] = [-lim, lim]
                    mj.jnt_actfrclimited[j] = True
                    mj.jnt_actfrcrange[j] = [-lim, lim]
                mw.jnt_actfrclimited.assign(flags)
                mw.jnt_actfrcrange.assign(limits_arr)
                self_env._apply_custom_solref()

            def _apply_custom_solref(self_env):
                solver = self_env.sim.physics_manager._solver
                mj, mw = solver.mj_model, solver.mjw_model
                refs = mw.geom_solref.numpy()
                refs[..., 0] = 0.025
                refs[..., 1] = 1.0
                mj.geom_solref[:, 0] = 0.025
                mj.geom_solref[:, 1] = 1.0
                mix_arr = mw.geom_solmix.numpy() if hasattr(mw, "geom_solmix") else None
                prio_arr = mw.geom_priority.numpy() if hasattr(mw, "geom_priority") else None
                for gi in range(mj.ngeom):
                    bid_g = int(mj.geom_bodyid[gi])
                    bname_g = mj.body(bid_g).name if bid_g >= 0 else ""
                    gname_g = mj.geom(gi).name or ""
                    if (
                        "target_pad" in bname_g.lower()
                        or "col_box_pad" in gname_g.lower()
                        or "col_box_" in gname_g.lower()
                        or "table" in bname_g.lower()
                        or "table" in gname_g.lower()
                    ):
                        refs[..., gi, 0] = 0.005
                        refs[..., gi, 1] = 1.4
                        mj.geom_solref[gi, 0] = 0.005
                        mj.geom_solref[gi, 1] = 1.4
                        if mix_arr is not None:
                            mix_arr[..., gi] = 50.0
                            mj.geom_solmix[gi] = 50.0
                        if prio_arr is not None:
                            prio_arr[..., gi] = 1
                            mj.geom_priority[gi] = 1
                mw.geom_solref.assign(refs)
                if mix_arr is not None:
                    mw.geom_solmix.assign(mix_arr)
                if prio_arr is not None:
                    mw.geom_priority.assign(prio_arr)

            def _setup_scene(self_env):
                spawn = UsdFileCfg(usd_path=str(robot_usd))
                spawn.func("/World/envs/env_0/Asset", spawn)
                harden_tabletop_authority_on_stage(root_prefix="/World/envs/env_0/Asset")
                self_env.robot = Articulation(self_env.cfg.robot_cfg)
                self_env.scene.articulations["robot"] = self_env.robot
                from isaaclab.sim.utils.prims import create_prim

                create_prim("/World/envs/env_0/Objects")
                self_env.objects = {}
                for item in world_raw["world"]["scene_objects"]:
                    name = item["object_id"]
                    st = saved_objs[name]
                    props = dict(
                        rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=item["kinematic"]),
                        mass_props=MassPropertiesCfg(mass=item["mass_kg"]),
                        collision_props=CollisionPropertiesCfg(collision_enabled=True),
                        physics_material=RigidBodyMaterialCfg(
                            static_friction=item["friction"][0], dynamic_friction=item["friction"][0], restitution=0.0
                        ),
                    )
                    out_usd = _ensure_rigid_usd_from_item(item, "s1", SIL_ROOT)
                    quat = st["world_orientation_wxyz"]
                    obj = RigidObject(
                        RigidObjectCfg(
                            prim_path=f"/World/envs/env_.*/Objects/{name}",
                            spawn=UsdFileCfg(usd_path=str(out_usd), **props),
                            init_state=RigidObjectCfg.InitialStateCfg(
                                pos=tuple(st["world_position_m"]), rot=tuple(quat[1:] + quat[:1])
                            ),
                        )
                    )
                    self_env.objects[name] = obj
                    self_env.scene.rigid_objects[name] = obj
                if hasattr(self_env.scene, "clone_environments"):
                    self_env.scene.clone_environments(copy_from_source=False)
                else:
                    from isaaclab import cloner

                    pos = cloner.grid_transforms(
                        self_env.scene.num_envs, self_env.scene.cfg.env_spacing, device=self_env.scene.device
                    )[0]
                    plan = cloner.clone_plan_from_env_0(
                        "/World/envs/env_0", "/World/envs/env_{}", self_env.scene.num_envs, self_env.scene.device, pos
                    )
                    cloner.replicate(
                        plan, stage=self_env.scene.stage, replicate_physics=bool(self_env.scene.cfg.replicate_physics)
                    )
                NewtonManager._register_s1_vec_mon(self_env.sim.physics_manager)

            def _pre_physics_step(self_env, actions):
                if not self_env._interp_mode:
                    desired = torch.minimum(torch.maximum(actions, self_env.lower), self_env.upper)
                    self_env.target[:, self_env._pub_idx_t] = desired * self_env.signs + self_env.offsets

            def _apply_action(self_env):
                if not self_env._interp_mode:
                    self_env.applied_target.copy_(self_env.target)
                else:
                    self_env._substep_k += 1
                    frac = float(self_env._substep_k) / float(self_env._substep_n)
                    self_env.applied_target.copy_(self_env.target)
                    self_env.applied_target[:, self_env._pub_idx_t] = self_env._u0_rt + frac * self_env._du_rt
                # Vectorized O6 mimic follower links across ALL N envs
                self_env.applied_target[:, self_env._f_idx_t] = (
                    self_env.applied_target[:, self_env._l_idx_t] * self_env._f_coef_t + self_env._f_off_t
                )
                self_env.robot.set_joint_position_target_index(target=self_env.applied_target)

            def _get_observations(self_env):
                return {"policy": torch.zeros((nw, n_act), device=self_env.device)}

            def _get_rewards(self_env):
                return torch.zeros(nw, device=self_env.device)

            def _get_dones(self_env):
                z = torch.zeros(nw, dtype=torch.bool, device=self_env.device)
                return z, z

            def _reset_idx(self_env, env_ids):
                super()._reset_idx(env_ids)
                if env_ids is None:
                    env_ids = self_env.robot._ALL_INDICES
                def_q = self_env.robot.data.default_joint_pos.torch[env_ids].clone()
                self_env.robot.write_joint_position_to_sim_index(position=def_q, env_ids=env_ids)
                self_env.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(def_q), env_ids=env_ids)
                self_env.robot.set_joint_position_target_index(target=def_q, env_ids=env_ids)
                for obj in self_env.objects.values():
                    pose = obj.data.default_root_pose.torch[env_ids].clone()
                    pose[:, :3] += self_env.scene.env_origins[env_ids]
                    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
                    obj.write_root_velocity_to_sim_index(
                        root_velocity=torch.zeros((len(env_ids), 6), device=self_env.device), env_ids=env_ids
                    )
                if hasattr(self_env, "target"):
                    self_env.target[env_ids] = def_q
                    self_env.applied_target[env_ids] = def_q

        self._cfg = _S1VecCfg()
        self._sim_ctx = launch_simulation(self._cfg)
        self._sim_ctx.__enter__()
        self._env = _S1VecDirectEnv(self._cfg)
        _install_fast_implicit_actuators(self._env.robot, torch)
        self.device = torch.device(self._env.device)

        self.snap0_pub = torch.tensor(snap0_pub, device=self.device, dtype=torch.float32)
        self.right_idx_t = torch.tensor(RIGHT_IDX, device=self.device, dtype=torch.long)
        self.q_lo_r = torch.tensor(RIGHT_LOWER_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_hi_r = torch.tensor(RIGHT_UPPER_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.alpha_vec = torch.tensor(
            [float(alpha_arm)] * 7 + [float(alpha_hand)] * 6, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self.ema_beta_vec = torch.tensor(
            [self.ema_beta_arm] * 7 + [self.ema_beta_hand] * 6, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self._dummy_act = torch.zeros((nw, n_act), device=self.device, dtype=torch.float32)

        # Find right palm body index in robot.data.body_pose_w
        bnames = list(self._env.robot.body_names)
        self._palm_body_idx = next(
            i for i, bn in enumerate(bnames) if bn == "o6_right_hand_base_link" or bn.endswith("o6_right_hand_base_link")
        )
        self._orig_mass_l = float(self._env.objects["test_can_light"].data.body_mass.torch[0, 0].item())
        self._orig_inert_l = self._env.objects["test_can_light"].data.body_inertia.torch[0, 0].clone()
        self._orig_mass_h = float(self._env.objects["test_can_heavy"].data.body_mass.torch[0, 0].item())
        self._orig_inert_h = self._env.objects["test_can_heavy"].data.body_inertia.torch[0, 0].clone()

        # Per-env domain randomization buffers (wide coverage around official sample_s1_params)
        self.mass_kg = torch.full((nw,), 0.35, device=self.device, dtype=torch.float32)
        self.mu_s = torch.full((nw,), 0.68, device=self.device, dtype=torch.float32)
        self.load_ratio = torch.full((nw,), 2.0, device=self.device, dtype=torch.float32)
        self.load_onset_s = torch.full((nw,), 1.2, device=self.device, dtype=torch.float32)
        self.init_can_pos = torch.zeros((nw, 3), device=self.device, dtype=torch.float32)
        self.pad_pos = torch.zeros((nw, 3), device=self.device, dtype=torch.float32)

        # Per-env policy & history buffers
        self.step_idx = torch.zeros(nw, device=self.device, dtype=torch.long)
        self.u_prev_pub = self.snap0_pub.unsqueeze(0).expand(nw, -1).clone()
        self.q_prev_r = self.snap0_pub[self.right_idx_t].unsqueeze(0).expand(nw, -1).clone()
        self.u_prev_r = self.q_prev_r.clone()
        self.prev_tac20 = torch.zeros((nw, 20), device=self.device, dtype=torch.float32)
        self.prev_res_r = torch.zeros((nw, 13), device=self.device, dtype=torch.float32)
        self.bc_h = self.bc_model.init_hidden(nw, self.device)
        self.u_base_r = self.q_prev_r.clone()
        self.actor_hist = torch.zeros((nw, self.hist_len, ACTOR_SINGLE_DIM), device=self.device, dtype=torch.float32)

        # Optional GPU visual approach/place prior table (exact public-kinematics RightArmIK grid)
        self.vis_dq_grid: torch.Tensor | None = None
        self.vis_w_can: torch.Tensor | None = None
        self.vis_w_pad: torch.Tensor | None = None
        self.vis_coords_min = -0.018
        self.vis_coords_step = 0.009
        self.vis_dx_can = torch.zeros(nw, device=self.device, dtype=torch.float32)
        self.vis_dy_can = torch.zeros(nw, device=self.device, dtype=torch.float32)
        self.vis_dx_pad = torch.zeros(nw, device=self.device, dtype=torch.float32)
        self.vis_dy_pad = torch.zeros(nw, device=self.device, dtype=torch.float32)
        if self.vision_align:
            from vis_prior import VisualApproachCorrector

            cache_p = self.vis_grid_path or (Path(__file__).resolve().parent / "checkpoints" / "vis_ik_grid_s1.pt")
            corr = VisualApproachCorrector()
            doc = corr.build_or_load_gpu_delta_grid(self.bc_model.u_nom.detach().cpu().numpy(), cache_p)
            coords = doc["coords"]
            self.vis_coords_min = float(coords[0])
            self.vis_coords_step = float(coords[1] - coords[0])
            self.vis_dq_grid = doc["dq_grid"].to(device=self.device, dtype=torch.float32)
            self.vis_w_can = doc["w_can"].to(device=self.device, dtype=torch.float32)
            self.vis_w_pad = doc["w_pad"].to(device=self.device, dtype=torch.float32)

        # Per-env S1 judge-aligned stage & violation trackers
        self._init_episode_trackers()
        self.randomize_mass_and_friction()

    @staticmethod
    def _install_vec_hooks(is_o6_right_hand_label) -> None:
        from isaaclab.physics import PhysicsEvent
        from isaaclab_newton.physics.newton_manager import NewtonManager

        if getattr(NewtonManager, "_s1_vec_hooks_installed", False):
            return

        NewtonManager._s1_vec_hooks_installed = True
        NewtonManager._s1_vec_mon = None
        NewtonManager._pending_extended_contact_attributes.add("force")

        def register_s1_vec_mon(manager):
            NewtonManager._pending_extended_contact_attributes.add("force")

            def _ready(event):
                m = manager.get_model()
                dev = m.device
                nw = int(manager._num_envs)
                fingers = ("thumb", "index", "middle", "ring", "pinky")
                roles = []
                ext_flags = []
                light_shapes = [[] for _ in range(nw)]
                heavy_shapes = [[] for _ in range(nw)]
                heavy_bodies = [-1] * nw
                sw = m.shape_world.numpy()
                sb = m.shape_body.numpy()
                for s_idx, lbl in enumerate(m.shape_label):
                    w = int(sw[s_idx])
                    b_idx = int(sb[s_idx])
                    ext_flags.append(0 if "/Robot/" in lbl else 1)
                    if "/Objects/test_can_light/" in lbl:
                        roles.append(0)
                        if 0 <= w < nw:
                            light_shapes[w].append(s_idx)
                    elif "/Objects/test_can_heavy/" in lbl:
                        roles.append(1)
                        if 0 <= w < nw:
                            heavy_shapes[w].append(s_idx)
                            heavy_bodies[w] = b_idx
                    elif is_o6_right_hand_label(lbl):
                        lbl_link = lbl.rsplit("/", 1)[0]
                        fi_d = next((j for j, fn in enumerate(fingers) if f"_{fn}_distal" in lbl_link), -1)
                        roles.append(2 + fi_d if fi_d >= 0 else 7)
                    elif b_idx < 0 or "/Ground" in lbl or "/Table" in lbl or "ground" in lbl.lower() or "target_pad" in lbl:
                        roles.append(8)
                    else:
                        roles.append(-1)

                NewtonManager._s1_vec_mon = {
                    "nw": nw,
                    "roles": wp.array(roles, dtype=int, device=dev),
                    "is_external": wp.array(ext_flags, dtype=int, device=dev),
                    "target_body_idx": wp.array(heavy_bodies, dtype=int, device=dev),
                    "ext_fz": wp.zeros(nw, dtype=float, device=dev),
                    "pad_orig_x": wp.array(_PAD_ORIG_X, dtype=float, device=dev),
                    "pad_orig_y": wp.array(_PAD_ORIG_Y, dtype=float, device=dev),
                    "pad_orig_z": wp.array(_PAD_ORIG_Z, dtype=float, device=dev),
                    "pad_row_half": wp.array(_PAD_ROW_HALF, dtype=float, device=dev),
                    "pad_col_half": wp.array(_PAD_COL_HALF, dtype=float, device=dev),
                    "f_ext_pad": wp.zeros((nw, 5), dtype=float, device=dev),
                    "row_num": wp.zeros((nw, 5), dtype=float, device=dev),
                    "col_num": wp.zeros((nw, 5), dtype=float, device=dev),
                    "f_can_pad": wp.zeros((nw, 5), dtype=float, device=dev),
                    "f_hand_total": wp.zeros(nw, dtype=float, device=dev),
                    "f_can_support": wp.zeros(nw, dtype=float, device=dev),
                    "max_pen_substep": wp.zeros(nw, dtype=float, device=dev),
                    "max_pen_step": wp.zeros(nw, dtype=float, device=dev),
                    "max_f_hand_step": wp.zeros(nw, dtype=float, device=dev),
                    "sum_f_hand_step": wp.zeros(nw, dtype=float, device=dev),
                    "consec_f_ticks": wp.zeros(nw, dtype=int, device=dev),
                    "consec_p_ticks": wp.zeros(nw, dtype=int, device=dev),
                    "viol_f_hit": wp.zeros(nw, dtype=int, device=dev),
                    "viol_p_hit": wp.zeros(nw, dtype=int, device=dev),
                    "light_shapes": light_shapes,
                    "heavy_shapes": heavy_shapes,
                    "heavy_bodies": heavy_bodies,
                }

            manager.register_callback(_ready, PhysicsEvent.PHYSICS_READY, order=98, name="s1_vec_mon", wrap_weak_ref=False)

        NewtonManager._register_s1_vec_mon = staticmethod(register_s1_vec_mon)
        old_substeps = NewtonManager._run_solver_substeps.__func__

        def _wrapped_substeps(cls, contacts):
            mon = NewtonManager._s1_vec_mon
            if mon is not None and cls._state_0 is not None:
                wp.launch(
                    _k_s1_vec_inject_fz,
                    dim=int(mon["nw"]),
                    inputs=[mon["target_body_idx"], mon["ext_fz"], cls._state_0.body_f],
                    device=cls.get_model().device,
                )
            old_substeps(cls, contacts)
            if mon is not None and cls._contacts is not None and cls._contacts.force is not None:
                cls._solver.update_contacts(cls._contacts, cls._state_0)
                m = cls.get_model()
                md = cls._solver.mjw_data
                mon["f_ext_pad"].zero_()
                mon["row_num"].zero_()
                mon["col_num"].zero_()
                mon["f_can_pad"].zero_()
                mon["f_hand_total"].zero_()
                mon["f_can_support"].zero_()
                mon["max_pen_substep"].zero_()
                wp.launch(
                    _k_s1_vec_contacts,
                    dim=int(md.naconmax),
                    inputs=[
                        md.nacon,
                        cls._contacts.rigid_contact_shape0,
                        cls._contacts.rigid_contact_shape1,
                        cls._contacts.rigid_contact_normal,
                        md.contact.pos,
                        cls._contacts.force,
                        md.contact.dist,
                        cls._state_0.body_q,
                        m.shape_world,
                        m.shape_body,
                        mon["roles"],
                        mon["is_external"],
                        mon["pad_orig_x"],
                        mon["pad_orig_y"],
                        mon["pad_orig_z"],
                        mon["pad_row_half"],
                        mon["pad_col_half"],
                        int(mon["nw"]),
                        mon["f_ext_pad"],
                        mon["row_num"],
                        mon["col_num"],
                        mon["f_can_pad"],
                        mon["f_hand_total"],
                        mon["f_can_support"],
                        mon["max_pen_substep"],
                        mon["max_pen_step"],
                    ],
                    device=m.device,
                )
                wp.launch(
                    _k_s1_vec_step_peaks,
                    dim=int(mon["nw"]),
                    inputs=[
                        mon["f_hand_total"],
                        mon["max_pen_substep"],
                        mon["max_f_hand_step"],
                        mon["sum_f_hand_step"],
                        mon["consec_f_ticks"],
                        mon["consec_p_ticks"],
                        mon["viol_f_hit"],
                        mon["viol_p_hit"],
                    ],
                    device=m.device,
                )

        NewtonManager._run_solver_substeps = classmethod(_wrapped_substeps)

    def _init_episode_trackers(self) -> None:
        nw = self.num_envs
        d = self.device
        # S1 stage flags (0/1 bool)
        self.st_grasp = torch.zeros(nw, dtype=torch.bool, device=d)
        self.st_lift = torch.zeros(nw, dtype=torch.bool, device=d)
        self.st_load = torch.zeros(nw, dtype=torch.bool, device=d)
        self.st_arrest = torch.zeros(nw, dtype=torch.bool, device=d)
        self.st_lift_hold = torch.zeros(nw, dtype=torch.bool, device=d)
        self.st_transport = torch.zeros(nw, dtype=torch.bool, device=d)
        self.st_place = torch.zeros(nw, dtype=torch.bool, device=d)

        # Sustained step counters (at 28.57Hz -> dt=0.035s)
        self.cnt_grasp = torch.zeros(nw, dtype=torch.long, device=d)
        self.cnt_arrest = torch.zeros(nw, dtype=torch.long, device=d)
        self.cnt_hold = torch.zeros(nw, dtype=torch.long, device=d)
        self.cnt_place = torch.zeros(nw, dtype=torch.long, device=d)
        self.cnt_drop = torch.zeros(nw, dtype=torch.long, device=d)
        self.cnt_force_viol = torch.zeros(nw, dtype=torch.long, device=d)
        self.cnt_pen_viol = torch.zeros(nw, dtype=torch.long, device=d)

        # Violation flags (for logging & episode metrics)
        self.viol_overgrip = torch.zeros(nw, dtype=torch.bool, device=d)
        self.viol_force = torch.zeros(nw, dtype=torch.bool, device=d)
        self.viol_pen = torch.zeros(nw, dtype=torch.bool, device=d)
        self.viol_drop = torch.zeros(nw, dtype=torch.bool, device=d)

        # Shock dynamics state (matches S1O6ClosedLoopEnv lines 2215-2241)
        self.lift_ready = torch.zeros(nw, dtype=torch.bool, device=d)
        self.post_lift_s = torch.zeros(nw, dtype=torch.float32, device=d)
        self.load_state = torch.zeros(nw, dtype=torch.long, device=d)  # 0=waiting, 1=active, 2=done
        self.load_elapsed_s = torch.zeros(nw, dtype=torch.float32, device=d)
        self.ext_fz_t = torch.zeros(nw, dtype=torch.float32, device=d)

        # Pre-load rolling window (last 9 steps ~ 0.315 s) for exact overgrip_before_load check
        self.pre_f_ring = torch.zeros((nw, self._pre_ring_len), dtype=torch.float32, device=d)
        self.pre_f_count = torch.zeros(nw, dtype=torch.long, device=d)
        self.pre_f_at_onset = torch.zeros(nw, dtype=torch.float32, device=d)
        self.grip_responded = torch.zeros(nw, dtype=torch.bool, device=d)

        # Slip frame recorded at shock onset (exact judge.py formula)
        self.rel_at_onset = torch.zeros((nw, 3), dtype=torch.float32, device=d)
        self.up_in_palm_onset = torch.zeros((nw, 3), dtype=torch.float32, device=d)
        self.down_slip = torch.zeros(nw, dtype=torch.float32, device=d)
        self.max_slip = torch.zeros(nw, dtype=torch.float32, device=d)
        self.prev_lift = torch.zeros(nw, dtype=torch.float32, device=d)
        self.prev_pad_dist = torch.zeros(nw, dtype=torch.float32, device=d)
        self.ep_ret = torch.zeros(nw, dtype=torch.float32, device=d)

    def randomize_mass_and_friction(self) -> None:
        """Stratified domain randomization of (mass_kg, mu) across all N envs."""
        nw = self.num_envs
        mon = self._NewtonManager._s1_vec_mon
        m_newton = self._NewtonManager.get_model()
        all_ids = torch.arange(nw, device=self.device, dtype=torch.int64)

        masses_np = self.rng.uniform(0.29, 0.41, size=nw).astype(np.float32)
        mus_np = self.rng.uniform(0.60, 0.76, size=nw).astype(np.float32)
        self.mass_kg = torch.tensor(masses_np, device=self.device, dtype=torch.float32)
        self.mu_s = torch.tensor(mus_np, device=self.device, dtype=torch.float32)

        masses_h = self.mass_kg.view(nw, 1)
        scale_h = (self.mass_kg / self._orig_mass_h).view(nw, 1, 1)
        inert_h = self._orig_inert_h.reshape(1, 1, -1).expand(nw, 1, -1) * scale_h
        masses_l = self.mass_kg.view(nw, 1)
        scale_l = (self.mass_kg / self._orig_mass_l).view(nw, 1, 1)
        inert_l = self._orig_inert_l.reshape(1, 1, -1).expand(nw, 1, -1) * scale_l

        self._env.objects["test_can_heavy"].set_masses_index(masses=masses_h, body_ids=[0], env_ids=all_ids)
        self._env.objects["test_can_heavy"].set_inertias_index(inertias=inert_h, body_ids=[0], env_ids=all_ids)
        self._env.objects["test_can_light"].set_masses_index(masses=masses_l, body_ids=[0], env_ids=all_ids)
        self._env.objects["test_can_light"].set_inertias_index(inertias=inert_l, body_ids=[0], env_ids=all_ids)

        mu_arr = m_newton.shape_material_mu.numpy()
        for w in range(nw):
            for sid in mon["heavy_shapes"][w]:
                mu_arr[sid] = float(mus_np[w])
            for sid in mon["light_shapes"][w]:
                mu_arr[sid] = float(mus_np[w])
        m_newton.shape_material_mu.assign(mu_arr)
        self._NewtonManager.add_model_change(self._SolverNotifyFlags.SHAPE_PROPERTIES)

        # Apply one settle step then restore custom solref (add_model_change resets solref)
        saved_decim = int(self._env.cfg.decimation)
        self._env._interp_mode = False
        settle_act = self.snap0_pub.unsqueeze(0).expand(nw, -1)
        try:
            self._env.cfg.decimation = 10
            self._env.step(settle_act)
            self._env._apply_custom_solref()
            self._env.step(settle_act)
        finally:
            self._env.cfg.decimation = saved_decim

    def _read_q_pub_all(self) -> torch.Tensor:
        q_all = self._env.robot.data.joint_pos.torch  # (N, n_all)
        return (q_all[:, self._env._pub_idx_t] - self._env.offsets) / self._env.signs

    def _read_tactile_20(self, add_noise: bool = True) -> torch.Tensor:
        mon = self._NewtonManager._s1_vec_mon
        f_ext = wp.to_torch(mon["f_ext_pad"]).clone()
        r_num = wp.to_torch(mon["row_num"]).clone()
        c_num = wp.to_torch(mon["col_num"]).clone()
        denom = torch.clamp(f_ext, min=1e-6)
        row_c = torch.where(f_ext > 1e-4, r_num / denom, torch.zeros_like(f_ext))
        col_c = torch.where(f_ext > 1e-4, c_num / denom, torch.zeros_like(f_ext))
        return tactile_features_from_gpu_forces(f_ext, row_c, col_c, add_sensor_noise=add_noise)

    def _build_privileged_obs(
        self,
        can_pos: torch.Tensor,
        can_vel: torch.Tensor,
        palm_pos: torch.Tensor,
        f_can_pad: torch.Tensor,
        f_hand_mean: torch.Tensor,
        f_hand_max: torch.Tensor,
        f_support: torch.Tensor,
        max_pen: torch.Tensor,
    ) -> torch.Tensor:
        nw = self.num_envs
        can_rel_init = can_pos - self.init_can_pos  # (N, 3)
        palm_to_can = can_pos - palm_pos            # (N, 3)
        can_to_pad = self.pad_pos - can_pos         # (N, 3)
        f_req = (self.mass_kg * 9.81 / self.mu_s).unsqueeze(-1)  # (N, 1)
        budget_now = torch.clamp(f_hand_mean.unsqueeze(-1) / f_req, 0.0, 5.0)
        f_max_norm = torch.clamp(f_hand_max.unsqueeze(-1) / 35.0, 0.0, 3.0)
        pen_norm = torch.clamp(max_pen.unsqueeze(-1) / 0.003, 0.0, 3.0)
        supp_flag = (f_support > 0.25).float().unsqueeze(-1)
        ext_fz_norm = (self.ext_fz_t / 10.0).unsqueeze(-1)
        load_oh = torch.stack(
            [(self.load_state == 0).float(), (self.load_state == 1).float(), (self.load_state == 2).float()], dim=-1
        )
        stages = torch.stack(
            [
                self.st_grasp.float(),
                self.st_lift.float(),
                self.st_load.float(),
                self.st_arrest.float(),
                self.st_lift_hold.float(),
                self.st_transport.float(),
                self.st_place.float(),
            ],
            dim=-1,
        )
        params_phys = torch.stack(
            [
                (self.mass_kg - 0.35) * 10.0,
                (self.mu_s - 0.68) * 10.0,
                (self.load_ratio - 2.0),
                self.down_slip * 50.0,
                self.max_slip * 50.0,
            ],
            dim=-1,
        )
        # 3 + 3 + 3 + 3 + 5 + 1 + 1 + 1 + 1 + 1 + 3 + 7 + 5 = 37 -> trim to 36 by dropping can_to_pad z (keep xy)
        priv = torch.cat(
            [
                can_rel_init * 5.0,          # 3
                torch.clamp(can_vel, -1.0, 1.0),  # 3
                palm_to_can * 5.0,           # 3
                can_to_pad[:, :2] * 3.0,     # 2
                torch.clamp(f_can_pad / 12.0, 0.0, 3.0),  # 5
                budget_now,                  # 1
                f_max_norm,                  # 1
                pen_norm,                    # 1
                supp_flag,                   # 1
                ext_fz_norm,                 # 1
                load_oh,                     # 3
                stages,                      # 7
                params_phys,                 # 5
            ],
            dim=-1,
        )
        assert priv.shape == (nw, PRIV_DIM), f"Expected {(nw, PRIV_DIM)}, got {priv.shape}"
        return priv

    def set_can_xy_span(self, span_m: float) -> None:
        self.can_xy_span = float(max(0.002, min(0.020, span_m)))

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        """Fast GPU reset of selected env_ids with fresh pose/shock randomization."""
        n_res = int(env_ids.numel())
        if n_res == 0:
            return
        env_ids = env_ids.to(device=self.device, dtype=torch.int64)
        self._env._reset_idx(env_ids)

        # Curriculum-scheduled can XY randomization (0.006m -> 0.017m, strictly wider than official 0.015m)
        # Keep 20% near-center (±0.004m) to mirror official 50% light-seed centered heavy-can episodes
        is_tight = self.rng.random(size=n_res) < 0.20
        span = np.where(is_tight, min(0.004, self.can_xy_span), self.can_xy_span)
        can_dx = torch.tensor(self.rng.uniform(-span, span), device=self.device, dtype=torch.float32)
        can_dy = torch.tensor(self.rng.uniform(-span, span), device=self.device, dtype=torch.float32)
        pad_dx = torch.tensor(self.rng.uniform(-0.014, 0.014, size=n_res), device=self.device, dtype=torch.float32)
        pad_dy = torch.tensor(self.rng.uniform(-0.014, 0.014, size=n_res), device=self.device, dtype=torch.float32)
        if self.vision_align:
            # Realistic initial RGB localization noise (std=1.5mm, >3x measured 0.46mm RTX error)
            n_c = torch.tensor(self.rng.normal(0.0, self.vis_noise_m, size=(n_res, 2)), device=self.device, dtype=torch.float32)
            n_p = torch.tensor(self.rng.normal(0.0, self.vis_noise_m, size=(n_res, 2)), device=self.device, dtype=torch.float32)
            self.vis_dx_can[env_ids] = torch.clamp(can_dx + n_c[:, 0], -0.020, 0.020)
            self.vis_dy_can[env_ids] = torch.clamp(can_dy + n_c[:, 1], -0.020, 0.020)
            self.vis_dx_pad[env_ids] = torch.clamp(pad_dx + n_p[:, 0], -0.018, 0.018)
            self.vis_dy_pad[env_ids] = torch.clamp(pad_dy + n_p[:, 1], -0.018, 0.018)
        self.load_ratio[env_ids] = torch.tensor(
            self.rng.uniform(1.50, 2.55, size=n_res), device=self.device, dtype=torch.float32
        )
        self.load_onset_s[env_ids] = torch.tensor(
            self.rng.uniform(0.45, 2.05, size=n_res), device=self.device, dtype=torch.float32
        )

        heavy_pose = self._env.objects["test_can_heavy"].data.default_root_pose.torch[env_ids].clone()
        heavy_pose[:, :3] += self._env.scene.env_origins[env_ids]
        heavy_pose[:, 0] += can_dx
        heavy_pose[:, 1] += can_dy
        yaw_q = torch.tensor(
            self._s1._yaw_quat_xyzw(math.radians(-45.0)), device=self.device, dtype=heavy_pose.dtype
        ).unsqueeze(0).expand(n_res, -1)
        heavy_pose[:, 3:] = self._qmul_t(yaw_q, heavy_pose[:, 3:])

        pad_pose = self._env.objects["target_pad"].data.default_root_pose.torch[env_ids].clone()
        pad_pose[:, :3] += self._env.scene.env_origins[env_ids]
        pad_pose[:, 0] += pad_dx
        pad_pose[:, 1] += pad_dy

        zero_v = torch.zeros((n_res, 6), device=self.device, dtype=torch.float32)
        self._env.objects["test_can_heavy"].write_root_pose_to_sim_index(root_pose=heavy_pose, env_ids=env_ids)
        self._env.objects["test_can_heavy"].write_root_velocity_to_sim_index(root_velocity=zero_v, env_ids=env_ids)
        self._env.objects["target_pad"].write_root_pose_to_sim_index(root_pose=pad_pose, env_ids=env_ids)
        self._env.objects["target_pad"].write_root_velocity_to_sim_index(root_velocity=zero_v, env_ids=env_ids)

        # CRITICAL: Sync articulation forward kinematics & clear MJWarp warmstart/force buffers on reset!
        self._env.scene.write_data_to_sim()
        solver = getattr(self._NewtonManager, "_solver", None)
        md = getattr(solver, "mjw_data", None) if solver is not None else None
        if md is not None:
            for attr in ("qacc_warmstart", "qacc", "xfrc_applied"):
                arr = getattr(md, attr, None)
                if arr is not None:
                    t_arr = wp.to_torch(arr)
                    if t_arr.ndim >= 1 and t_arr.shape[0] == self.num_envs:
                        t_arr[env_ids] = 0.0
        self._env.sim.forward()
        self._env.scene.update(dt=0.0)

        orig = self._env.scene.env_origins[env_ids]
        self.init_can_pos[env_ids] = heavy_pose[:, :3] - orig
        self.pad_pos[env_ids] = pad_pose[:, :3] - orig

        # Reset policy & tracker buffers for env_ids
        self.step_idx[env_ids] = 0
        self.u_prev_pub[env_ids] = self.snap0_pub.unsqueeze(0)
        q0_r = self.snap0_pub[self.right_idx_t].unsqueeze(0)
        self.q_prev_r[env_ids] = q0_r
        self.u_prev_r[env_ids] = q0_r
        self.prev_tac20[env_ids] = 0.0
        self.prev_res_r[env_ids] = 0.0
        self.bc_h[:, env_ids, :] = 0.0
        self.actor_hist[env_ids] = 0.0

        self.st_grasp[env_ids] = False
        self.st_lift[env_ids] = False
        self.st_load[env_ids] = False
        self.st_arrest[env_ids] = False
        self.st_lift_hold[env_ids] = False
        self.st_transport[env_ids] = False
        self.st_place[env_ids] = False

        self.cnt_grasp[env_ids] = 0
        self.cnt_arrest[env_ids] = 0
        self.cnt_hold[env_ids] = 0
        self.cnt_place[env_ids] = 0
        self.cnt_drop[env_ids] = 0
        self.cnt_force_viol[env_ids] = 0
        self.cnt_pen_viol[env_ids] = 0

        self.viol_overgrip[env_ids] = False
        self.viol_force[env_ids] = False
        self.viol_pen[env_ids] = False
        self.viol_drop[env_ids] = False

        self.lift_ready[env_ids] = False
        self.post_lift_s[env_ids] = 0.0
        self.load_state[env_ids] = 0
        self.load_elapsed_s[env_ids] = 0.0
        self.ext_fz_t[env_ids] = 0.0

        self.pre_f_ring[env_ids] = 0.0
        self.pre_f_count[env_ids] = 0
        self.pre_f_at_onset[env_ids] = 0.0
        self.grip_responded[env_ids] = False
        self.rel_at_onset[env_ids] = 0.0
        self.up_in_palm_onset[env_ids] = 0.0
        self.down_slip[env_ids] = 0.0
        self.max_slip[env_ids] = 0.0
        self.prev_lift[env_ids] = 0.0
        self.prev_pad_dist[env_ids] = torch.linalg.norm(
            self.pad_pos[env_ids, :2] - self.init_can_pos[env_ids, :2], dim=-1
        )
        self.ep_ret[env_ids] = 0.0

        # Zero residual Warp contact accumulators for reset envs so step-0 obs is clean
        mon = self._NewtonManager._s1_vec_mon
        if mon is not None:
            wp.to_torch(mon["ext_fz"])[env_ids] = 0.0
            wp.to_torch(mon["f_ext_pad"])[env_ids] = 0.0
            wp.to_torch(mon["row_num"])[env_ids] = 0.0
            wp.to_torch(mon["col_num"])[env_ids] = 0.0
            wp.to_torch(mon["f_can_pad"])[env_ids] = 0.0
            wp.to_torch(mon["f_hand_total"])[env_ids] = 0.0
            wp.to_torch(mon["f_can_support"])[env_ids] = 0.0
            wp.to_torch(mon["max_pen_substep"])[env_ids] = 0.0
            wp.to_torch(mon["max_pen_step"])[env_ids] = 0.0
            wp.to_torch(mon["max_f_hand_step"])[env_ids] = 0.0
            wp.to_torch(mon["sum_f_hand_step"])[env_ids] = 0.0
            wp.to_torch(mon["consec_f_ticks"])[env_ids] = 0
            wp.to_torch(mon["consec_p_ticks"])[env_ids] = 0
            wp.to_torch(mon["viol_f_hit"])[env_ids] = 0
            wp.to_torch(mon["viol_p_hit"])[env_ids] = 0

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)
        self.reset_envs(all_ids)
        # Brief settle (60 physics ticks = 0.03 s) so cans sit squarely on tabletop
        mon = self._NewtonManager._s1_vec_mon
        mon["ext_fz"].zero_()
        saved_decim = int(self._env.cfg.decimation)
        self._env._interp_mode = False
        settle_act = self.snap0_pub.unsqueeze(0).expand(self.num_envs, -1)
        try:
            self._env.cfg.decimation = 60
            self._env.step(settle_act)
        finally:
            self._env.cfg.decimation = saved_decim
        # Refresh settled initial can heights
        orig = self._env.scene.env_origins
        self.init_can_pos = self._env.objects["test_can_heavy"].data.root_pose_w.torch[:, :3] - orig
        self.pad_pos = self._env.objects["target_pad"].data.root_pose_w.torch[:, :3] - orig
        self.prev_pad_dist = torch.linalg.norm(self.pad_pos[:, :2] - self.init_can_pos[:, :2], dim=-1)
        q_r = self._read_q_pub_all()[:, self.right_idx_t]
        self.q_prev_r = q_r.clone()
        self.u_prev_r = self.snap0_pub[self.right_idx_t].unsqueeze(0).expand(self.num_envs, -1).clone()
        self.u_prev_pub = self.snap0_pub.unsqueeze(0).expand(self.num_envs, -1).clone()
        return self._compute_obs(add_noise=True)

    @torch.no_grad()
    def _compute_obs(self, add_noise: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        q_pub = self._read_q_pub_all()
        q_r = q_pub[:, self.right_idx_t]
        dq_r = torch.where((self.step_idx == 0).unsqueeze(-1), torch.zeros_like(q_r), (q_r - self.q_prev_r) / self.ctrl_dt_s)
        if self.mask_tactile:
            tac20 = torch.zeros((self.num_envs, 20), device=self.device, dtype=torch.float32)
        else:
            tac20 = self._read_tactile_20(add_noise=add_noise)

        phase_f = self.step_idx.float() * self.phase_scale
        bc_obs = build_bc_obs_torch(q_r, dq_r, tac20, self.prev_tac20, phase_f)
        u_base_r, next_bc_h = self.bc_model.step_interp(bc_obs, q_r, self.bc_h, phase_f)
        if self.vision_align and self.vis_dq_grid is not None and self.vis_w_can is not None and self.vis_w_pad is not None:
            from vis_prior import lookup_gpu_arm_delta_interp

            t_max = self.vis_w_can.shape[0] - 1
            pf_c = torch.clamp(phase_f, 0.0, float(t_max))
            t0 = pf_c.long()
            t1 = torch.clamp(t0 + 1, max=t_max)
            wt = pf_c - t0.float()
            wc = (1.0 - wt) * self.vis_w_can[t0] + wt * self.vis_w_can[t1]
            wp_ = (1.0 - wt) * self.vis_w_pad[t0] + wt * self.vis_w_pad[t1]
            dx_t = wc * self.vis_dx_can + wp_ * self.vis_dx_pad
            dy_t = wc * self.vis_dy_can + wp_ * self.vis_dy_pad
            dq_vis = lookup_gpu_arm_delta_interp(
                self.vis_dq_grid, self.vis_coords_min, self.vis_coords_step, dx_t, dy_t, phase_f
            )
            u_base_r = u_base_r.clone()
            u_base_r[:, :7] = torch.clamp(u_base_r[:, :7] + dq_vis, self.q_lo_r[:, :7], self.q_hi_r[:, :7])
        self.u_base_r = u_base_r
        self.bc_h = next_bc_h

        a_single = build_actor_obs_single_torch(
            q_r, dq_r, self.u_prev_r, u_base_r, self.prev_res_r, tac20, self.prev_tac20, phase_f
        )
        if self.hist_len > 1:
            self.actor_hist = torch.roll(self.actor_hist, shifts=-1, dims=1)
            self.actor_hist[:, -1, :] = a_single
            # On step 0 fill entire history with initial frame so no artificial zero-step jump
            zero_mask = (self.step_idx == 0).view(-1, 1, 1)
            if zero_mask.any():
                self.actor_hist = torch.where(zero_mask, a_single.unsqueeze(1).expand_as(self.actor_hist), self.actor_hist)
            actor_obs = self.actor_hist.reshape(self.num_envs, -1)
        else:
            actor_obs = a_single

        # Privileged Critic features
        mon = self._NewtonManager._s1_vec_mon
        orig = self._env.scene.env_origins
        can_pose = self._env.objects["test_can_heavy"].data.root_pose_w.torch
        can_vel = self._env.objects["test_can_heavy"].data.root_vel_w.torch[:, :3]
        can_pos = can_pose[:, :3] - orig
        palm_pose = self._env.robot.data.body_pose_w.torch[:, self._palm_body_idx]
        palm_pos = palm_pose[:, :3] - orig

        f_can_pad = wp.to_torch(mon["f_can_pad"]).clone()
        f_hand_max = wp.to_torch(mon["max_f_hand_step"]).clone()
        f_hand_mean = wp.to_torch(mon["sum_f_hand_step"]).clone() / float(self.decimation)
        f_support = wp.to_torch(mon["f_can_support"]).clone()
        max_pen = wp.to_torch(mon["max_pen_step"]).clone()

        priv = self._build_privileged_obs(
            can_pos, can_vel, palm_pos, f_can_pad, f_hand_mean, f_hand_max, f_support, max_pen
        )
        critic_obs = torch.cat([actor_obs, priv], dim=-1)

        # Save for next step finite-diff
        self.q_prev_r = q_r.clone()
        self.prev_tac20 = tac20.clone()
        return actor_obs, critic_obs

    @torch.no_grad()
    def step(
        self, raw_res_act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one residual control step (self.decimation physics substeps) across all N GPU envs."""
        nw = self.num_envs
        ps = self.phase_scale  # 1.0 at 28.57Hz, 2/7 at 100Hz, 1/7 at 200Hz (keeps dense reward integral invariant!)
        mon = self._NewtonManager._s1_vec_mon

        # 1. Compute per-group EMA-smoothed residual (ultra-smooth arm preserves <=0.025m/s lift_ready & <=0.05m/s held!)
        target_res_r = self.alpha_vec * torch.tanh(raw_res_act)
        res_r = (1.0 - self.ema_beta_vec) * self.prev_res_r + self.ema_beta_vec * target_res_r
        u_cmd_r = torch.clamp(self.u_base_r + res_r, self.q_lo_r, self.q_hi_r)
        u_next_pub = self.snap0_pub.unsqueeze(0).expand(nw, -1).clone()
        u_next_pub[:, self.right_idx_t] = u_cmd_r

        # 2. Update S1 shock state machine BEFORE stepping (exact parity with o6_envs.py:2215-2241)
        orig = self._env.scene.env_origins
        can_pose_pre = self._env.objects["test_can_heavy"].data.root_pose_w.torch
        can_vel_pre = self._env.objects["test_can_heavy"].data.root_vel_w.torch[:, :3]
        can_pos_pre = can_pose_pre[:, :3] - orig
        lift_pre = can_pos_pre[:, 2] - self.init_can_pos[:, 2]
        can_spd_pre = torch.linalg.norm(can_vel_pre, dim=-1)
        f_can_pad_pre = wp.to_torch(mon["f_can_pad"])
        n_pads_pre = (f_can_pad_pre > 0.25).sum(dim=-1)

        newly_ready = (~self.lift_ready) & (lift_pre >= 0.155) & (can_spd_pre <= 0.025) & (n_pads_pre >= 2)
        self.lift_ready = self.lift_ready | newly_ready

        waiting = self.lift_ready & (self.load_state == 0)
        self.post_lift_s = torch.where(waiting, self.post_lift_s + self.ctrl_dt_s, self.post_lift_s)
        trigger_load = waiting & (self.post_lift_s >= self.load_onset_s)
        self.load_state = torch.where(trigger_load, torch.ones_like(self.load_state), self.load_state)
        self.load_elapsed_s = torch.where(trigger_load, torch.zeros_like(self.load_elapsed_s), self.load_elapsed_s)

        # Record onset reference frame & pre-load mean grip force on trigger_load
        if trigger_load.any():
            palm_pose_pre = self._env.robot.data.body_pose_w.torch[:, self._palm_body_idx]
            palm_pos_pre = palm_pose_pre[:, :3] - orig
            palm_q_pre = palm_pose_pre[:, 3:]  # xyzw
            rel_pre = _quat_inv_rotate_vec(palm_q_pre, can_pos_pre - palm_pos_pre)
            up_w = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).unsqueeze(0).expand(nw, -1)
            up_palm = _quat_inv_rotate_vec(palm_q_pre, up_w)
            self.rel_at_onset = torch.where(trigger_load.unsqueeze(-1), rel_pre, self.rel_at_onset)
            self.up_in_palm_onset = torch.where(trigger_load.unsqueeze(-1), up_palm, self.up_in_palm_onset)
            cnt_clamped = torch.clamp(self.pre_f_count, min=1, max=self._pre_ring_len).float()
            pre_mean = self.pre_f_ring.sum(dim=-1) / cnt_clamped
            self.pre_f_at_onset = torch.where(trigger_load, pre_mean, self.pre_f_at_onset)

        active_load = self.load_state == 1
        self.ext_fz_t = torch.where(active_load, -self.load_ratio * self.mass_kg * 9.81, torch.zeros_like(self.ext_fz_t))
        self.load_elapsed_s = torch.where(active_load, self.load_elapsed_s + self.ctrl_dt_s, self.load_elapsed_s)
        finish_load = active_load & (self.load_elapsed_s >= 3.20)
        self.load_state = torch.where(finish_load, torch.full_like(self.load_state, 2), self.load_state)

        # Push ext_fz to Warp GPU array (zero CPU copy!)
        wp.to_torch(mon["ext_fz"]).copy_(self.ext_fz_t)

        # 3. Step 70 physics substeps with exact linear interpolation
        mon["max_pen_step"].zero_()
        mon["max_f_hand_step"].zero_()
        mon["sum_f_hand_step"].zero_()

        u0_c = torch.clamp(self.u_prev_pub, self._env.lower, self._env.upper)
        u1_c = torch.clamp(u_next_pub, self._env.lower, self._env.upper)
        self._env._u0_rt = u0_c * self._env.signs + self._env.offsets
        self._env._du_rt = (u1_c - u0_c) * self._env.signs
        self._env._substep_k = 0
        self._env._substep_n = self.decimation
        self._env._interp_mode = True
        self._env.step(self._dummy_act)

        self.step_idx += 1
        delta_res = res_r - self.prev_res_r
        self.u_prev_pub = u_next_pub
        self.u_prev_r = u_cmd_r
        self.prev_res_r = res_r

        # 4. Read post-step physics truth & compute exact S1 judge-aligned reward
        can_pose = self._env.objects["test_can_heavy"].data.root_pose_w.torch
        can_vel = self._env.objects["test_can_heavy"].data.root_vel_w.torch[:, :3]
        can_pos = can_pose[:, :3] - orig
        palm_pose = self._env.robot.data.body_pose_w.torch[:, self._palm_body_idx]
        palm_pos = palm_pose[:, :3] - orig
        palm_vel = self._env.robot.data.body_vel_w.torch[:, self._palm_body_idx, :3]
        palm_ang = self._env.robot.data.body_vel_w.torch[:, self._palm_body_idx, 3:]
        palm_q = palm_pose[:, 3:]

        f_can_pad = wp.to_torch(mon["f_can_pad"]).clone()
        f_hand_max = wp.to_torch(mon["max_f_hand_step"]).clone()
        f_hand_mean = wp.to_torch(mon["sum_f_hand_step"]).clone() / float(self.decimation)
        f_support = wp.to_torch(mon["f_can_support"]).clone()
        max_pen = wp.to_torch(mon["max_pen_step"]).clone()

        n_can_pads = (f_can_pad > 0.25).sum(dim=-1)
        on_support = f_support > 0.25
        rel_vel = can_vel - palm_vel - torch.cross(palm_ang, can_pos - palm_pos, dim=-1)
        rel_spd = torch.linalg.norm(rel_vel, dim=-1)
        held = (n_can_pads >= 2) & (~on_support) & (rel_spd <= 0.05)
        lift = can_pos[:, 2] - self.init_can_pos[:, 2]
        airborne = (lift >= 0.015) & (~on_support) & (f_hand_mean > 0.25)
        f_req = self.mass_kg * 9.81 / self.mu_s
        budget_ratio = f_hand_mean / f_req

        # Update rolling pre-load ring buffer while lifted & before load onset
        record_pre = self.st_lift & (self.load_state == 0)
        if record_pre.any():
            self.pre_f_ring = torch.where(
                record_pre.unsqueeze(-1),
                torch.cat([self.pre_f_ring[:, 1:], f_hand_mean.unsqueeze(-1)], dim=-1),
                self.pre_f_ring,
            )
            self.pre_f_count = torch.where(record_pre, torch.clamp(self.pre_f_count + 1, max=self._pre_ring_len), self.pre_f_count)

        rew = torch.zeros(nw, dtype=torch.float32, device=self.device)
        clean_step = (f_hand_max <= 28.0) & (max_pen <= 0.0024)

        # --- Exact 2000Hz Sustained Violations FIRST (so every stage bonus sees true cleanliness!) ---
        viol_f_now = wp.to_torch(mon["viol_f_hit"]) > 0
        new_f_viol = (~self.viol_force) & viol_f_now
        self.viol_force = self.viol_force | new_f_viol

        viol_p_now = wp.to_torch(mon["viol_p_hit"]) > 0
        new_p_viol = (~self.viol_pen) & viol_p_now
        self.viol_pen = self.viol_pen | new_p_viol

        falling = self.st_grasp & (~on_support) & (f_hand_mean <= 0.25)
        self.cnt_drop = torch.where(falling, self.cnt_drop + 1, torch.zeros_like(self.cnt_drop))
        new_drop = (~self.viol_drop) & (self.cnt_drop >= self._steps_drop)
        self.viol_drop = self.viol_drop | new_drop

        clean_fp = (~self.viol_force) & (~self.viol_pen)

        # --- Strictly-Positive Exponential Safety Shaping (ZERO suicide hack! Sharp gradient from 150N/10mm/4x -> clean!) ---
        # Scale all per-step dense shaping terms by `ps = phase_scale` so episode reward integrals stay
        # identical across 28.57 Hz / 100 Hz / 200 Hz relative to one-shot stage/clean-place jackpots.
        f_clean_score = torch.exp(-torch.clamp(f_hand_max - 14.0, min=0.0) / 14.0)
        p_clean_score = torch.exp(-torch.clamp(max_pen - 0.0012, min=0.0) / 0.0012)
        og_clean_score = torch.exp(-torch.clamp(budget_ratio - 1.15, min=0.0) / 0.45)
        # Earned ONLY when actively contacting the can (0.0 in free air -> avoiding can ALWAYS gets 0!)
        in_contact = n_can_pads >= 1
        rew += in_contact.float() * ((0.28 * f_clean_score + 0.32 * p_clean_score) * ps)

        # --- Stage 1: grasp (held sustained 0.10s) ---
        pre_grasp = ~self.st_grasp
        thumb_c = f_can_pad[:, 0] > 0.25
        opp_c = (f_can_pad[:, 1:4] > 0.25).any(dim=-1)
        safe_touch = (f_hand_max <= 22.0) & (max_pen <= 0.0022)
        rew += (pre_grasp & thumb_c & opp_c & safe_touch).float() * (0.18 * ps)
        rew += (pre_grasp & (n_can_pads >= 2) & safe_touch).float() * (0.10 * ps)
        self.cnt_grasp = torch.where(held, self.cnt_grasp + 1, torch.zeros_like(self.cnt_grasp))
        new_grasp = (~self.st_grasp) & (self.cnt_grasp >= self._steps_grasp)
        self.st_grasp = self.st_grasp | new_grasp
        rew += new_grasp.float() * 8.0 + (new_grasp & clean_fp).float() * 14.0

        # --- Stage 2: lift (>= 0.05m & held) + dense lift up to 0.17m ---
        lift_clamped = torch.clamp(lift, 0.0, 0.17)
        lift_delta = lift_clamped - self.prev_lift
        self.prev_lift = lift_clamped
        rew += torch.where(self.st_grasp & (~self.st_load) & held, 12.0 * lift_delta, torch.zeros_like(rew))
        rew += (self.st_grasp & (~self.st_lift) & held).float() * (0.40 * og_clean_score * ps)
        new_lift = self.st_grasp & (~self.st_lift) & (lift >= 0.05) & held
        self.st_lift = self.st_lift | new_lift
        rew += new_lift.float() * 8.0 + (new_lift & clean_fp).float() * 14.0

        # Pre-load grip budget shaping (huge strictly-positive exp bonus: pulls budget 4.0x -> 1.15-1.55x cleanly!)
        pre_load_air = self.st_lift & (self.load_state == 0) & airborne
        rew += (pre_load_air & held).float() * (0.90 * og_clean_score * ps)
        rew += (self.lift_ready & (self.load_state == 0) & held & (budget_ratio <= 1.80)).float() * (0.25 * ps)

        # --- Stage 3: load (applied & airborne) + huge positive bonus for NO overgrip_before_load ---
        new_load = self.st_lift & (~self.st_load) & (self.load_state == 1) & airborne
        self.st_load = self.st_load | new_load
        onset_overgrip = new_load & ((self.pre_f_at_onset / f_req) > 1.92)
        self.viol_overgrip = self.viol_overgrip | onset_overgrip
        rew += new_load.float() * 6.0
        rew += (new_load & (~onset_overgrip)).float() * 45.0
        rew += (new_load & clean_fp).float() * 14.0

        clean_all = clean_fp & (~self.viol_overgrip) & (~self.viol_drop)

        # --- Stage 4: arrest (down_slip <= 0.02m & held sustained 0.50s = 15 steps) ---
        in_shock_window = self.st_load & (self.load_state >= 1)
        rel_now = _quat_inv_rotate_vec(palm_q, can_pos - palm_pos)
        down_slip_now = -((rel_now - self.rel_at_onset) * self.up_in_palm_onset).sum(dim=-1)
        self.down_slip = torch.where(in_shock_window & airborne, torch.clamp(down_slip_now, min=0.0), self.down_slip)
        self.max_slip = torch.where(in_shock_window & airborne, torch.maximum(self.max_slip, self.down_slip), self.max_slip)

        during_load = self.st_load & (self.load_state == 1)
        prompt_rise = (
            during_load
            & (~self.grip_responded)
            & (self.load_elapsed_s <= 0.45)
            & (self.pre_f_at_onset > 0.5)
            & (f_hand_mean >= 1.30 * self.pre_f_at_onset)
            & (f_hand_max <= 30.0)
            & (max_pen <= 0.0025)
        )
        self.grip_responded = self.grip_responded | prompt_rise
        rew += prompt_rise.float() * 12.0

        # Dense strictly-positive anti-slip & clean safety reward during shock
        slip_score = torch.exp(-torch.clamp(self.down_slip - 0.004, min=0.0) / 0.010)
        rew += (during_load & held).float() * ((0.25 * slip_score + 0.15 * clean_step.float()) * ps)

        arrest_ok = self.st_load & held & (self.down_slip <= 0.020)
        self.cnt_arrest = torch.where(arrest_ok, self.cnt_arrest + 1, torch.zeros_like(self.cnt_arrest))
        new_arrest = self.st_load & (~self.st_arrest) & (self.cnt_arrest >= self._steps_arrest)
        self.st_arrest = self.st_arrest | new_arrest
        slip_qual = torch.clamp((0.020 - self.down_slip) / 0.015, 0.0, 1.0)
        rew += new_arrest.float() * 14.0
        rew += (new_arrest & (~self.viol_overgrip)).float() * 16.0
        rew += (new_arrest & clean_all).float() * (26.0 + 10.0 * slip_qual)

        # --- Stage 5: lift_hold (lift >= 0.15m & held sustained 2.00s after arrest) ---
        hold_ok = self.st_arrest & (lift >= 0.15) & held
        self.cnt_hold = torch.where(hold_ok, self.cnt_hold + 1, torch.zeros_like(self.cnt_hold))
        rew += (self.st_arrest & (~self.st_lift_hold) & hold_ok).float() * (0.08 * ps)
        rew += (self.st_arrest & (~self.st_lift_hold) & hold_ok & clean_all & clean_step).float() * (0.14 * ps)
        new_hold = self.st_arrest & (~self.st_lift_hold) & (self.cnt_hold >= self._steps_hold)
        self.st_lift_hold = self.st_lift_hold | new_hold
        rew += new_hold.float() * 8.0 + (new_hold & clean_all).float() * 14.0

        # --- Stage 6: transport (XY travel >= 0.25m & held) ---
        travel_xy = torch.linalg.norm(can_pos[:, :2] - self.init_can_pos[:, :2], dim=-1)
        pad_dist = torch.linalg.norm(can_pos[:, :2] - self.pad_pos[:, :2], dim=-1)
        pad_progress = self.prev_pad_dist - pad_dist
        self.prev_pad_dist = pad_dist
        rew += torch.where(self.st_lift_hold & (~self.st_place) & held, 10.0 * pad_progress, torch.zeros_like(rew))
        rew += (self.st_lift_hold & (~self.st_place) & held & clean_all & clean_step).float() * (0.12 * ps)
        new_trans = self.st_lift_hold & (~self.st_transport) & (travel_xy >= 0.25) & held
        self.st_transport = self.st_transport | new_trans
        rew += new_trans.float() * 10.0 + (new_trans & clean_all).float() * 15.0

        # --- Stage 7: place (can inside target_pad ±0.052m XY & settled z on pad for 2.0s) ---
        in_pad_xy = (torch.abs(can_pos[:, 0] - self.pad_pos[:, 0]) <= 0.052) & (
            torch.abs(can_pos[:, 1] - self.pad_pos[:, 1]) <= 0.052
        )
        can_dz_pad = can_pos[:, 2] - self.pad_pos[:, 2]
        can_spd = torch.linalg.norm(can_vel, dim=-1)
        in_pad_region = in_pad_xy & (can_dz_pad >= 0.035) & (can_dz_pad <= 0.095) & (can_spd <= 0.04) & on_support
        self.cnt_place = torch.where(self.st_transport & in_pad_region, self.cnt_place + 1, torch.zeros_like(self.cnt_place))
        rew += (self.st_transport & (~self.st_place) & in_pad_region).float() * (0.14 * ps)
        rew += (self.st_transport & in_pad_region & (n_can_pads == 0) & clean_step).float() * (0.22 * ps)
        new_place = self.st_transport & (~self.st_place) & (self.cnt_place >= self._steps_place)
        self.st_place = self.st_place | new_place
        rew += new_place.float() * 20.0

        # HUGE Judge-Aligned Clean-Completion Jackpots on place (mirrors 60*S + 10*S*Q!)
        if new_place.any():
            rew += (new_place & (~self.viol_force)).float() * 20.0
            rew += (new_place & (~self.viol_pen)).float() * 25.0
            rew += (new_place & (~self.viol_overgrip)).float() * 25.0
            rew += (new_place & clean_all).float() * 90.0

        # Only true drop & tiny smoothness reg are negative (suicide hack mathematically impossible!)
        rew -= new_drop.float() * 3.0
        rew -= 0.015 * delta_res.pow(2).sum(dim=-1) + (0.001 * ps) * res_r.pow(2).sum(dim=-1)

        # Episode termination: completed place, true physics explosion, dropped/knocked-can, or max_steps
        q_now_all = self._env.robot.data.joint_pos.torch
        bp_nan_can = ~torch.isfinite(can_pos).all(dim=-1)
        bp_nan_q = ~torch.isfinite(q_now_all).all(dim=-1)
        bp_low_z = can_pos[:, 2] < 0.72
        bp_hi_spd = can_spd > 4.0
        bp_hi_pen = max_pen > 0.040
        bad_physics = bp_nan_can | bp_nan_q | bp_low_z | bp_hi_spd | bp_hi_pen
        if bad_physics.any() and getattr(self, "_bp_log_cnt", 0) < 8:
            self._bp_log_cnt = getattr(self, "_bp_log_cnt", 0) + 1
            b_ids = torch.nonzero(bad_physics, as_tuple=False).squeeze(-1)[:4].tolist()
            print(
                f"[BAD_PHYS #{self._bp_log_cnt}] ids={b_ids} steps={self.step_idx[b_ids].tolist()} "
                f"nanC={bp_nan_can[b_ids].tolist()} nanQ={bp_nan_q[b_ids].tolist()} "
                f"z={can_pos[b_ids,2].tolist()} spd={can_spd[b_ids].tolist()} pen={max_pen[b_ids].tolist()}",
                flush=True,
            )
        rew -= bad_physics.float() * 3.0
        can_tipped_early = (~self.st_grasp) & (self.step_idx >= self._steps_tipped_early) & (can_pos[:, 2] < self.init_can_pos[:, 2] - 0.015)
        rew -= can_tipped_early.float() * 2.0
        missed_grasp_late = (~self.st_grasp) & (self.step_idx >= self._steps_missed_late)
        dropped_late = self.viol_drop | (self.st_load & (~self.st_transport) & on_support & (lift < 0.02))
        terminated = self.st_place | dropped_late | can_tipped_early | missed_grasp_late | bad_physics
        truncated = self.step_idx >= self.max_steps
        dones = terminated | truncated

        # Scale rewards cleanly by 0.05 so episode returns lie in [0, ~24] for crisp Critic regression
        rew = torch.clamp(torch.nan_to_num(rew, nan=-5.0, posinf=180.0, neginf=-10.0), -10.0, 180.0) * 0.05
        self.ep_ret += rew

        # Collect finished episode stats BEFORE resetting done envs
        info: dict[str, Any] = {}
        done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            any_viol = self.viol_overgrip[done_ids] | self.viol_force[done_ids] | self.viol_pen[done_ids] | self.viol_drop[done_ids]
            clean_pass = self.st_place[done_ids] & (~any_viol)
            info["finished"] = {
                "n": int(done_ids.numel()),
                "ret": float(self.ep_ret[done_ids].mean().item()),
                "pass_rate": float(clean_pass.float().mean().item()),
                "grasp": float(self.st_grasp[done_ids].float().mean().item()),
                "lift": float(self.st_lift[done_ids].float().mean().item()),
                "load": float(self.st_load[done_ids].float().mean().item()),
                "arrest": float(self.st_arrest[done_ids].float().mean().item()),
                "lift_hold": float(self.st_lift_hold[done_ids].float().mean().item()),
                "transport": float(self.st_transport[done_ids].float().mean().item()),
                "place": float(self.st_place[done_ids].float().mean().item()),
                "viol_overgrip": float(self.viol_overgrip[done_ids].float().mean().item()),
                "viol_force": float(self.viol_force[done_ids].float().mean().item()),
                "viol_pen": float(self.viol_pen[done_ids].float().mean().item()),
                "viol_drop": float(self.viol_drop[done_ids].float().mean().item()),
                "mean_ep_len": float(self.step_idx[done_ids].float().mean().item()),
            }
            self.reset_envs(done_ids)

        info["terminated"] = terminated
        info["truncated"] = truncated
        actor_obs, critic_obs = self._compute_obs(add_noise=True)
        return actor_obs, critic_obs, rew, dones, info

    def close(self) -> None:
        if getattr(self, "_env", None) is not None:
            try:
                self._env.close()
            finally:
                self._env = None
        if getattr(self, "_sim_ctx", None) is not None:
            try:
                self._sim_ctx.__exit__(None, None, None)
            finally:
                self._sim_ctx = None
