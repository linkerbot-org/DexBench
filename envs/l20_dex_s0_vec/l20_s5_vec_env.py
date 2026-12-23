"""GPU-vectorized MJWarp L20 S5 bimanual tactile handover env (46-DoF, 28.57 Hz, 5x12x6 tactile).

Matches official L20 s5_rollout.py / S5ClosedLoopEnv physics 1:1:
  - 2000 Hz MJWarp implicitfast/elliptic, decimation=70 (28.57 Hz, 35 ms/step)
  - robot-fixed-lift.usda, 46 active joints + 10 passive follower joints (stiffness=0, damping=0)
  - ARM_L_START, ARM_R_START, L_OPEN, ITEM_TABLE_POS + [0, 0, 0.001]
  - S5_HAND_CAP_SCALE=3.0 (thumb=0.34, i/m/r=0.20, pinky=0.06, * scale, clamped to USD limit)
  - kp*0.12, kd*0.30 on hand joints; geom_solref=(0.025, 1.0) + harden_tabletop_*
  - RL_FINGERTIP_TORSION_M=0.0025 + handover_item torsion=0.0025
  - Exact LinkerHand L20 left & right distal pad geometry (max_plane_offset_m=0.006)
  - Exact judge.py stages (donor_hold -> overlap -> receiver_hold -> place) & violations
  - ZERO privileged state in 297-D bimanual Actor obs; train-seed firewall [1, 19999].
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import warp as wp

from _bootstrap import rewrite_runtime_asset_roots, setup_l20_paths

setup_l20_paths()

from l20_common import (  # noqa: E402
    L20_L_PAD_COL_HALF,
    L20_L_PAD_ORIG_X,
    L20_L_PAD_ORIG_Y,
    L20_L_PAD_ORIG_Z,
    L20_L_PAD_ROW_HALF,
    L20_MAX_PLANE_OFFSET_M,
    L20_R_PAD_COL_HALF,
    L20_R_PAD_ORIG_X,
    L20_R_PAD_ORIG_Y,
    L20_R_PAD_ORIG_Z,
    L20_R_PAD_ROW_HALF,
    LOWER_46_NP,
    S5_ACTOR_SINGLE_DIM,
    S5_MAX_EP_STEPS,
    UPPER_46_NP,
    assert_train_seed,
    build_bimanual_l20_actor_obs,
    tactile_features_from_gpu_forces_l20,
)

PRIV_DIM = 40


@wp.kernel
def _k_l20_s5_vec_contacts(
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
    l_orig_x: wp.array(dtype=float),
    l_orig_y: wp.array(dtype=float),
    l_orig_z: wp.array(dtype=float),
    l_row_half: wp.array(dtype=float),
    l_col_half: wp.array(dtype=float),
    r_orig_x: wp.array(dtype=float),
    r_orig_y: wp.array(dtype=float),
    r_orig_z: wp.array(dtype=float),
    r_row_half: wp.array(dtype=float),
    r_col_half: wp.array(dtype=float),
    nw: int,
    f_ext_l: wp.array2d(dtype=float),
    row_l: wp.array2d(dtype=float),
    col_l: wp.array2d(dtype=float),
    f_ext_r: wp.array2d(dtype=float),
    row_r: wp.array2d(dtype=float),
    col_r: wp.array2d(dtype=float),
    f_item_l: wp.array2d(dtype=float),
    f_item_r: wp.array2d(dtype=float),
    f_item_l_any: wp.array(dtype=float),
    f_item_r_any: wp.array(dtype=float),
    f_item_sup: wp.array(dtype=float),
    f_item_bin: wp.array(dtype=float),
    max_pen_step: wp.array(dtype=float),
):
    """Roles: 0=handover_item, 1=place_bin, 2..6=left distal thumb..pinky, 7=other left hand,
    8..12=right distal thumb..pinky, 13=other right hand, 14=support(safety_pad/table/ground)."""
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
    pen = wp.max(0.0, -dist[i])
    if pen > 0.0:
        wp.atomic_max(max_pen_step, w, pen)
    f_lin = wp.spatial_top(force[i])
    mag = wp.max(0.0, -wp.dot(normal[i], f_lin))
    if mag <= 0.0:
        return
    ra = shape_role[sa]
    rb = shape_role[sb]

    # Left distal pads (roles 2..6) — LinkerHand L20: row_ax=[0,0,-1], col_ax=[0,1,0], nrm=[1,0,0]
    pad_s = -1
    pad_f = -1
    other_s = -1
    if 2 <= ra <= 6 and is_external[sb] == 1:
        pad_s = sa
        pad_f = ra - 2
        other_s = sb
    elif 2 <= rb <= 6 and is_external[sa] == 1:
        pad_s = sb
        pad_f = rb - 2
        other_s = sa
    if pad_s >= 0:
        b_pad = shape_body[pad_s]
        if b_pad >= 0:
            p_loc = wp.transform_point(wp.transform_inverse(body_q[b_pad]), point[i])
            if wp.abs(p_loc[0] - l_orig_x[pad_f]) <= 0.006:
                r_u = wp.clamp(-(p_loc[2] - l_orig_z[pad_f]) / l_row_half[pad_f], -1.0, 1.0)
                c_u = wp.clamp((p_loc[1] - l_orig_y[pad_f]) / l_col_half[pad_f], -1.0, 1.0)
                wp.atomic_add(f_ext_l, w, pad_f, mag)
                wp.atomic_add(row_l, w, pad_f, mag * r_u)
                wp.atomic_add(col_l, w, pad_f, mag * c_u)
        if shape_role[other_s] == 0:
            wp.atomic_add(f_item_l, w, pad_f, mag)

    # Right distal pads (roles 8..12) — LinkerHand L20: row_ax=[0,0,-1], col_ax=[0,1,0], nrm=[1,0,0]
    rpad_s = -1
    rpad_f = -1
    rother_s = -1
    if 8 <= ra <= 12 and is_external[sb] == 1:
        rpad_s = sa
        rpad_f = ra - 8
        rother_s = sb
    elif 8 <= rb <= 12 and is_external[sa] == 1:
        rpad_s = sb
        rpad_f = rb - 8
        rother_s = sa
    if rpad_s >= 0:
        b_pad = shape_body[rpad_s]
        if b_pad >= 0:
            p_loc = wp.transform_point(wp.transform_inverse(body_q[b_pad]), point[i])
            if wp.abs(p_loc[0] - r_orig_x[rpad_f]) <= 0.006:
                r_u = wp.clamp(-(p_loc[2] - r_orig_z[rpad_f]) / r_row_half[rpad_f], -1.0, 1.0)
                c_u = wp.clamp((p_loc[1] - r_orig_y[rpad_f]) / r_col_half[rpad_f], -1.0, 1.0)
                wp.atomic_add(f_ext_r, w, rpad_f, mag)
                wp.atomic_add(row_r, w, rpad_f, mag * r_u)
                wp.atomic_add(col_r, w, rpad_f, mag * c_u)
        if shape_role[rother_s] == 0:
            wp.atomic_add(f_item_r, w, rpad_f, mag)

    if (ra == 0 and (2 <= rb <= 7)) or (rb == 0 and (2 <= ra <= 7)):
        wp.atomic_add(f_item_l_any, w, mag)
    if (ra == 0 and (8 <= rb <= 13)) or (rb == 0 and (8 <= ra <= 13)):
        wp.atomic_add(f_item_r_any, w, mag)
    if (ra == 0 and (rb == 1 or rb == 14)) or (rb == 0 and (ra == 1 or ra == 14)):
        wp.atomic_add(f_item_sup, w, mag)
    if (ra == 0 and rb == 1) or (rb == 0 and ra == 1):
        wp.atomic_add(f_item_bin, w, mag)


class L20S5VecResidualEnv:
    def __init__(
        self,
        u_nom_doc: dict[str, Any],
        vis_grid_doc: dict[str, Any],
        *,
        num_envs: int = 128,
        hist_len: int = 2,
        alpha_arm: float = 0.035,
        alpha_hand: float = 0.16,
        hand_roll_scale: float = 0.25,
        ema_beta_arm: float = 0.12,
        ema_beta_hand: float = 0.25,
        vis_noise_m: float = 0.0020,
        seed: int = 42,
        decimation: int = 70,
        max_steps: int = S5_MAX_EP_STEPS,
    ) -> None:
        import common_sim as csim
        import s5_rollout as s5
        from pxr import Usd, UsdPhysics
        from closed_loop.envs import _install_fast_implicit_actuators
        from common_paths import RL_ROOT, ROBOT_USDA, SIL_ROOT, TASK_CONFIGS
        from vbd_common import harden_tabletop_authority_on_stage, harden_tabletop_mj_solref

        self.num_envs = int(num_envs)
        self.hist_len = int(hist_len)
        self.decimation = int(decimation)
        self.ctrl_dt_s = float(self.decimation) / 2000.0
        self.max_steps = int(max_steps)
        self.ema_beta_arm = float(ema_beta_arm)
        self.ema_beta_hand = float(ema_beta_hand)
        self.vis_noise_m = float(vis_noise_m)
        self.train_seed = assert_train_seed(seed)
        self.rng = np.random.default_rng(self.train_seed)
        self._s5 = s5

        os.environ["RL_FINGERTIP_TORSION_M"] = ".0025"
        csim.ensure_sim_eula()
        from vtla_s1_s7_eval.o6_envs import _setup_isaaclab_paths

        _setup_isaaclab_paths()
        for _extra in ("/opt/isaaclab-newton/source/isaaclab_contrib",):
            if os.path.isdir(_extra) and _extra not in sys.path:
                sys.path.insert(0, _extra)
        import newton
        import newton_asset_adapter

        newton_asset_adapter.install()
        # Match s5_rollout.py torsion on handover_item
        orig_add_usd = newton.ModelBuilder.add_usd
        if not getattr(orig_add_usd, "_l20_s5_torsion_ext", False):
            def _add_usd_s5(builder, *args, **kwargs):
                res = orig_add_usd(builder, *args, **kwargs)
                for path, idx in res["path_shape_map"].items():
                    if "/Objects/handover_item/" in str(path):
                        builder.shape_material_mu_torsional[idx] = 0.0025
                return res
            _add_usd_s5._l20_s5_torsion_ext = True
            newton.ModelBuilder.add_usd = _add_usd_s5

        self._install_vec_hooks()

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

        world_json_path = Path(TASK_CONFIGS["s5_tactile_handover"]["world_json"])
        world_raw = json.loads(rewrite_runtime_asset_roots(world_json_path.read_text(encoding="utf-8"), SIL_ROOT))
        rows = world_raw["world"]["joint_rows"]
        follower_rows = world_raw["world"]["follower_rows"]
        with Path(TASK_CONFIGS["s5_tactile_handover"]["physics_jsonl"]).open("r", encoding="utf-8") as fh:
            snap0 = json.loads(fh.readline())["snapshot"]
        saved_objs = {o["object_id"]: o for o in snap0["objects"] if "::" not in o["object_id"]}
        saved_objs["handover_item"]["world_position_m"] = (s5.ITEM_TABLE_POS + np.array([0.0, 0.0, 0.001])).tolist()
        saved_objs["handover_item"]["world_orientation_wxyz"] = [1.0, 0.0, 0.0, 0.0]

        robot_stage = Usd.Stage.Open(str(ROBOT_USDA))
        arm_l_ids = [i for i, r in enumerate(rows) if r["runtime_name"].startswith("arm_left")]
        arm_r_ids = [i for i, r in enumerate(rows) if r["runtime_name"].startswith("arm_right")]
        hand_l_ids = [i for i, r in enumerate(rows) if r["runtime_name"].startswith("hand_left")]
        q_rt0_vec = np.array([float(snap0["runtime_dof_positions_rad"][r["runtime_index"]]) for r in rows], dtype=np.float64)
        for k_a, idx_a in enumerate(arm_l_ids):
            q_rt0_vec[idx_a] = float(s5.ARM_L_START[k_a]) * rows[idx_a]["public_to_runtime_sign"] + rows[idx_a]["zero_offset_rad"]
        for k_a, idx_a in enumerate(arm_r_ids):
            q_rt0_vec[idx_a] = float(s5.ARM_R_START[k_a]) * rows[idx_a]["public_to_runtime_sign"] + rows[idx_a]["zero_offset_rad"]
        for k_h, idx_h in enumerate(hand_l_ids):
            r_h = rows[idx_h]
            pub_h = float(np.clip(s5.L_OPEN[k_h], r_h["public_command_range_rad"][0], r_h["public_command_range_rad"][1]))
            q_rt0_vec[idx_h] = pub_h * r_h["public_to_runtime_sign"] + r_h["zero_offset_rad"]

        hand_cap_scale = float(os.environ.get("S5_HAND_CAP_SCALE", str(s5.S5_HAND_CAP_SCALE)))
        initial, actuators = {}, {}
        snap0_pub = np.zeros(len(rows), dtype=np.float32)
        for row_i, row in enumerate(rows):
            rn = row["runtime_name"]
            q_rt0 = float(q_rt0_vec[row_i])
            initial[rn] = q_rt0
            snap0_pub[row_i] = (q_rt0 - row["zero_offset_rad"]) / row["public_to_runtime_sign"]
            prim = robot_stage.GetPrimAtPath(row["usd_prim"])
            drive = UsdPhysics.DriveAPI(prim, "angular") if prim and prim.IsValid() else None
            limit = float(drive.GetMaxForceAttr().Get()) if (drive and drive.GetMaxForceAttr().Get() is not None) else 4.0
            is_hand = "hand_" in rn
            if not is_hand:
                cap = limit
            elif "thumb" in rn:
                cap = min(limit, 0.34 * hand_cap_scale)
            elif any(tok in rn for tok in ("index", "middle", "ring")):
                cap = min(limit, 0.20 * hand_cap_scale)
            else:
                cap = min(limit, 0.06 * hand_cap_scale)
            actuators[rn] = ImplicitActuatorCfg(
                joint_names_expr=[rn],
                effort_limit_sim=cap,
                stiffness=row["runtime_kp"] * (0.12 if is_hand else 1.0),
                damping=row["runtime_kd"] * (0.30 if is_hand else 1.0),
            )
        pub_by_name = {rows[i]["public_name"]: float(snap0_pub[i]) for i in range(len(rows))}
        for frow in follower_rows:
            fn = frow["runtime_name"]
            if "leader_public_name" in frow and frow["leader_public_name"] in pub_by_name:
                initial[fn] = (
                    float(frow["public_to_runtime_sign"])
                    * (pub_by_name[frow["leader_public_name"]] * float(frow["mimic_coefficient"]) + float(frow["mimic_offset_rad"]))
                    + float(frow["zero_offset_rad"])
                )
            else:
                initial[fn] = float(snap0["runtime_dof_positions_rad"][frow["runtime_index"]])
            actuators[fn] = ImplicitActuatorCfg(joint_names_expr=[fn], stiffness=0.0, damping=0.0)

        n_act, nw = len(rows), self.num_envs

        @configclass
        class _L20S5VecCfg(DirectRLEnvCfg):
            seed = self.train_seed
            decimation = self.decimation
            episode_length_s = 36.0
            action_space = n_act
            observation_space = n_act
            state_space = 0
            sim = SimulationCfg(
                dt=0.0005,
                render_interval=self.decimation,
                physics=NewtonCfg(
                    solver_cfg=MJWarpSolverCfg(
                        njmax=3072,
                        nconmax=1536,
                        integrator="implicitfast",
                        cone=os.environ.get("S5_CONE", "elliptic"),
                        impratio=float(os.environ.get("S5_IMPRATIO", "10.0")),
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

        class _L20S5VecDirectEnv(DirectRLEnv):
            def __init__(self_env, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self_env.signs = torch.tensor([r["public_to_runtime_sign"] for r in rows], device=self_env.device, dtype=torch.float32)
                self_env.offsets = torch.tensor([r["zero_offset_rad"] for r in rows], device=self_env.device, dtype=torch.float32)
                self_env._pub_idx = [self_env.robot.joint_names.index(r["runtime_name"]) for r in rows]
                self_env._pub_idx_t = torch.tensor(self_env._pub_idx, device=self_env.device, dtype=torch.long)
                self_env.target = self_env.robot.data.default_joint_pos.torch.clone()
                self_env.applied_target = self_env.target.clone()
                self_env._interp_mode = False
                self_env._u0_rt = torch.zeros((nw, n_act), device=self_env.device, dtype=torch.float32)
                self_env._du_rt = torch.zeros((nw, n_act), device=self_env.device, dtype=torch.float32)
                self_env._substep_k = 0
                self_env._substep_n = self.decimation
                self_env._apply_custom_solref()

            def _apply_custom_solref(self_env):
                solver = self_env.sim.physics_manager._solver
                mj, mw = solver.mj_model, solver.mjw_model
                flags = mw.jnt_actfrclimited.numpy()
                limits_arr = mw.jnt_actfrcrange.numpy()
                f = flags.reshape(-1, mj.njnt)
                r_arr = limits_arr.reshape(-1, mj.njnt, 2)
                for row in rows:
                    rn = row["runtime_name"]
                    j = next(j for j in range(mj.njnt) if mj.joint(j).name.endswith(rn))
                    lim = float(actuators[rn].effort_limit_sim)
                    f[:, j] = True
                    r_arr[:, j, :] = [-lim, lim]
                    mj.jnt_actfrclimited[j] = True
                    mj.jnt_actfrcrange[j] = [-lim, lim]
                mw.jnt_actfrclimited.assign(flags)
                mw.jnt_actfrcrange.assign(limits_arr)
                refs = mw.geom_solref.numpy()
                refs[..., 0], refs[..., 1] = 0.025, 1.0
                mj.geom_solref[:, 0], mj.geom_solref[:, 1] = 0.025, 1.0
                mw.geom_solref.assign(refs)
                harden_tabletop_mj_solref(mj, mw, solver=solver)

            def _setup_scene(self_env):
                spawn = UsdFileCfg(usd_path=str(ROBOT_USDA))
                spawn.func("/World/envs/env_0/Asset", spawn)
                harden_tabletop_authority_on_stage(root_prefix="/World/envs/env_0/Asset")
                self_env.robot = Articulation(self_env.cfg.robot_cfg)
                self_env.scene.articulations["robot"] = self_env.robot
                from isaaclab.sim.utils.prims import create_prim

                create_prim("/World/envs/env_0/Objects")
                self_env.objects = {}
                fallback_dir = Path("/tmp/vtla_l20_s5_assets")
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
                    out_usd = RL_ROOT / "assets" / f"s5-{name}.usda"
                    if not out_usd.is_file():
                        fallback_dir.mkdir(parents=True, exist_ok=True)
                        out_usd = fallback_dir / f"s5-{name}.usda"
                        asset = Usd.Stage.Open(item["visual_mesh_path"])
                        asset.SetEditTarget(asset.GetSessionLayer())
                        if not [p for p in asset.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]:
                            UsdPhysics.RigidBodyAPI.Apply(asset.GetDefaultPrim())
                        asset.Export(str(out_usd))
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
                NewtonManager._register_l20_s5_vec_mon(self_env.sim.physics_manager)

            def _pre_physics_step(self_env, actions):
                pass

            def _apply_action(self_env):
                if not self_env._interp_mode:
                    self_env.applied_target.copy_(self_env.target)
                else:
                    self_env._substep_k += 1
                    frac = float(self_env._substep_k) / float(self_env._substep_n)
                    self_env.applied_target.copy_(self_env.target)
                    self_env.applied_target[:, self_env._pub_idx_t] = self_env._u0_rt + frac * self_env._du_rt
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

        self._cfg = _L20S5VecCfg()
        self._sim_ctx = launch_simulation(self._cfg)
        self._sim_ctx.__enter__()
        self._env = _L20S5VecDirectEnv(self._cfg)
        _install_fast_implicit_actuators(self._env.robot, torch)
        self.device = torch.device(self._env.device)

        self.snap0_pub = torch.tensor(snap0_pub, device=self.device, dtype=torch.float32)
        self.q_lo = torch.tensor(LOWER_46_NP, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_hi = torch.tensor(UPPER_46_NP, device=self.device, dtype=torch.float32).unsqueeze(0)

        h_l = [float(alpha_hand)] * 16
        h_r = [float(alpha_hand)] * 16
        for ri in (4, 7, 10, 13):
            h_l[ri] = float(alpha_hand) * float(hand_roll_scale)
            h_r[ri] = float(alpha_hand) * float(hand_roll_scale)
        self.alpha_vec = torch.tensor(
            [float(alpha_arm)] * 14 + h_l + h_r, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self.ema_beta_vec = torch.tensor(
            [self.ema_beta_arm] * 14 + [self.ema_beta_hand] * 32, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self._dummy_act = torch.zeros((nw, n_act), device=self.device, dtype=torch.float32)

        self.u_nom = u_nom_doc["u_nom"].to(self.device, dtype=torch.float32)
        coords = [float(c) for c in vis_grid_doc["coords"]]
        self.vis_coords_min = coords[0]
        self.vis_coords_max = coords[-1]
        self.vis_coords_step = coords[1] - coords[0]
        self.vis_grid_g = len(coords)
        self.vis_dq_L = vis_grid_doc["dq_grid_L"].to(self.device, dtype=torch.float32)
        self.vis_dq_R = vis_grid_doc["dq_grid_R"].to(self.device, dtype=torch.float32)
        self.vis_w_item_L = vis_grid_doc["w_item_L"].to(self.device, dtype=torch.float32)
        self.vis_w_bin_R = vis_grid_doc["w_bin_R"].to(self.device, dtype=torch.float32)

        self.vis_i_dx = torch.zeros(nw, device=self.device)
        self.vis_i_dy = torch.zeros(nw, device=self.device)
        self.vis_b_dx = torch.zeros(nw, device=self.device)
        self.vis_b_dy = torch.zeros(nw, device=self.device)
        self.step_idx = torch.zeros(nw, device=self.device, dtype=torch.long)
        self.u_prev_pub = self.snap0_pub.unsqueeze(0).expand(nw, -1).clone()
        self.q_prev = self.u_prev_pub.clone()
        self.prev_tac_l = torch.zeros((nw, 20), device=self.device)
        self.prev_tac_r = torch.zeros((nw, 20), device=self.device)
        self.prev_res = torch.zeros((nw, 46), device=self.device)
        self.actor_hist = torch.zeros((nw, self.hist_len, S5_ACTOR_SINGLE_DIM), device=self.device)
        self._orig_mass = float(self._env.objects["handover_item"].data.body_mass.torch[0, 0].item())
        self._orig_inert = self._env.objects["handover_item"].data.body_inertia.torch[0, 0].clone()
        self.item_mass = torch.full((nw,), self._orig_mass, device=self.device)
        self.item_mu = torch.full((nw,), 0.80, device=self.device)
        self._init_trackers()
        self.randomize_item_physics()

    @staticmethod
    def _install_vec_hooks() -> None:
        from isaaclab.physics import PhysicsEvent
        from isaaclab_newton.physics.newton_manager import NewtonManager

        if getattr(NewtonManager, "_l20_s5_vec_hooks_installed", False):
            return
        NewtonManager._l20_s5_vec_hooks_installed = True
        NewtonManager._l20_s5_vec_mon = None
        NewtonManager._pending_extended_contact_attributes.add("force")

        def register_l20_s5_vec_mon(manager):
            NewtonManager._pending_extended_contact_attributes.add("force")

            def _ready(event):
                m = manager.get_model()
                dev, nw = m.device, int(manager._num_envs)
                fingers = ("thumb", "index", "middle", "ring", "pinky")
                roles, ext_flags = [], []
                item_shapes = [[] for _ in range(nw)]
                sw, sb = m.shape_world.numpy(), m.shape_body.numpy()
                for s_idx, lbl in enumerate(m.shape_label):
                    w, b_idx = int(sw[s_idx]), int(sb[s_idx])
                    ext_flags.append(0 if "/Robot/" in lbl else 1)
                    if "/Objects/handover_item/" in lbl:
                        roles.append(0)
                        if 0 <= w < nw:
                            item_shapes[w].append(s_idx)
                    elif "/Objects/place_bin/" in lbl:
                        roles.append(1)
                    elif "hand_left_" in lbl:
                        lbl_link = lbl.rsplit("/", 1)[0]
                        fi_d = next((j for j, fn in enumerate(fingers) if f"_{fn}_distal" in lbl_link), -1)
                        roles.append(2 + fi_d if fi_d >= 0 else 7)
                    elif "hand_right_" in lbl:
                        lbl_link = lbl.rsplit("/", 1)[0]
                        fi_d = next((j for j, fn in enumerate(fingers) if f"_{fn}_distal" in lbl_link), -1)
                        roles.append(8 + fi_d if fi_d >= 0 else 13)
                    elif b_idx < 0 or "/Objects/safety_pad" in lbl or "ground" in lbl.lower() or "/Table" in lbl:
                        roles.append(14)
                    else:
                        roles.append(-1)
                NewtonManager._l20_s5_vec_mon = {
                    "nw": nw,
                    "roles": wp.array(roles, dtype=int, device=dev),
                    "is_external": wp.array(ext_flags, dtype=int, device=dev),
                    "l_orig_x": wp.array(L20_L_PAD_ORIG_X, dtype=float, device=dev),
                    "l_orig_y": wp.array(L20_L_PAD_ORIG_Y, dtype=float, device=dev),
                    "l_orig_z": wp.array(L20_L_PAD_ORIG_Z, dtype=float, device=dev),
                    "l_row_half": wp.array(L20_L_PAD_ROW_HALF, dtype=float, device=dev),
                    "l_col_half": wp.array(L20_L_PAD_COL_HALF, dtype=float, device=dev),
                    "r_orig_x": wp.array(L20_R_PAD_ORIG_X, dtype=float, device=dev),
                    "r_orig_y": wp.array(L20_R_PAD_ORIG_Y, dtype=float, device=dev),
                    "r_orig_z": wp.array(L20_R_PAD_ORIG_Z, dtype=float, device=dev),
                    "r_row_half": wp.array(L20_R_PAD_ROW_HALF, dtype=float, device=dev),
                    "r_col_half": wp.array(L20_R_PAD_COL_HALF, dtype=float, device=dev),
                    "f_ext_l": wp.zeros((nw, 5), dtype=float, device=dev),
                    "row_l": wp.zeros((nw, 5), dtype=float, device=dev),
                    "col_l": wp.zeros((nw, 5), dtype=float, device=dev),
                    "f_ext_r": wp.zeros((nw, 5), dtype=float, device=dev),
                    "row_r": wp.zeros((nw, 5), dtype=float, device=dev),
                    "col_r": wp.zeros((nw, 5), dtype=float, device=dev),
                    "f_item_l": wp.zeros((nw, 5), dtype=float, device=dev),
                    "f_item_r": wp.zeros((nw, 5), dtype=float, device=dev),
                    "f_item_l_any": wp.zeros(nw, dtype=float, device=dev),
                    "f_item_r_any": wp.zeros(nw, dtype=float, device=dev),
                    "f_item_sup": wp.zeros(nw, dtype=float, device=dev),
                    "f_item_bin": wp.zeros(nw, dtype=float, device=dev),
                    "max_pen_step": wp.zeros(nw, dtype=float, device=dev),
                    "item_shapes": item_shapes,
                }

            manager.register_callback(_ready, PhysicsEvent.PHYSICS_READY, order=98, name="l20_s5_vec_mon", wrap_weak_ref=False)

        NewtonManager._register_l20_s5_vec_mon = staticmethod(register_l20_s5_vec_mon)
        old_substeps = NewtonManager._run_solver_substeps.__func__

        def _wrapped(cls, contacts):
            old_substeps(cls, contacts)
            mon = NewtonManager._l20_s5_vec_mon
            if mon is not None and cls._contacts is not None and cls._contacts.force is not None:
                cls._solver.update_contacts(cls._contacts, cls._state_0)
                m, md = cls.get_model(), cls._solver.mjw_data
                for k in (
                    "f_ext_l", "row_l", "col_l", "f_ext_r", "row_r", "col_r",
                    "f_item_l", "f_item_r", "f_item_l_any", "f_item_r_any", "f_item_sup", "f_item_bin",
                ):
                    mon[k].zero_()
                wp.launch(
                    _k_l20_s5_vec_contacts,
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
                        mon["l_orig_x"],
                        mon["l_orig_y"],
                        mon["l_orig_z"],
                        mon["l_row_half"],
                        mon["l_col_half"],
                        mon["r_orig_x"],
                        mon["r_orig_y"],
                        mon["r_orig_z"],
                        mon["r_row_half"],
                        mon["r_col_half"],
                        int(mon["nw"]),
                        mon["f_ext_l"],
                        mon["row_l"],
                        mon["col_l"],
                        mon["f_ext_r"],
                        mon["row_r"],
                        mon["col_r"],
                        mon["f_item_l"],
                        mon["f_item_r"],
                        mon["f_item_l_any"],
                        mon["f_item_r_any"],
                        mon["f_item_sup"],
                        mon["f_item_bin"],
                        mon["max_pen_step"],
                    ],
                    device=m.device,
                )

        NewtonManager._run_solver_substeps = classmethod(_wrapped)

    def _init_trackers(self) -> None:
        nw, d = self.num_envs, self.device
        for a in ("st_donor", "st_overlap", "st_recv", "st_place", "viol_gap", "viol_sup", "viol_pen", "viol_force"):
            setattr(self, a, torch.zeros(nw, dtype=torch.bool, device=d))
        for a in ("cnt_donor", "cnt_overlap", "cnt_recv", "cnt_place", "cnt_gap", "cnt_sup", "cnt_pen", "cnt_fl", "cnt_fr", "overlap_steps"):
            setattr(self, a, torch.zeros(nw, dtype=torch.long, device=d))
        self.ep_max_pen = torch.zeros(nw, device=d)
        self.ep_max_tug = torch.zeros(nw, device=d)
        self.ep_ret = torch.zeros(nw, device=d)
        self.prev_bin_dist = torch.full((nw,), 0.4, device=d)

    def randomize_item_physics(self) -> None:
        nw = self.num_envs
        mon = self._NewtonManager._l20_s5_vec_mon
        m_newton = self._NewtonManager.get_model()
        all_ids = torch.arange(nw, device=self.device, dtype=torch.int64)
        masses = self.rng.uniform(self._orig_mass * 0.75, self._orig_mass * 1.35, size=nw).astype(np.float32)
        mus = self.rng.uniform(0.65, 0.95, size=nw).astype(np.float32)
        self.item_mass = torch.tensor(masses, device=self.device)
        self.item_mu = torch.tensor(mus, device=self.device)
        scale = (self.item_mass / self._orig_mass).view(nw, 1, 1)
        self._env.objects["handover_item"].set_masses_index(masses=self.item_mass.view(nw, 1), body_ids=[0], env_ids=all_ids)
        self._env.objects["handover_item"].set_inertias_index(
            inertias=self._orig_inert.reshape(1, 1, -1).expand(nw, 1, -1) * scale, body_ids=[0], env_ids=all_ids
        )
        mu_arr = m_newton.shape_material_mu.numpy()
        for w in range(nw):
            for sid in mon["item_shapes"][w]:
                mu_arr[sid] = float(mus[w])
        m_newton.shape_material_mu.assign(mu_arr)
        self._NewtonManager.add_model_change(self._SolverNotifyFlags.SHAPE_PROPERTIES)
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

    def _bilinear_dq(self, grid: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        dxc = torch.clamp(dx, self.vis_coords_min, self.vis_coords_max)
        dyc = torch.clamp(dy, self.vis_coords_min, self.vis_coords_max)
        fx = (dxc - self.vis_coords_min) / self.vis_coords_step
        fy = (dyc - self.vis_coords_min) / self.vis_coords_step
        ix0 = torch.clamp(fx.long(), 0, self.vis_grid_g - 2)
        iy0 = torch.clamp(fy.long(), 0, self.vis_grid_g - 2)
        wx = (fx - ix0.float()).unsqueeze(-1)
        wy = (fy - iy0.float()).unsqueeze(-1)
        d00 = grid[ix0, iy0, t_idx]
        d10 = grid[ix0 + 1, iy0, t_idx]
        d01 = grid[ix0, iy0 + 1, t_idx]
        d11 = grid[ix0 + 1, iy0 + 1, t_idx]
        return (1.0 - wx) * ((1.0 - wy) * d00 + wy * d01) + wx * ((1.0 - wy) * d10 + wy * d11)

    def _lookup_u_base(self, step_t: torch.Tensor) -> torch.Tensor:
        t_idx = torch.clamp(step_t, 0, self.u_nom.shape[0] - 1)
        u_base = self.u_nom[t_idx].clone()
        wl = self.vis_w_item_L[t_idx].unsqueeze(-1)
        wr = self.vis_w_bin_R[t_idx].unsqueeze(-1)
        u_base[:, 0:7] += wl * self._bilinear_dq(self.vis_dq_L, self.vis_i_dx, self.vis_i_dy, t_idx)
        u_base[:, 7:14] += wr * self._bilinear_dq(self.vis_dq_R, self.vis_b_dx, self.vis_b_dy, t_idx)
        return u_base

    def _read_q_pub_all(self) -> torch.Tensor:
        return (self._env.robot.data.joint_pos.torch[:, self._env._pub_idx_t] - self._env.offsets) / self._env.signs

    def _read_tac(self, prefix: str, add_noise: bool = True) -> torch.Tensor:
        mon = self._NewtonManager._l20_s5_vec_mon
        f_ext = wp.to_torch(mon[f"f_ext_{prefix}"]).clone()
        denom = torch.clamp(f_ext, min=1e-6)
        rc = torch.where(f_ext > 1e-4, wp.to_torch(mon[f"row_{prefix}"]).clone() / denom, torch.zeros_like(f_ext))
        cc = torch.where(f_ext > 1e-4, wp.to_torch(mon[f"col_{prefix}"]).clone() / denom, torch.zeros_like(f_ext))
        return tactile_features_from_gpu_forces_l20(f_ext, rc, cc, add_sensor_noise=add_noise)

    def reset_envs(self, env_ids: torch.Tensor | None = None, *, settle: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)
        self._env._interp_mode = False
        self._env._reset_idx(env_ids)
        n = len(env_ids)
        idx = self.rng.uniform(-0.020, 0.020, size=n).astype(np.float32)
        idy = self.rng.uniform(-0.020, 0.020, size=n).astype(np.float32)
        iyaw = self.rng.uniform(-0.08, 0.08, size=n).astype(np.float32)
        bdx = self.rng.uniform(-0.018, 0.018, size=n).astype(np.float32)
        bdy = self.rng.uniform(-0.018, 0.018, size=n).astype(np.float32)
        byaw = self.rng.uniform(-0.10, 0.10, size=n).astype(np.float32)
        self.vis_i_dx[env_ids] = torch.tensor(idx + self.rng.normal(0.0, self.vis_noise_m, size=n).astype(np.float32), device=self.device)
        self.vis_i_dy[env_ids] = torch.tensor(idy + self.rng.normal(0.0, self.vis_noise_m, size=n).astype(np.float32), device=self.device)
        self.vis_b_dx[env_ids] = torch.tensor(bdx + self.rng.normal(0.0, self.vis_noise_m, size=n).astype(np.float32), device=self.device)
        self.vis_b_dy[env_ids] = torch.tensor(bdy + self.rng.normal(0.0, self.vis_noise_m, size=n).astype(np.float32), device=self.device)
        orig = self._env.scene.env_origins[env_ids]

        ip = self._env.objects["handover_item"].data.default_root_pose.torch[env_ids].clone()
        ip[:, :3] += orig
        ip[:, 0] += torch.tensor(idx, device=self.device)
        ip[:, 1] += torch.tensor(idy, device=self.device)
        ip[:, 3:] = self._qmul_t(
            torch.tensor(np.stack([np.zeros(n), np.zeros(n), np.sin(0.5 * iyaw), np.cos(0.5 * iyaw)], -1).astype(np.float32), device=self.device),
            ip[:, 3:],
        )
        bp = self._env.objects["place_bin"].data.default_root_pose.torch[env_ids].clone()
        bp[:, :3] += orig
        bp[:, 0] += torch.tensor(bdx, device=self.device)
        bp[:, 1] += torch.tensor(bdy, device=self.device)
        bp[:, 3:] = self._qmul_t(
            torch.tensor(np.stack([np.zeros(n), np.zeros(n), np.sin(0.5 * byaw), np.cos(0.5 * byaw)], -1).astype(np.float32), device=self.device),
            bp[:, 3:],
        )
        for nm, po in (("handover_item", ip), ("place_bin", bp)):
            self._env.objects[nm].write_root_pose_to_sim_index(root_pose=po, env_ids=env_ids)
            self._env.objects[nm].write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((n, 6), device=self.device), env_ids=env_ids
            )

        if settle and n == self.num_envs:
            saved_decim = int(self._env.cfg.decimation)
            settle_act = self.snap0_pub.unsqueeze(0).expand(self.num_envs, -1)
            try:
                self._env.cfg.decimation = 20
                for _ in range(10):
                    self._env.step(settle_act)
            finally:
                self._env.cfg.decimation = saved_decim

        self.step_idx[env_ids] = 0
        self.u_prev_pub[env_ids] = self.snap0_pub
        q = self._read_q_pub_all()
        self.q_prev[env_ids] = q[env_ids]
        self.prev_tac_l[env_ids], self.prev_tac_r[env_ids], self.prev_res[env_ids], self.actor_hist[env_ids] = 0.0, 0.0, 0.0, 0.0
        for a in ("st_donor", "st_overlap", "st_recv", "st_place", "viol_gap", "viol_sup", "viol_pen", "viol_force"):
            getattr(self, a)[env_ids] = False
        for a in ("cnt_donor", "cnt_overlap", "cnt_recv", "cnt_place", "cnt_gap", "cnt_sup", "cnt_pen", "cnt_fl", "cnt_fr", "overlap_steps"):
            getattr(self, a)[env_ids] = 0
        self.ep_max_pen[env_ids], self.ep_max_tug[env_ids], self.ep_ret[env_ids] = 0.0, 0.0, 0.0
        rel_b0 = self._env.objects["handover_item"].data.root_pose_w.torch[env_ids, :3] - self._env.objects["place_bin"].data.root_pose_w.torch[env_ids, :3]
        self.prev_bin_dist[env_ids] = torch.norm(rel_b0, dim=-1)
        return self._build_obs(add_noise=True)

    def _build_obs(self, *, add_noise: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        q = torch.nan_to_num(self._read_q_pub_all(), nan=0.0, posinf=3.0, neginf=-3.0)
        dq = torch.where(self.step_idx.unsqueeze(-1) == 0, torch.zeros_like(q), (q - self.q_prev) / self.ctrl_dt_s)
        tac_l = torch.nan_to_num(self._read_tac("l", add_noise=add_noise), nan=0.0, posinf=3.0, neginf=-1.0)
        tac_r = torch.nan_to_num(self._read_tac("r", add_noise=add_noise), nan=0.0, posinf=3.0, neginf=-1.0)
        u_base = self._lookup_u_base(self.step_idx)
        a_single = build_bimanual_l20_actor_obs(
            q, dq, self.u_prev_pub, u_base, self.prev_res, tac_l, tac_r, self.prev_tac_l, self.prev_tac_r, self.step_idx, self.max_steps
        )
        if self.hist_len > 1:
            is0 = self.step_idx == 0
            hn = torch.roll(self.actor_hist, shifts=-1, dims=1)
            hn[:, -1, :] = a_single
            self.actor_hist = torch.where(is0.view(-1, 1, 1), a_single.unsqueeze(1).expand(-1, self.hist_len, -1), hn)
            actor_obs = self.actor_hist.reshape(self.num_envs, -1)
        else:
            actor_obs = a_single
        item_p = self._env.objects["handover_item"].data.root_pose_w.torch
        bin_p = self._env.objects["place_bin"].data.root_pose_w.torch
        orig = self._env.scene.env_origins
        mon = self._NewtonManager._l20_s5_vec_mon
        fl = wp.to_torch(mon["f_item_l"]).clone() / 15.0
        fr = wp.to_torch(mon["f_item_r"]).clone() / 15.0
        f_sup = wp.to_torch(mon["f_item_sup"]).clone() / 10.0
        f_bin = wp.to_torch(mon["f_item_bin"]).clone() / 10.0
        priv = torch.cat(
            [
                item_p[:, :3] - orig,
                (item_p[:, :3] - bin_p[:, :3]) * 5.0,
                fl,
                fr,
                torch.stack(
                    [
                        f_sup, f_bin, self.st_donor.float(), self.st_overlap.float(), self.st_recv.float(), self.st_place.float(),
                        self.cnt_recv.float() / 57.0, self.cnt_place.float() / 57.0,
                        self.viol_gap.float(), self.viol_sup.float(), self.viol_pen.float(), self.viol_force.float(),
                        self.item_mass * 5.0, self.item_mu, self.vis_i_dx * 50.0, self.vis_i_dy * 50.0, self.vis_b_dx * 50.0, self.vis_b_dy * 50.0,
                        self.overlap_steps.float() / 57.0, self.ep_max_pen * 200.0,
                    ]
                    + [torch.zeros(self.num_envs, device=self.device)] * (PRIV_DIM - 36),
                    dim=-1,
                ),
            ],
            dim=-1,
        )
        self._last_tac_l, self._last_tac_r, self._last_u_base, self._last_q = tac_l, tac_r, u_base, q
        return actor_obs, torch.cat([a_single, priv], dim=-1)

    def step(self, raw_action: torch.Tensor):
        res = (1.0 - self.ema_beta_vec) * self.prev_res + self.ema_beta_vec * (self.alpha_vec * torch.tanh(raw_action))
        u_next_pub = torch.clamp(self._last_u_base + res, self.q_lo, self.q_hi)
        mon = self._NewtonManager._l20_s5_vec_mon
        mon["max_pen_step"].zero_()
        self._env._interp_mode = True
        self._env._u0_rt = self.u_prev_pub * self._env.signs + self._env.offsets
        self._env._du_rt = (u_next_pub - self.u_prev_pub) * self._env.signs
        self._env._substep_k, self._env._substep_n = 0, self.decimation
        self._env.step(self._dummy_act)
        self.u_prev_pub, self.q_prev, self.prev_tac_l, self.prev_tac_r, self.prev_res = u_next_pub, self._last_q, self._last_tac_l, self._last_tac_r, res
        self.step_idx += 1

        fl_any = wp.to_torch(mon["f_item_l_any"]).clone()
        fr_any = wp.to_torch(mon["f_item_r_any"]).clone()
        fl_pads = (wp.to_torch(mon["f_item_l"]).clone() > 0.2).sum(dim=-1)
        fr_pads = (wp.to_torch(mon["f_item_r"]).clone() > 0.2).sum(dim=-1)
        f_sup = wp.to_torch(mon["f_item_sup"]).clone()
        f_bin = wp.to_torch(mon["f_item_bin"]).clone()
        pen = wp.to_torch(mon["max_pen_step"]).clone()

        c_l, c_r, sup = fl_any > 0.2, fr_any > 0.2, f_sup > 0.2
        held_l = (fl_pads >= 2) & (~sup)
        held_r = (fr_pads >= 2) & (~sup)
        self.cnt_donor = torch.where(held_l & (~c_r), self.cnt_donor + 1, torch.zeros_like(self.cnt_donor))
        new_donor = (~self.st_donor) & (self.cnt_donor >= 2)
        self.st_donor = self.st_donor | new_donor

        ov_now = c_l & c_r & (~sup)
        self.overlap_steps += (self.st_donor & (~self.st_recv) & ov_now).long()
        tug_now = torch.minimum(fl_any, fr_any) * ov_now.float()
        self.ep_max_tug = torch.maximum(self.ep_max_tug, tug_now)
        self.cnt_overlap = torch.where(ov_now, self.cnt_overlap + 1, torch.zeros_like(self.cnt_overlap))
        new_ov = self.st_donor & (~self.st_overlap) & (self.cnt_overlap >= 3)
        self.st_overlap = self.st_overlap | new_ov

        self.cnt_recv = torch.where((~c_l) & held_r, self.cnt_recv + 1, torch.zeros_like(self.cnt_recv))
        new_recv = self.st_overlap & (~self.st_recv) & (self.cnt_recv >= 57)
        self.st_recv = self.st_recv | new_recv

        in_ho = self.st_donor & (~self.st_recv)
        item_p = self._env.objects["handover_item"].data.root_pose_w.torch
        bin_p = self._env.objects["place_bin"].data.root_pose_w.torch
        rel_b = item_p[:, :3] - bin_p[:, :3]
        in_bin = (torch.abs(rel_b[:, 0]) < 0.095) & (torch.abs(rel_b[:, 1]) < 0.14) & (rel_b[:, 2] < 0.06) & (f_bin > 0.1)
        post_recv = self.st_recv & (~self.st_place)
        post_gap_now = post_recv & (~c_l) & (~c_r) & (~sup) & (f_bin <= 0.1)
        gap_now = (in_ho & (~c_l) & (~c_r) & (~sup)) | post_gap_now
        self.cnt_gap = torch.where(gap_now, self.cnt_gap + 1, torch.zeros_like(self.cnt_gap))
        new_viol_gap = (~self.viol_gap) & (self.cnt_gap >= 2)
        self.viol_gap = self.viol_gap | new_viol_gap
        self.cnt_sup = torch.where(in_ho & sup, self.cnt_sup + 1, torch.zeros_like(self.cnt_sup))
        new_viol_sup = (~self.viol_sup) & (self.cnt_sup >= 2)
        self.viol_sup = self.viol_sup | new_viol_sup

        self.ep_max_pen = torch.maximum(self.ep_max_pen, pen)
        self.cnt_pen = torch.where(pen > 0.003, self.cnt_pen + 1, torch.zeros_like(self.cnt_pen))
        new_viol_pen = (~self.viol_pen) & (self.cnt_pen >= 2)
        self.viol_pen = self.viol_pen | new_viol_pen
        self.cnt_fl = torch.where(fl_any > 35.0, self.cnt_fl + 1, torch.zeros_like(self.cnt_fl))
        self.cnt_fr = torch.where(fr_any > 35.0, self.cnt_fr + 1, torch.zeros_like(self.cnt_fr))
        new_viol_force = (~self.viol_force) & ((self.cnt_fl >= 2) | (self.cnt_fr >= 2))
        self.viol_force = self.viol_force | new_viol_force

        self.cnt_place = torch.where(in_bin, self.cnt_place + 1, torch.zeros_like(self.cnt_place))
        new_place = self.st_recv & (~self.st_place) & (self.cnt_place >= 57)
        self.st_place = self.st_place | new_place

        bin_dist = torch.norm(rel_b, dim=-1)
        clean = self.st_place & (~self.viol_gap) & (~self.viol_sup) & (~self.viol_pen) & (~self.viol_force)
        rew = (
            6.0 * new_donor.float()
            + 10.0 * new_ov.float()
            + 18.0 * new_recv.float()
            + 15.0 * new_place.float()
            + 70.0 * (new_place & (~self.viol_gap) & (~self.viol_sup) & (~self.viol_pen) & (~self.viol_force)).float()
        )
        rew += 60.0 * torch.clamp(self.prev_bin_dist - bin_dist, -0.015, 0.015) * post_recv.float()
        rew += 0.50 * in_bin.float() * post_recv.float()
        rew -= 1.00 * post_gap_now.float()
        near_bin = post_recv & (rel_b[:, 2] < 0.09)
        rew -= torch.clamp((fr_any - 18.0) * 0.12, 0.0, 2.0) * near_bin.float()
        rew -= torch.clamp((pen - 0.0010) * 600.0, 0.0, 3.0)
        rew -= torch.clamp((fl_any - 10.0) * 0.22, 0.0, 2.5) * (~self.st_donor).float()
        rew -= torch.clamp((torch.maximum(fl_any, fr_any) - 24.0) * 0.07, 0.0, 1.3)
        rew -= 20.0 * new_viol_force.float() + 20.0 * new_viol_pen.float()
        rew -= 15.0 * new_viol_gap.float() + 15.0 * new_viol_sup.float()
        rew -= 0.04 * torch.clamp(tug_now - 8.0, min=0.0)
        rew -= 0.004 * res.pow(2).sum(dim=-1)
        rew = torch.clamp(torch.nan_to_num(rew, nan=-1.0, posinf=95.0, neginf=-30.0), -30.0, 95.0)
        self.prev_bin_dist = torch.nan_to_num(bin_dist, nan=0.3, posinf=1.0, neginf=0.0).detach()

        q_now_all = self._read_q_pub_all()
        nonfinite = (~torch.isfinite(q_now_all).all(dim=-1)) | (~torch.isfinite(item_p).all(dim=-1))
        if nonfinite.any():
            try:
                for st in (self._NewtonManager.get_state_0(), self._NewtonManager.get_state_1()):
                    if st is None:
                        continue
                    for fld in ("joint_q", "joint_qd", "body_q", "body_qd", "body_f"):
                        arr = getattr(st, fld, None)
                        if arr is not None:
                            t = wp.to_torch(arr)
                            if not torch.isfinite(t).all():
                                t.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                sol = getattr(self._NewtonManager, "_solver", None)
                mwd = getattr(sol, "mjw_data", None) if sol is not None else None
                if mwd is not None:
                    for fld in ("qacc_warmstart", "qacc", "qvel", "qpos", "ctrl", "qfrc_applied"):
                        arr = getattr(mwd, fld, None)
                        if arr is not None:
                            t = wp.to_torch(arr)
                            if not torch.isfinite(t).all():
                                t.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            except Exception:
                pass
        self.ep_ret += rew
        done = (self.step_idx >= self.max_steps) | self.st_place | nonfinite
        info: dict[str, Any] = {}
        if done.any():
            di = torch.nonzero(done, as_tuple=False).reshape(-1)
            info = {
                "done_n": int(len(di)),
                "ret": float(self.ep_ret[di].mean().item()),
                "pass_rate": float(clean[di].float().mean().item()),
                "donor": float(self.st_donor[di].float().mean().item()),
                "overlap": float(self.st_overlap[di].float().mean().item()),
                "recv": float(self.st_recv[di].float().mean().item()),
                "place": float(self.st_place[di].float().mean().item()),
                "viol_gap": float(self.viol_gap[di].float().mean().item()),
                "viol_sup": float(self.viol_sup[di].float().mean().item()),
                "viol_pen": float(self.viol_pen[di].float().mean().item()),
                "viol_force": float(self.viol_force[di].float().mean().item()),
                "max_pen_mm": float((self.ep_max_pen[di] * 1000.0).mean().item()),
                "max_tug_n": float(self.ep_max_tug[di].mean().item()),
            }
            self.reset_envs(di, settle=False)
        obs_a, obs_c = self._build_obs(add_noise=True)
        return obs_a, obs_c, rew, done, info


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
