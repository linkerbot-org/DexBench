"""Analytic judge fixtures, not physical demos, demonstrations or model evidence."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from vtla_bench.benchmark.episode import EpisodeRecord
from vtla_bench.benchmark.scenes.evidence import SCHEMA


def fixture(task_id, root: Path, hz=60, *, slip_m=0.008, grip_gain=2.0, pre_grip=1.0, load_ratio=2.0):
    t = np.arange(0, 14, 1 / hz)
    n = len(t)
    pose = np.tile([0.0, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0], (n, 5, 1))
    # Body order: target, right palm, left palm, fixture/base, destination.
    pose[:, 1, 0] = -0.05
    pose[:, 2, 0] = 0.05
    contact_right = (t >= 0.3) & (t < 10)
    contact_left = np.zeros(n, bool)
    support = t < 0.2
    destination = t >= 10
    fixture_contact = np.zeros(n, bool)
    ev = {
        "schema": SCHEMA,
        "task_id": task_id,
        "contact_coverage": "all_pairs",
        "roles": {
            "target": {"body_index": 0, "actor_ids": [0]},
            "palm_right": {"body_index": 1},
            "palm_left": {"body_index": 2},
            "fixture": {"body_index": 3, "actor_ids": [3]},
            "base": {"body_index": 3, "actor_ids": [3], "dynamic": True},
        },
        "hands": {"right": {"actor_ids": [1, 6]}, "left": {"actor_ids": [2, 7]}},
        "support_actor_ids": [4, 5],
        "target_vertices_local_m": list(itertools.product([-0.01, 0.01], repeat=3)),
        "target_region": {
            "pose_w": [0.3, 0, 0.1, 1, 0, 0, 0],
            "bounds_local_m": [[-0.1, -0.1, -0.05], [0.1, 0.1, 0.05]],
            "support_actor_ids": [5],
        },
    }
    extras = {}
    ramp = lambda a, b: np.clip((t - a) / (b - a), 0, 1)
    impulse_scale = np.ones(n)
    if task_id == "s1_grasp_slip_recovery":
        # 3.0 s 起罐子受 2 倍罐重的向下载荷，相对手掌下滑 8 mm；3.1 s 起握力加倍，3.3 s 止滑。
        z = 0.1 + 0.18 * ramp(1, 2) - slip_m * ramp(3.0, 3.3) - (0.18 - slip_m) * ramp(8, 9)
        pose[:, 0, 2] = z
        pose[:, 1, 2] = z + slip_m * ramp(3.0, 3.3)
        pose[:, 0, 0] = 0.3 * ramp(6, 7)
        pose[:, 1, 0] += pose[:, 0, 0]
        ev["material"] = {
            "static_friction": 0.5,
            "dynamic_friction": 0.3,
            "constant_during_episode": True,
        }
        extras["target_friction"] = np.tile([0.5, 0.3], (n, 1))
        ev["target_mass_kg"] = 0.1
        load = np.zeros((n, 3))
        load[(t >= 3.0) & (t < 8), 2] = -load_ratio * 0.1 * 9.81
        extras["target_external_force_w"] = load
        impulse_scale[:] = pre_grip
        impulse_scale[(t >= 3.1) & (t < 8)] = pre_grip * grip_gain
    elif task_id == "s2_inhand_reorient":
        a = np.pi / 2 * ramp(1, 2)
        pose[:, 0, 3] = np.cos(a / 2)
        pose[:, 0, 6] = np.sin(a / 2)
        pose[:, 0, 0] = 0.3 * ramp(6, 7)
        pose[:, 1, 0] += pose[:, 0, 0]
        ev["symmetry_quaternions_wxyz"] = [[1, 0, 0, 0]]
        ev["palm_normal_local"] = [0, 0, -1]
    elif task_id == "s3_blind_insertion":
        pose[:, 0, 2] = 0.09 + 0.061 * ramp(1, 3)
        pose[:, 1, 2] = pose[:, 0, 2]
        fixture_contact = t >= 1.5
        destination[:] = False
        ev["insertion"] = {
            "tip_local_m": [0, 0, 0],
            "mouth_local_m": [0, 0, 0],
            "axis_local": [0, 0, 1],
            "peg_axis_local": [0, 0, 1],
            "depth_m": 0.05,
            "radial_clearance_m": 0.002,
        }
        extras["insertion_force_fixture_n"] = np.zeros((n, 3))
        ev["hidden_offset_m"] = [0.003, 0.0]
    elif task_id == "s4_bimanual_screw":
        a = (2 * np.pi + 0.01) * ramp(1, 4)
        pose[:, 0, 3] = np.cos(a / 2)
        pose[:, 0, 6] = np.sin(a / 2)
        pose[:, 0, 2] += 0.01 * a / (2 * np.pi) + 0.005 * ramp(4, 4.5)
        pose[:, 1, 3:] = pose[:, 0, 3:]
        contact_left = t >= 0.3
        fixture_contact = t < 4
        destination[:] = False
        ev["screw"] = {
            "axis_local": [0, 0, 1],
            "radial_reference_local": [1, 0, 0],
            "pitch_m": 0.01,
            "engagement_m": 0.01,
            "unscrew_sign": 1,
            "radial_clearance_m": 0.002,
            "cap_axis_local": [0, 0, 1],
        }
        extras["screw_axial_torque_nm"] = np.zeros(n)
    elif task_id == "s5_tactile_handover":
        contact_left = (t >= 0.3) & (t < 2)
        contact_right = (t >= 1.5) & (t < 10)
        pose[:, 0, 0] = 0.3 * ramp(6, 7)
        pose[:, 1, 0] += pose[:, 0, 0]
    else:
        raise ValueError(task_id)
    pairs, offsets, impulses = [], [0], []
    for i in range(n):
        for active, a, b in [
            (contact_right, 0, 1),
            (contact_left, 3 if task_id == "s4_bimanual_screw" else 0, 2),
            (support, 0, 4),
            (destination, 0, 5),
            (fixture_contact, 0, 3),
        ]:
            if active[i]:
                pairs.append((a, b))
                if b in (1, 2):
                    pairs.append((a, b + 5))
                impulses += [impulse_scale[i] / hz if b == 1 else 1 / hz] * (2 if b in (1, 2) else 1)
        offsets.append(len(pairs))
    pairs = np.asarray(pairs)
    truth = {
        "tick": np.arange(n),
        "body_pose": pose,
        "body_linear_velocity": np.gradient(pose[:, :, :3], 1 / hz, axis=0),
        "body_angular_velocity": np.zeros((n, 5, 3)),
        "contact_offsets": np.array(offsets),
        "contact_actor_a": pairs[:, 0],
        "contact_actor_b": pairs[:, 1],
        "contact_normal_impulse_ns": np.array(impulses),
        "contact_separation_m": np.zeros(len(pairs)),
        "contact_overflow": np.zeros(n, bool),
        "physics_health": np.ones(n, bool),
        "max_penetration_m": np.zeros(n),
        **extras,
    }
    capture = np.arange(0, n - 1, 2)
    arrays = {
        "obs_capture_tick": capture,
        "obs_delivered_tick": capture,
        "obs_q_rad": np.zeros((len(capture), 26)),
        "obs_tactile_counts": np.zeros((len(capture), 2, 5, 10, 4), np.uint8),
        "act_obs_packet_id": np.arange(len(capture)),
        "act_applied_tick": capture + 1,
        "act_requested_q": np.zeros((len(capture), 26)),
        "act_accepted_q": np.zeros((len(capture), 26)),
    }
    if task_id == "s3_blind_insertion":
        arrays["obs_rgb"] = np.zeros((len(capture), 8, 8, 3), np.uint8)
    actors = [
        {"actor_id": 0, "role": "object", "object_uid": "target"},
        {"actor_id": 1, "role": "pad", "hand_uid": "right", "pad_uid": "right_index"},
        {"actor_id": 2, "role": "pad", "hand_uid": "left", "pad_uid": "left_index"},
        {"actor_id": 3, "role": "object", "object_uid": "fixture"},
        {"actor_id": 4, "role": "support"},
        {"actor_id": 5, "role": "support"},
        {"actor_id": 6, "role": "pad", "hand_uid": "right", "pad_uid": "right_thumb"},
        {"actor_id": 7, "role": "pad", "hand_uid": "left", "pad_uid": "left_thumb"},
    ]
    meta = {
        "episode_schema": "evolabs.vtla_bench.episode.v0",
        "episode_uuid": task_id + "_synthetic",
        "task_id": task_id,
        "status": "completed",
        "actors": actors,
        "runtime": {
            "physics_hz": hz,
            "control_decimation": 2,
            "obs_period_ticks": 2,
            "runtime_profile_id": "synthetic",
            "controller_kind": "synthetic",
            "tactile_hand_available": ["left", "right"],
        },
    }
    directory = root / meta["episode_uuid"]
    return EpisodeRecord(
        directory, meta, {"evaluation": ev, "objects": {}, "boxes": {}}, truth, arrays
    )


def save(record):
    record.path.mkdir(parents=True, exist_ok=True)
    for name, value in [("meta.json", record.meta), ("scene_manifest.json", record.manifest)]:
        (record.path / name).write_text(json.dumps(value, ensure_ascii=False))
    np.savez_compressed(record.path / "truth.npz", **record.truth)
    np.savez_compressed(record.path / "arrays.npz", **record.arrays)
    return record.path
