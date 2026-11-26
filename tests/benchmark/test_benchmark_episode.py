"""Episode 契约：三分纪律、CSR 一致性、时序因果链。

这里守的是"日志本身可信"这条线。观测里混进真值、动作与观测错位一步、接触被截断，
判出来的分都没有意义，所以这些一律是硬错误而不是警告。
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from vtla_bench.benchmark import episode as ep
from vtla_bench.benchmark import spec as sp
from vtla_bench.benchmark import synthetic as sy


def _clone(record: ep.EpisodeRecord, tmp_path: pathlib.Path, **overrides) -> ep.EpisodeRecord:
    """复制一份 episode 并按需改写数组/元数据，用来构造非法输入。"""

    target = tmp_path / record.path.name
    target.mkdir(parents=True, exist_ok=True)
    truth = dict(record.truth)
    arrays = dict(record.arrays)
    meta = json.loads(json.dumps(record.meta))
    truth.update(overrides.get("truth", {}))
    arrays.update(overrides.get("arrays", {}))
    for key in overrides.get("drop_arrays", ()):
        arrays.pop(key, None)
    meta.update(overrides.get("meta", {}))
    np.savez(target / ep.TRUTH_FILE, **truth)
    np.savez(target / ep.ARRAYS_FILE, **arrays)
    (target / ep.META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    (target / ep.MANIFEST_FILE).write_text(json.dumps(record.manifest), encoding="utf-8")
    return ep.load_episode(target)


def test_valid_episode_has_no_errors(benchmark_episodes) -> None:
    record, spec = benchmark_episodes("perfect_one_ball")
    assert ep.validate_episode(record, spec) == []


def test_obs_and_truth_key_sets_are_disjoint(benchmark_episodes) -> None:
    """一个键同时出现在两边，说明真值走了观测通道。"""

    record, _ = benchmark_episodes("perfect_one_ball")
    assert set(record.truth) & set(record.arrays) == set()


def test_truth_key_in_obs_is_rejected(benchmark_episodes, tmp_path: pathlib.Path) -> None:
    record, spec = benchmark_episodes("perfect_one_ball")
    n = record.arrays["obs_capture_tick"].shape[0]
    bad = _clone(
        record,
        tmp_path,
        arrays={"obs_normal_force_n": np.zeros(n, dtype=np.float32)},
    )
    errors = ep.validate_episode(bad, spec)
    assert any(item.startswith("obs_contains_truth_key") for item in errors), errors


def test_object_pose_in_obs_is_rejected(benchmark_episodes, tmp_path: pathlib.Path) -> None:
    """真值球位是最典型的观测污染：策略拿到它就不需要摸了。"""

    record, spec = benchmark_episodes("perfect_one_ball")
    n = record.arrays["obs_capture_tick"].shape[0]
    bad = _clone(record, tmp_path, arrays={"obs_object_pose": np.zeros((n, 7), dtype=np.float32)})
    errors = ep.validate_episode(bad, spec)
    assert any(item.startswith("obs_contains_truth_key") for item in errors), errors


def test_action_must_apply_after_its_observation(
    benchmark_episodes, tmp_path: pathlib.Path
) -> None:
    """因果链固定为 obs_j -> act_j -> state_{j+1}，错位一步即校验失败。"""

    record, spec = benchmark_episodes("perfect_one_ball")
    shifted = record.arrays["act_applied_tick"].copy()
    shifted[3] += 1
    bad = _clone(record, tmp_path, arrays={"act_applied_tick": shifted})
    errors = ep.validate_episode(bad, spec)
    assert "act_applied_tick_not_after_capture" in errors


def test_observation_off_the_profile_grid_is_rejected(
    benchmark_episodes, tmp_path: pathlib.Path
) -> None:
    record, spec = benchmark_episodes("perfect_one_ball")
    capture = record.arrays["obs_capture_tick"].copy()
    capture[2] += 1
    bad = _clone(record, tmp_path, arrays={"obs_capture_tick": capture})
    errors = ep.validate_episode(bad, spec)
    assert errors  # 抓到的可能是网格错位，也可能是因果链错位，两者都必须报


def test_runtime_profile_mismatch_is_rejected(benchmark_episodes, tmp_path: pathlib.Path) -> None:
    record, spec = benchmark_episodes("perfect_one_ball")
    runtime = dict(record.meta["runtime"])
    runtime["physics_hz"] = 120
    bad = _clone(record, tmp_path, meta={"runtime": runtime})
    errors = ep.validate_episode(bad, spec)
    assert any(item.startswith("runtime_physics_hz_mismatch") for item in errors), errors


def test_truth_ticks_must_be_contiguous(benchmark_episodes, tmp_path: pathlib.Path) -> None:
    """truth 逐物理步；跳步意味着安全峰值可能就藏在缺掉的那一步里。"""

    record, spec = benchmark_episodes("perfect_one_ball")
    ticks = record.truth["tick"].copy()
    ticks[10:] += 1
    bad = _clone(record, tmp_path, truth={"tick": ticks})
    errors = ep.validate_episode(bad, spec)
    assert "truth_tick_not_contiguous" in errors


def test_contact_csr_length_mismatch_is_rejected(
    benchmark_episodes, tmp_path: pathlib.Path
) -> None:
    record, spec = benchmark_episodes("perfect_one_ball")
    bad = _clone(record, tmp_path, truth={"contact_actor_a": record.truth["contact_actor_a"][:-1]})
    errors = ep.validate_episode(bad, spec)
    assert any(item.startswith("contact_array_length") for item in errors), errors


def test_missing_required_key_is_reported(benchmark_episodes, tmp_path: pathlib.Path) -> None:
    record, spec = benchmark_episodes("perfect_one_ball")
    bad = _clone(record, tmp_path, drop_arrays=("obs_tactile_counts",))
    assert "arrays_missing_key:obs_tactile_counts" in ep.validate_episode(bad, spec)


def test_schema_mismatch_raises(benchmark_episodes, tmp_path: pathlib.Path) -> None:
    _record, _ = benchmark_episodes("perfect_one_ball")
    target = tmp_path / "bad"
    target.mkdir()
    (target / ep.META_FILE).write_text(json.dumps({"episode_schema": "wrong"}), encoding="utf-8")
    with pytest.raises(ep.EpisodeSchemaError, match="benchmark_episode_schema_mismatch"):
        ep.load_episode(target)


def test_contact_csr_slices_and_forces(benchmark_episodes) -> None:
    record, _ = benchmark_episodes("perfect_one_ball")
    contacts = record.contacts
    assert contacts.offsets[0] == 0
    assert contacts.offsets[-1] == contacts.n_points
    assert contacts.n_steps == record.n_steps

    # 逐点法向力 = max(0, 冲量) / 物理步长。传块时长进来会让力低估一个 decimation 倍。
    force = contacts.normal_force_n(record.dt)
    block_force = contacts.normal_force_n(record.dt * 8)
    assert np.allclose(force, block_force * 8)


def test_pair_force_is_scalar_sum_not_net_force(benchmark_episodes) -> None:
    """对置的两指互相抵消正好抹掉抓持力，所以力口径必须是标量和。"""

    record, _spec = benchmark_episodes("perfect_one_ball")
    ball = record.object_actor("ball_0")
    pads = tuple(record.actor_ids_by_pad().values())
    total = record.contacts.force_by_step(record.dt, pads, (ball,))
    per_pad = sum(
        record.contacts.force_by_step(record.dt, (pad,), (ball,))
        for pad in record.actor_ids_by_pad().values()
    )
    assert np.allclose(total, per_pad)
    assert total.max() > 0.0


def test_platform_fault_is_separate_from_policy_failure(benchmark_episodes) -> None:
    """接触 buffer 截断是平台故障，不能算成策略没做好。"""

    clean, _ = benchmark_episodes("perfect_one_ball")
    assert ep.has_platform_fault(clean) == (False, None)

    overflowed, _ = benchmark_episodes("contact_overflow")
    faulted, reason = ep.has_platform_fault(overflowed)
    assert faulted and reason == "contact_buffer_overflow"


def test_npz_is_loaded_without_pickle(benchmark_episodes) -> None:
    """NPZ 禁 pickle：否则一份 episode 就是一次任意代码执行。"""

    record, _ = benchmark_episodes("perfect_one_ball")
    with np.load(record.path / ep.TRUTH_FILE, allow_pickle=False) as handle:
        assert "contact_offsets" in handle.files


@pytest.mark.parametrize("profile", ["lab_240_30", "sim_60_15_diagnostic", "sim_60_30"])
def test_tick_semantics_hold_on_every_profile(benchmark_episodes, profile: str) -> None:
    """三条 runtime profile 上的 obs/act 节拍都必须自洽。"""

    record, spec = benchmark_episodes("perfect_one_ball", profile)
    assert ep.validate_episode(record, spec) == []
    capture = record.arrays["obs_capture_tick"]
    applied = record.arrays["act_applied_tick"]
    packet = record.arrays["act_obs_packet_id"]
    assert np.all(capture % spec.runtime.obs_period_ticks == 0)
    assert np.array_equal(applied, capture[packet] + 1)
    assert set(np.diff(applied).tolist()) == {spec.runtime.control_decimation}


def test_recorder_rejects_wrong_tactile_dtype(tmp_path: pathlib.Path) -> None:
    """策略可见触觉只有响应后的 uint8 counts；float 读数说明绕过了响应模型。"""

    from vtla_bench.benchmark.recorder import RecorderError, TruthRecorder

    spec = sp.load_resolved_task("bbt_one")
    recorder = TruthRecorder(
        out_dir=tmp_path,
        spec=spec,
        runtime_meta={},
        actor_table=[{"actor_id": 0, "role": "object", "object_uid": "ball_0"}],
    )
    recorder.begin_episode(scenario={"objects": {}, "boxes": {}})
    with pytest.raises(RecorderError, match="benchmark_obs_tactile_dtype"):
        recorder.record_obs(
            capture_tick=0,
            delivered_tick=0,
            q_rad=np.zeros(26, dtype=np.float32),
            tactile_counts=np.zeros(spec.sensor.taxel_shape, dtype=np.float32),
        )


def test_recorder_rejects_tick_gaps(tmp_path: pathlib.Path) -> None:
    from vtla_bench.benchmark.recorder import ContactBatch, RecorderError, TruthRecorder

    spec = sp.load_resolved_task("bbt_one")
    recorder = TruthRecorder(
        out_dir=tmp_path,
        spec=spec,
        runtime_meta={},
        actor_table=[{"actor_id": 0, "role": "object", "object_uid": "ball_0"}],
    )
    recorder.begin_episode(scenario={"objects": {}, "boxes": {}})
    empty = ContactBatch(
        actor_a=np.zeros(0, np.int32),
        actor_b=np.zeros(0, np.int32),
        point_w=np.zeros((0, 3), np.float32),
        normal_a_to_b=np.zeros((0, 3), np.float32),
        normal_impulse_ns=np.zeros(0, np.float32),
        separation_m=np.zeros(0, np.float32),
    )
    pose = np.zeros((1, 7), np.float32)
    velocity = np.zeros((1, 3), np.float32)
    recorder.record_truth_step(0, pose, velocity, velocity, empty)
    with pytest.raises(RecorderError, match="benchmark_truth_tick_gap"):
        recorder.record_truth_step(2, pose, velocity, velocity, empty)


def test_aborted_episodes_are_written_not_dropped(tmp_path: pathlib.Path) -> None:
    """机器人已经动过之后的退出必须落盘：丢掉难例等于把分母做小。"""

    spec = sy.spec_with_verified_occlusion(sp.load_resolved_task("bbt_one"))
    builder = sy.EpisodeBuilder(spec, duration_s=1.0)
    sy.script_transfer(builder, "ball_0", "right", stop_after="touch")
    path = builder.build(tmp_path, status="aborted", abort_reason="homing_residual_too_large")
    record = ep.load_episode(path)
    assert record.status == "aborted"
    assert record.meta["abort_reason"] == "homing_residual_too_large"
    assert ep.validate_episode(record, spec) == []
