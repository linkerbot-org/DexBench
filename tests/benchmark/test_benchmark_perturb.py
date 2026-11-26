"""扰动模块的门禁（交付计划 §10 扰动矩阵、§11.2 种子）。

关注四件事：种子确定性且跨进程稳定、配对设计成立、注入位置正确（延迟不动 truth、
丢包只写 transport_valid）、失效分配平衡且未知因子不静默降级。
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from vtla_bench.benchmark import perturb as pb

SECRET = "unit-test-secret"


def _force(n_frames: int = 24, value: float = 2.0) -> np.ndarray:
    """构造一段恒定按压：所有 taxel 受力 value N，稳稳越过任何一级死区。"""

    return np.full((n_frames, *pb.TAXEL_SHAPE), value, dtype=np.float64)


def _ticks(n_frames: int = 24, period: int = 2) -> np.ndarray:
    return np.arange(n_frames, dtype=np.int64) * period


# --------------------------------------------------------------------------- #
# 种子
# --------------------------------------------------------------------------- #


def test_env_seed_is_deterministic_and_uint64() -> None:
    first = pb.env_seed("bbt_one", 7, split_secret=SECRET)
    second = pb.env_seed("bbt_one", 7, split_secret=SECRET)
    assert first == second
    assert 0 <= first < 2**64


def test_env_seed_depends_on_secret_task_and_instance() -> None:
    base = pb.env_seed("bbt_one", 7, split_secret=SECRET)
    assert base != pb.env_seed("bbt_one", 7, split_secret="other")
    assert base != pb.env_seed("bbt_retain", 7, split_secret=SECRET)
    assert base != pb.env_seed("bbt_one", 8, split_secret=SECRET)
    assert base != pb.env_seed("bbt_one", 7, split_secret=SECRET, suite_version="other/0")


def test_env_seed_stable_across_processes() -> None:
    """禁止 Python ``hash()``：新进程必须给出同一个种子。"""

    code = (
        "from vtla_bench.benchmark import perturb as pb;"
        f"print(pb.env_seed('bbt_one', 7, split_secret={SECRET!r}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    ).stdout.strip()
    assert int(out) == pb.env_seed("bbt_one", 7, split_secret=SECRET)


def test_stream_seed_separates_streams() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    assert pb.stream_seed(seed, "a") != pb.stream_seed(seed, "b")
    assert pb.stream_seed(seed, "a") == pb.stream_seed(seed, "a")
    with pytest.raises(pb.PerturbationError, match="perturbation_stream_name_empty"):
        pb.stream_seed(seed, "")


def test_empty_split_secret_rejected() -> None:
    with pytest.raises(pb.PerturbationError, match="perturbation_split_secret_empty"):
        pb.env_seed("bbt_one", 0, split_secret="")


# --------------------------------------------------------------------------- #
# 物理组：配对与幅度
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "factor", ["object_mass", "friction", "ball_size", "box_layout", "initial_joint"]
)
def test_physics_condition_is_bitwise_deterministic(factor: str) -> None:
    kwargs = {"split_secret": SECRET}
    first = pb.physics_condition("bbt_one", factor, "L2", 3, **kwargs)
    second = pb.physics_condition("bbt_one", factor, "L2", 3, **kwargs)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


@pytest.mark.parametrize("factor", ["object_mass", "friction", "ball_size"])
def test_discrete_factor_keeps_same_side_across_levels(factor: str) -> None:
    """同一实例在 clean/L1/L2 取同一侧倍率，强度才单调可比。"""

    sides = {
        level: pb.physics_condition("bbt_one", factor, level, 5, split_secret=SECRET)["provenance"][
            "side"
        ]
        for level in ("clean", "L1", "L2")
    }
    assert len(set(sides.values())) == 1


def test_paired_design_only_the_factor_changes() -> None:
    """配对性：同 instance 在 clean/L1/L2 下 env_seed 与配对组完全一致。"""

    seeds = set()
    groups = set()
    for level in ("clean", "L1", "L2"):
        row = pb.physics_condition("bbt_one", "object_mass", level, 11, split_secret=SECRET)
        seeds.add(row["env_seed"])
        groups.add(row["paired_group"])
    assert len(seeds) == 1 and len(groups) == 1


def test_paired_design_across_factors_shares_env_seed() -> None:
    mass = pb.physics_condition("bbt_one", "object_mass", "L1", 2, split_secret=SECRET)
    box = pb.physics_condition("bbt_one", "box_layout", "L1", 2, split_secret=SECRET)
    assert mass["env_seed"] == box["env_seed"]


def test_clean_level_is_nominal() -> None:
    mass = pb.physics_condition("bbt_one", "object_mass", "clean", 4, split_secret=SECRET)
    assert mass["patch"]["object"]["mass_kg"] == pytest.approx(0.057)
    box = pb.physics_condition("bbt_one", "box_layout", "clean", 4, split_secret=SECRET)
    assert box["patch"]["boxes"]["A"]["dxy_m"] == [0.0, 0.0]


def test_friction_scales_every_material_because_combine_is_max() -> None:
    """combine=max 时只缩放一种材质会被另一种掩盖，所以两种材质都要按同一倍率缩放。"""

    row = pb.physics_condition("bbt_one", "friction", "L2", 7, split_secret=SECRET)
    nominal = row["provenance"]["nominal"]
    assert nominal["combine_mode"] == "max"
    assert nominal["provenance"].startswith("scene_usd_")
    assert nominal["materials"]["ball"] == {"static_friction": 2.0, "dynamic_friction": 1.8}
    assert nominal["materials"]["box"] == {"static_friction": 0.55, "dynamic_friction": 0.40}
    # 手部指腹材质由 M0.5 探针从 stage 实读（hand_grip_mat），status 记录来源。
    assert nominal["materials"]["hand_pad"] == {
        "static_friction": 2.5,
        "dynamic_friction": 2.2,
        "status": "probed_hand_grip_mat",
    }

    multiplier = row["provenance"]["multiplier"]
    assert multiplier in (0.7, 1.3)
    assert row["patch"]["combine_mode"] == "max"
    assert set(row["patch"]["materials"]) == {"ball", "box", "hand_pad"}
    for name, values in nominal["materials"].items():
        scaled = row["patch"]["materials"][name]
        assert scaled["static_friction"] == pytest.approx(values["static_friction"] * multiplier)
        assert scaled["dynamic_friction"] == pytest.approx(values["dynamic_friction"] * multiplier)


def test_friction_clean_level_keeps_nominal_materials() -> None:
    row = pb.physics_condition("bbt_one", "friction", "clean", 7, split_secret=SECRET)
    materials = row["patch"]["materials"]
    assert materials["ball"]["static_friction"] == pytest.approx(2.0)
    assert materials["box"]["dynamic_friction"] == pytest.approx(0.40)


def test_continuous_factor_scales_monotonically_with_level() -> None:
    """连续因子同向放大：L2 的偏置是 L1 的固定倍数，方向不变。"""

    l1 = pb.physics_condition("bbt_one", "box_layout", "L1", 6, split_secret=SECRET)
    l2 = pb.physics_condition("bbt_one", "box_layout", "L2", 6, split_secret=SECRET)
    a1 = np.asarray(l1["patch"]["boxes"]["A"]["dxy_m"])
    a2 = np.asarray(l2["patch"]["boxes"]["A"]["dxy_m"])
    assert np.allclose(a2, 2.0 * a1)
    assert np.all(np.abs(a1) <= 0.01 + 1e-12)
    assert np.all(np.abs(a2) <= 0.02 + 1e-12)


def test_initial_joint_amplitude_and_length() -> None:
    row = pb.physics_condition("bbt_one", "initial_joint", "L2", 1, split_secret=SECRET, n_joints=6)
    offsets = np.asarray(row["patch"]["joints"]["offsets_deg"])
    assert offsets.shape == (6,)
    assert np.all(np.abs(offsets) <= 5.0 + 1e-12)


def test_discrete_side_assignment_is_balanced() -> None:
    """两侧倍率在连续实例上平衡：每 2 个实例覆盖低/高各一次。"""

    sides = [
        pb.physics_condition("bbt_one", "object_mass", "L1", index, split_secret=SECRET)[
            "provenance"
        ]["side"]
        for index in range(40)
    ]
    assert sides.count(0) == sides.count(1) == 20
    for block in range(0, 40, 2):
        assert set(sides[block : block + 2]) == {0, 1}


# --------------------------------------------------------------------------- #
# 触觉组
# --------------------------------------------------------------------------- #


def test_tactile_counts_deterministic_and_typed() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    condition = pb.tactile_condition("noise", "L1")
    first = pb.apply_tactile_perturbation(
        _force(), _ticks(), condition=condition, env_seed_value=seed
    )
    second = pb.apply_tactile_perturbation(
        _force(), _ticks(), condition=condition, env_seed_value=seed
    )
    assert first.counts.dtype == np.uint8
    assert first.counts.shape == (24, *pb.TAXEL_SHAPE)
    assert np.array_equal(first.counts, second.counts)


def test_noise_value_independent_of_generation_order() -> None:
    """同一 ``{stream, tick, cell}`` 的噪声与是否生成了别的帧无关。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    full = pb.tactile_noise_counts(_ticks(8), env_seed_value=seed, sigma_counts=1.0)
    single = pb.tactile_noise_counts([_ticks(8)[5]], env_seed_value=seed, sigma_counts=1.0)
    reversed_order = pb.tactile_noise_counts(_ticks(8)[::-1], env_seed_value=seed, sigma_counts=1.0)
    assert np.array_equal(full[5], single[0])
    assert np.array_equal(full[5], reversed_order[2])


def test_noise_sigma_is_monotone() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    ticks = _ticks(64)
    spreads = []
    for level in ("clean", "L1", "L2"):
        condition = pb.tactile_condition("noise", level)
        stream = pb.apply_tactile_perturbation(
            _force(64, value=8.0), ticks, condition=condition, env_seed_value=seed
        )
        spreads.append(float(np.std(stream.counts.astype(np.float64))))
    assert spreads[0] < spreads[1] < spreads[2]


def test_noise_counts_scale_linearly_with_sigma() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    one = pb.tactile_noise_counts(_ticks(4), env_seed_value=seed, sigma_counts=1.0)
    four = pb.tactile_noise_counts(_ticks(4), env_seed_value=seed, sigma_counts=4.0)
    assert np.allclose(four, 4.0 * one)


def test_gain_applied_after_gate_before_quantize() -> None:
    """死区是门控：过阈后按原力换算，counts ≈ f * gain * scale，不减去阈值。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    sensor = pb.TactileSensorProfile.from_profile()
    for level, expected_scales in (("clean", (1.0,)), ("L2", (0.7, 1.3))):
        condition = pb.tactile_condition("gain", level, instance_index=0)
        # 噪声关掉，只看确定性响应。
        condition = pb.TactileCondition(**{**condition.__dict__, "noise_sigma_counts": 0.0})
        stream = pb.apply_tactile_perturbation(
            _force(2, value=4.0), _ticks(2), condition=condition, env_seed_value=seed
        )
        assert 4.0 >= sensor.trigger_deadband_n  # 过阈，门控放行
        base = 4.0 * sensor.counts_per_newton
        assert condition.gain_scale in expected_scales
        assert int(stream.counts[0, 0, 0, 0, 0]) == round(base * condition.gain_scale)


def test_bias_is_per_pad_and_fixed_over_episode() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    condition = pb.tactile_condition("bias", "L2")
    draw = pb.tactile_episode_draw(condition, env_seed_value=seed, instance_index=0)
    assert draw.bias_counts.shape == (2, 5)
    assert set(np.unique(draw.bias_counts)) == {-3.0, 3.0}
    # 符号在 10 个 pad 上平衡。
    assert int(np.sum(draw.bias_counts > 0)) == 5


def test_failure_l1_cells_balanced_across_pads() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    condition = pb.tactile_condition("failure", "L1")
    draw = pb.tactile_episode_draw(condition, env_seed_value=seed, instance_index=0)
    per_pad = draw.stuck_mask.sum(axis=(2, 3))
    assert draw.stuck_mask.sum() == 20  # 400 cell 的 5%
    assert np.all(per_pad == 2)
    # 同一 pad 内两个失效 cell 不在同一行。
    for hand in range(2):
        for finger in range(5):
            rows = np.unique(np.argwhere(draw.stuck_mask[hand, finger])[:, 0])
            assert rows.size == 2


def test_failure_l2_pad_is_balanced_across_instances() -> None:
    condition = pb.tactile_condition("failure", "L2")
    pads = []
    for index in range(20):
        seed = pb.env_seed("bbt_one", index, split_secret=SECRET)
        draw = pb.tactile_episode_draw(condition, env_seed_value=seed, instance_index=index)
        assert draw.stuck_mask.sum() == 40  # 整个 pad
        pads.append(draw.failed_pad)
    # 20 个实例覆盖 10 个 pad 各两次。
    assert sorted(pads) == sorted([(h, f) for h in range(2) for f in range(5)] * 2)


def test_stuck_cells_are_zero_in_counts() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    condition = pb.tactile_condition("failure", "L2")
    stream = pb.apply_tactile_perturbation(
        _force(4, value=6.0), _ticks(4), condition=condition, env_seed_value=seed
    )
    assert np.all(stream.counts[:, stream.draw.stuck_mask] == 0)
    assert np.any(stream.counts[:, ~stream.draw.stuck_mask] > 0)


def test_delay_shifts_arrival_only() -> None:
    """延迟只后移 arrival，capture 与 counts（truth 口径）逐位不动。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    ticks = _ticks(16, period=2)
    clean = pb.apply_tactile_perturbation(
        _force(16),
        ticks,
        condition=pb.tactile_condition("delay", "clean"),
        env_seed_value=seed,
    )
    delayed = pb.apply_tactile_perturbation(
        _force(16),
        ticks,
        condition=pb.tactile_condition("delay", "L2"),
        env_seed_value=seed,
    )
    assert np.array_equal(clean.counts, delayed.counts)
    assert np.array_equal(clean.capture_tick, delayed.capture_tick)
    assert np.array_equal(delayed.arrival_tick, clean.arrival_tick + 3 * 2)


def test_dropout_marks_transport_valid_without_touching_counts() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    ticks = _ticks(200)
    clean = pb.apply_tactile_perturbation(
        _force(200),
        ticks,
        condition=pb.tactile_condition("dropout", "clean"),
        env_seed_value=seed,
    )
    dropped = pb.apply_tactile_perturbation(
        _force(200),
        ticks,
        condition=pb.tactile_condition("dropout", "L2"),
        env_seed_value=seed,
    )
    assert np.array_equal(clean.counts, dropped.counts)
    assert bool(np.all(clean.transport_valid))
    assert int(np.sum(~dropped.transport_valid)) > 0


def test_dropout_max_consecutive_run_is_three() -> None:
    seed = pb.env_seed("bbt_one", 1, split_secret=SECRET)
    ticks = np.arange(4000, dtype=np.int64)
    valid = pb.dropout_transport_valid(ticks, env_seed_value=seed, p=0.8, max_run=3)
    longest = run = 0
    for flag in valid:
        run = run + 1 if not flag else 0
        longest = max(longest, run)
    assert longest == 3


def test_deadband_levels_still_register_reasonable_grasp_force() -> None:
    """L2 触发阈 1.0 N/taxel 下，2 N 的合理抓力仍要能登记。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    condition = pb.tactile_condition("deadband", "L2")
    assert condition.deadband_n == 1.0
    stream = pb.apply_tactile_perturbation(
        _force(2, value=2.0), _ticks(2), condition=condition, env_seed_value=seed
    )
    assert int(stream.counts[0, 0, 0, 0, 0]) > 0


def test_deadband_is_a_gate_not_a_subtraction() -> None:
    """阈值以下归零；阈值以上按原力换算，不减去阈值（同 response.py 的 trigger_force_n）。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    sensor = pb.TactileSensorProfile.from_profile()
    condition = pb.TactileCondition(
        **{**pb.tactile_condition("deadband", "L2").__dict__, "noise_sigma_counts": 0.0}
    )
    below = pb.apply_tactile_perturbation(
        _force(2, value=0.9), _ticks(2), condition=condition, env_seed_value=seed
    )
    assert int(below.counts[0, 0, 0, 0, 0]) == 0
    above = pb.apply_tactile_perturbation(
        _force(2, value=2.0), _ticks(2), condition=condition, env_seed_value=seed
    )
    assert int(above.counts[0, 0, 0, 0, 0]) == round(2.0 * sensor.counts_per_newton)


def test_perturb_recorded_counts_round_trips_above_deadband() -> None:
    """counts 域入口：死区以上能还原，死区以下（counts==0）信息已丢失。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    sensor = pb.TactileSensorProfile.from_profile()
    condition = pb.TactileCondition(
        **{**pb.tactile_condition("noise", "clean").__dict__, "noise_sigma_counts": 0.0}
    )
    base = pb.apply_tactile_perturbation(
        _force(3, value=3.0), _ticks(3), condition=condition, env_seed_value=seed
    )
    again = pb.perturb_recorded_counts(
        base.counts, _ticks(3), condition=condition, env_seed_value=seed, sensor=sensor
    )
    assert np.max(np.abs(again.counts.astype(int) - base.counts.astype(int))) <= 1


def test_recorded_counts_only_take_the_increment_over_the_nominal_chain() -> None:
    """已量化读数带着名义噪声：clean 档恒等，噪声档补足到标称 σ 而不是再叠一份 σ=1。"""

    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    counts = np.random.default_rng(7).integers(0, 200, size=(400, *pb.TAXEL_SHAPE), dtype=np.uint8)
    ticks = _ticks(400)
    clean = pb.perturb_recorded_counts(
        counts, ticks, condition=pb.tactile_condition("noise", "clean"), env_seed_value=seed
    )
    assert np.array_equal(clean.counts, counts)
    noisy = pb.perturb_recorded_counts(
        counts, ticks, condition=pb.tactile_condition("noise", "L2"), env_seed_value=seed
    )
    active = (counts > 20) & (counts < 180)
    added = noisy.counts.astype(float)[active] - counts.astype(float)[active]
    target = pb.tactile_condition("noise", "L2").noise_sigma_counts
    base = pb.TactileSensorProfile.from_profile().noise_sigma_counts
    assert np.std(added) == pytest.approx(np.sqrt(target**2 - base**2), rel=0.05)
    assert np.all(noisy.counts[counts == 0] == 0)


# --------------------------------------------------------------------------- #
# bbt_retain 脉冲
# --------------------------------------------------------------------------- #


def test_retain_impulse_matches_spec() -> None:
    row = pb.retain_impulse_waveform(
        "bbt_retain", 0, split_secret=SECRET, mass_kg=0.057, dt_s=1.0 / 60.0
    )
    assert 0.25 <= row["onset_offset_s"] <= 0.75
    assert row["duration_s"] == pytest.approx(0.10)
    assert row["impulse_ns"] == pytest.approx(0.057 * 0.5)
    assert row["force_n"] == pytest.approx(0.057 * 0.5 / 0.10)
    assert row["direction_xyz"][2] == 0.0  # 横向：无竖直分量


def test_retain_impulse_directions_balanced() -> None:
    names = [
        pb.retain_impulse_waveform("bbt_retain", index, split_secret=SECRET, mass_kg=0.057)[
            "direction"
        ]
        for index in range(16)
    ]
    assert sorted(set(names)) == ["minus_x", "minus_y", "plus_x", "plus_y"]
    assert all(names.count(name) == 4 for name in set(names))


def test_retain_impulse_rejects_invalid_mass() -> None:
    with pytest.raises(pb.PerturbationError, match="perturbation_impulse_mass_invalid"):
        pb.retain_impulse_waveform("bbt_retain", 0, split_secret=SECRET, mass_kg=0.0)


# --------------------------------------------------------------------------- #
# 错误路径：不做静默回退
# --------------------------------------------------------------------------- #


def test_unknown_factor_raises() -> None:
    with pytest.raises(pb.PerturbationError, match="perturbation_factor_unknown:nope"):
        pb.physics_condition("bbt_one", "nope", "L1", 0, split_secret=SECRET)
    with pytest.raises(pb.PerturbationError, match="perturbation_factor_unknown:nope"):
        pb.tactile_condition("nope", "L1")


def test_group_mismatch_and_deferred_factors_raise() -> None:
    with pytest.raises(pb.PerturbationError, match="perturbation_factor_group_mismatch"):
        pb.physics_condition("bbt_one", "noise", "L1", 0, split_secret=SECRET)
    with pytest.raises(pb.PerturbationError, match="perturbation_factor_not_implemented"):
        pb.physics_condition("bbt_one", "vision_lighting", "L1", 0, split_secret=SECRET)


def test_unknown_level_raises() -> None:
    with pytest.raises(pb.PerturbationError, match="perturbation_level_unknown:L3"):
        pb.physics_condition("bbt_one", "object_mass", "L3", 0, split_secret=SECRET)


def test_shape_and_dtype_are_enforced() -> None:
    seed = pb.env_seed("bbt_one", 0, split_secret=SECRET)
    condition = pb.tactile_condition("noise", "L1")
    with pytest.raises(pb.PerturbationError, match="perturbation_tactile_shape_invalid"):
        pb.apply_tactile_perturbation(
            np.zeros((4, 2, 5, 10)), _ticks(4), condition=condition, env_seed_value=seed
        )
    with pytest.raises(pb.PerturbationError, match="perturbation_capture_tick_shape_invalid"):
        pb.apply_tactile_perturbation(
            _force(4), _ticks(3), condition=condition, env_seed_value=seed
        )
    with pytest.raises(pb.PerturbationError, match="perturbation_counts_dtype_invalid"):
        pb.perturb_recorded_counts(
            np.zeros((2, *pb.TAXEL_SHAPE), dtype=np.int16),
            _ticks(2),
            condition=condition,
            env_seed_value=seed,
        )


def test_combination_conditions() -> None:
    combo = pb.combination_condition("low_friction_plus_tactile_delay")
    assert [c["factor"] for c in combo["components"]] == ["friction", "delay"]
    with pytest.raises(pb.PerturbationError, match="perturbation_combination_not_implemented"):
        pb.combination_condition("camera_shift_plus_tactile_dropout")
    with pytest.raises(pb.PerturbationError, match="perturbation_combination_unknown"):
        pb.combination_condition("nope")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_perturb_writes_paired_manifest(tmp_path) -> None:
    from vtla_bench.benchmark.__main__ import main

    out = tmp_path / "mass_l1.json"
    code = main(
        [
            "perturb",
            "bbt_one",
            "--factor",
            "object_mass",
            "--level",
            "L1",
            "--count",
            "8",
            "--split-secret",
            SECRET,
            "--out",
            str(out),
        ]
    )
    assert code == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["count"] == 8
    assert [row["instance_index"] for row in document["instances"]] == list(range(8))
    assert document["instances"][0]["env_seed"] == pb.env_seed("bbt_one", 0, split_secret=SECRET)


def test_cli_perturb_tactile_factor_and_unknown_factor(tmp_path) -> None:
    from vtla_bench.benchmark.__main__ import main

    out = tmp_path / "delay_l2.json"
    assert (
        main(
            [
                "perturb",
                "bbt_retain",
                "--factor",
                "delay",
                "--level",
                "L2",
                "--count",
                "3",
                "--split-secret",
                SECRET,
                "--out",
                str(out),
            ]
        )
        == 0
    )
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["instances"][0]["condition"]["delay_frames"] == 3
    assert main(["perturb", "bbt_one", "--factor", "nope", "--split-secret", SECRET]) == 1


# --------------------------------------------------------------------------- #
# 逐帧增量施加：与批量实现对拍
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "factor,level",
    [
        ("noise", "L2"),
        ("gain", "L2"),
        ("bias", "L2"),
        ("failure", "L1"),
        ("failure", "L2"),
        ("delay", "L2"),
        ("dropout", "L2"),
        ("deadband", "L2"),
        ("noise", "clean"),
    ],
)
def test_runner_matches_batch_bitwise(factor: str, level: str) -> None:
    """录制适配层用的逐帧接口，必须与批量函数逐位一致——否则线上线下不是同一条件。"""

    seed = pb.env_seed("bbt_one", 3, split_secret=SECRET)
    assignment = pb.design_seed("bbt_one", f"tactile/{factor}/assignment", split_secret=SECRET)
    condition = pb.tactile_condition(factor, level, instance_index=3, assignment_seed=assignment)
    n_frames, period = 64, 8
    force = _force(n_frames, value=1.5)
    ticks = _ticks(n_frames, period=period)

    batch = pb.apply_tactile_perturbation(
        force,
        ticks,
        condition=condition,
        env_seed_value=seed,
        instance_index=3,
        assignment_seed=assignment,
        ticks_per_frame=period,
    )
    runner = pb.TactileConditionRunner(
        condition,
        env_seed_value=seed,
        instance_index=3,
        assignment_seed=assignment,
        ticks_per_frame=period,
    )
    frames = [runner.step_force(force[i], int(ticks[i])) for i in range(n_frames)]

    assert np.array_equal(np.stack([f.counts for f in frames]), batch.counts)
    assert [f.arrival_tick for f in frames] == batch.arrival_tick.tolist()
    assert [f.transport_valid for f in frames] == batch.transport_valid.tolist()


def test_runner_counts_entry_matches_perturb_recorded_counts() -> None:
    """counts 入口（在线只拿得到已量化读数）同样对拍批量的 counts 版本。"""

    seed = pb.env_seed("bbt_one", 4, split_secret=SECRET)
    condition = pb.tactile_condition("noise", "L2")
    n_frames, period = 24, 8
    recorded = np.full((n_frames, *pb.TAXEL_SHAPE), 30, dtype=np.uint8)
    ticks = _ticks(n_frames, period=period)

    batch = pb.perturb_recorded_counts(
        recorded, ticks, condition=condition, env_seed_value=seed, instance_index=4
    )
    runner = pb.TactileConditionRunner(
        condition, env_seed_value=seed, instance_index=4, ticks_per_frame=period
    )
    online = np.stack([runner.step(recorded[i], int(ticks[i])).counts for i in range(n_frames)])
    assert np.array_equal(online, batch.counts)


def test_runner_from_manifest_reuses_recorded_condition() -> None:
    instance = pb.condition_manifest("bbt_one", "dropout", "L2", 5, split_secret=SECRET)
    runner = pb.TactileConditionRunner.from_manifest(instance, ticks_per_frame=8)
    assert runner.condition.dropout_p == instance["condition"]["dropout_p"]
    assert runner.env_seed_value == instance["env_seed"]
    with pytest.raises(pb.PerturbationError, match="perturbation_instance_group_mismatch"):
        pb.TactileConditionRunner.from_manifest(
            pb.condition_manifest("bbt_one", "friction", "L1", 0, split_secret=SECRET)
        )


def test_final_deadband_blocks_noise_and_bias_in_batch_and_stream() -> None:
    from dataclasses import replace

    condition = replace(
        pb.tactile_condition("noise", "L2"),
        noise_sigma_counts=3.0,
        bias_amplitude_counts=12.0,
        deadband_n=0.5,
    )
    sensor = pb.TactileSensorProfile.from_profile()
    seed, n_frames = 19, 8
    ticks = _ticks(n_frames, period=8)
    force = np.broadcast_to(np.asarray([0.0, 0.499, 0.5, 0.8]), (n_frames, *pb.TAXEL_SHAPE)).copy()
    batch = pb.apply_tactile_perturbation(force, ticks, condition=condition, env_seed_value=seed)
    runner = pb.TactileConditionRunner(condition, env_seed_value=seed, ticks_per_frame=8)
    streamed = np.stack(
        [runner.step_force(frame, int(tick)).counts for frame, tick in zip(force, ticks)]
    )
    np.testing.assert_array_equal(streamed, batch.counts)
    assert np.count_nonzero(batch.counts[force < 0.5]) == 0
    assert np.any(batch.counts[force == 0.5] > 0)

    expected = force * sensor.counts_per_newton * condition.gain_scale
    expected += batch.draw.bias_counts[None, :, :, None, None]
    expected += pb.tactile_noise_counts(
        ticks, env_seed_value=seed, sigma_counts=condition.noise_sigma_counts
    )
    expected = np.clip(np.rint(expected), 0.0, sensor.saturation_counts).astype(np.uint8)
    expected[force < 0.5] = 0
    np.testing.assert_array_equal(batch.counts, expected)


@pytest.mark.parametrize("value", [0.0, 0.499])
def test_subthreshold_force_stays_zero_with_large_noise_and_bias(value: float) -> None:
    from dataclasses import replace

    condition = replace(
        pb.tactile_condition("noise", "L2"),
        noise_sigma_counts=100.0,
        bias_amplitude_counts=100.0,
        deadband_n=0.5,
    )
    ticks = _ticks(4, period=8)
    force = _force(4, value=value)
    batch = pb.apply_tactile_perturbation(force, ticks, condition=condition, env_seed_value=123)
    runner = pb.TactileConditionRunner(condition, env_seed_value=123, ticks_per_frame=8)
    assert np.count_nonzero(batch.counts) == 0
    for frame, tick in zip(force, ticks):
        assert np.count_nonzero(runner.step_force(frame, int(tick)).counts) == 0


def test_recorded_zero_counts_cannot_be_revived_by_perturbation() -> None:
    from dataclasses import replace

    condition = replace(
        pb.tactile_condition("bias", "L2"),
        noise_sigma_counts=10.0,
        bias_amplitude_counts=12.0,
        deadband_n=0.5,
    )
    recorded = np.zeros((4, *pb.TAXEL_SHAPE), dtype=np.uint8)
    ticks = _ticks(4, period=8)
    batch = pb.perturb_recorded_counts(recorded, ticks, condition=condition, env_seed_value=123)
    runner = pb.TactileConditionRunner(condition, env_seed_value=123, ticks_per_frame=8)
    assert np.count_nonzero(batch.counts) == 0
    for frame, tick in zip(recorded, ticks):
        assert np.count_nonzero(runner.step(frame, int(tick)).counts) == 0
