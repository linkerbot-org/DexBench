"""几何与接触状态：容器判据、滞回、持物漂移。

断言风格按 tests/tactile/test_response.py：检验**该有的性质**（单调、滞回、
全体包含、随盒移动），阈值本身从 rules bundle 里取，改了 YAML 用例跟着变。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtla_bench.benchmark import geometry as geo
from vtla_bench.benchmark import spec as sp

CAVITY = {
    "xmin": -0.10,
    "xmax": 0.10,
    "ymin": -0.075,
    "ymax": 0.075,
    "z_floor": 0.0,
    "z_rim": 0.125,
}


@pytest.fixture(scope="module")
def rules() -> sp.RuleBundle:
    return sp.load_rule_bundle("0.2.0-draft")


@pytest.fixture(scope="module")
def runtime() -> sp.RuntimeProfile:
    return sp.load_runtime_profile("lab_240_30")


def _box(**overrides) -> geo.BoxGeometry:
    entry = {
        "cavity_local": dict(CAVITY),
        "z_exit_local": CAVITY["z_rim"],
        "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "dynamic": False,
        "actor_ids": [1],
        "floor_actor_ids": [1],
    }
    entry.update(overrides)
    return geo.BoxGeometry.from_manifest("B", entry)


# ---------------------------------------------------------------------------
# 持续谓词
# ---------------------------------------------------------------------------


def test_sustained_requires_a_full_window() -> None:
    mask = np.array([1, 1, 1, 1, 0, 1, 1], dtype=bool)
    # steps=0 退化成"当步成立"
    assert np.array_equal(geo.sustained(mask, 0), mask)
    # steps=2 要求最近两个完整区间（三个采样点）都成立
    assert np.array_equal(geo.sustained(mask, 2), np.array([0, 0, 1, 1, 0, 0, 0], dtype=bool))


def test_sustained_never_fires_before_the_window_is_full() -> None:
    """开头证据不足一律 False：不能因为"目前为止都成立"就当持续成立。"""

    assert not geo.sustained(np.ones(5, dtype=bool), 5).any()
    assert geo.sustained(np.ones(6, dtype=bool), 5)[5]


def test_sustained_matches_the_rule_bundle_thresholds(rules, runtime) -> None:
    hold_s = rules.number("checkers.lift_clear.hold_s")
    steps = runtime.steps(hold_s)
    mask = np.ones(steps + 5, dtype=bool)
    fired = geo.sustained(mask, steps)
    assert not fired[steps - 1]
    assert fired[steps]


# ---------------------------------------------------------------------------
# 接触滞回
# ---------------------------------------------------------------------------


def test_contact_state_has_hysteresis(rules, runtime) -> None:
    on_force = rules.number("contact.activate_force_n")
    off_force = rules.number("contact.deactivate_force_n")
    on_steps = runtime.steps(rules.number("contact.activate_hold_s"))
    off_steps = runtime.steps(rules.number("contact.deactivate_hold_s"))

    n = 400
    force = np.zeros(n)
    force[50:200] = on_force * 2.0
    # 中间落到上下阈之间：滞回意味着接触**不**断开
    force[120:130] = (on_force + off_force) / 2.0

    state = geo.contact_state(
        force, on_force_n=on_force, off_force_n=off_force, on_steps=on_steps, off_steps=off_steps
    )
    assert not state[49]
    assert state[50 + on_steps]
    assert state[125], "落在上下阈之间时接触必须保持，否则一次数值抖动就判失持"
    assert not state[200 + off_steps + 1]


def test_brief_dip_below_the_upper_threshold_does_not_deactivate(rules, runtime) -> None:
    on_force = rules.number("contact.activate_force_n")
    off_force = rules.number("contact.deactivate_force_n")
    off_steps = runtime.steps(rules.number("contact.deactivate_hold_s"))

    force = np.full(300, on_force * 3.0)
    force[150 : 150 + off_steps] = 0.0  # 掉到零，但不够久
    state = geo.contact_state(
        force,
        on_force_n=on_force,
        off_force_n=off_force,
        on_steps=runtime.steps(rules.number("contact.activate_hold_s")),
        off_steps=off_steps,
    )
    assert state[150 + off_steps - 1]


# ---------------------------------------------------------------------------
# 容器判据
# ---------------------------------------------------------------------------


def test_inside_ball_is_full_containment_not_centre() -> None:
    """齐口沿的球不算在盒内——只看质心会把半露的球判成已交付。"""

    box = _box()
    radius, epsilon = 0.0325, 0.002
    at_rim = np.array([[0.0, 0.0, CAVITY["z_rim"] - radius / 2.0]])
    deep = np.array([[0.0, 0.0, radius + 0.01]])
    assert not box.inside_ball(at_rim, radius, epsilon)[0]
    assert box.inside_ball(deep, radius, epsilon)[0]


def test_inside_ball_rejects_a_ball_pressed_against_the_wall() -> None:
    box = _box()
    radius, epsilon = 0.0325, 0.002
    against_wall = np.array([[CAVITY["xmax"] - radius / 2.0, 0.0, radius + 0.01]])
    assert not box.inside_ball(against_wall, radius, epsilon)[0]


def test_at_source_tolerates_a_box_shallower_than_the_ball() -> None:
    """5 cm 壁高的起点盒装不下 6.5 cm 的球。

    起点侧若用全体包含判据，``bbt_one`` 的 Touch 前置永远不成立，任务根本判不出来。
    所以起点侧用"投影仍在内腔、球底仍低于出口平面"表达"还没被拿出来"。
    """

    shallow = _box(cavity_local={**CAVITY, "z_rim": 0.05}, z_exit_local=0.05)
    radius, epsilon = 0.0325, 0.002
    resting = np.array([[0.0, 0.0, radius]])
    assert not shallow.inside_ball(resting, radius, epsilon)[0]
    assert shallow.at_source(resting, radius, epsilon)[0]

    lifted_out = np.array([[0.0, 0.0, 0.05 + radius + 0.02]])
    assert not shallow.at_source(lifted_out, radius, epsilon)[0]


def test_shallow_receiver_requires_full_footprint_and_floor_proximity() -> None:
    shallow = _box(cavity_local={**CAVITY, "z_rim": 0.047})
    r, e = 0.0325, 0.002
    positions = np.array(
        [[0, 0, r], [0, 0, r + 0.02], [0, 0, r - 0.01], [CAVITY["xmax"] - r, 0, r]]
    )
    assert shallow.on_floor_inset(positions, r, e, 0.005).tolist() == [True, False, False, False]
    assert not shallow.inside_ball(positions, r, e).any()


def test_footprint_inset_forbids_placing_on_the_rim() -> None:
    box = _box()
    radius, inset = 0.0325, 0.002
    centre = np.array([[0.0, 0.0, 0.05]])
    edge = np.array([[CAVITY["xmax"] - radius, 0.0, 0.05]])
    assert box.footprint_inset_contains_xy(centre, radius, inset)[0]
    assert not box.footprint_inset_contains_xy(edge, radius, inset)[0]


def test_container_predicates_follow_a_moving_box() -> None:
    """容器判据在随盒移动的局部系里算：盒被推走，球的"在盒内"结论不该跟着变。"""

    box = _box()
    radius, epsilon = 0.0325, 0.002
    shifted_origin = np.tile(np.array([0.5, -0.3, 0.1]), (3, 1))
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (3, 1))
    world = shifted_origin + np.array([0.0, 0.0, radius + 0.01])
    local = geo.world_to_local(world, shifted_origin, quat)
    assert box.inside_ball(local, radius, epsilon).all()


def test_container_predicates_follow_a_rotated_box() -> None:
    box = _box()
    radius, epsilon = 0.0325, 0.002
    yaw = np.pi / 2.0
    quat = np.tile(np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), (1, 1))
    origin = np.zeros((1, 3))
    # 盒转了 90 度，长轴（局部 x，半宽 0.10）变成世界 y；球沿世界 y 偏 0.06 m 仍在盒内。
    world = np.array([[0.0, 0.06, radius + 0.01]])
    local = geo.world_to_local(world, origin, quat)
    assert box.inside_ball(local, radius, epsilon)[0]
    # 同样的偏移放在世界 x 上落到短轴（半宽 0.075）方向，就出界了。
    world_x = np.array([[0.06, 0.0, radius + 0.01]])
    assert not box.inside_ball(geo.world_to_local(world_x, origin, quat), radius, epsilon)[0]


def test_degenerate_cavity_is_rejected() -> None:
    with pytest.raises(ValueError, match="benchmark_box_cavity_degenerate"):
        _box(cavity_local={**CAVITY, "xmax": -0.2})
    with pytest.raises(ValueError, match="benchmark_box_cavity_flat"):
        _box(cavity_local={**CAVITY, "z_rim": 0.0})


# ---------------------------------------------------------------------------
# 持物漂移
# ---------------------------------------------------------------------------


def test_rolling_max_pairwise_distance_is_exact() -> None:
    points = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.03, 0, 0], [0.03, 0, 0]], dtype=float)
    out = geo.rolling_max_pairwise_distance(points, 2)
    assert not np.isfinite(out[:2]).any(), "窗口没填满时不给结论"
    assert out[2] == pytest.approx(0.03)
    assert out[3] == pytest.approx(0.02)


def test_rolling_drift_is_zero_for_a_rigidly_held_object() -> None:
    points = np.tile(np.array([0.01, -0.02, 0.08]), (50, 1))
    out = geo.rolling_max_pairwise_distance(points, 10)
    assert out[10:].max() == pytest.approx(0.0)


def test_tilt_deg_measures_rotation_away_from_upright() -> None:
    angle = np.deg2rad(30.0)
    quat = np.array([[np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0]])
    assert geo.tilt_deg(quat)[0] == pytest.approx(30.0, abs=1e-6)


def test_quat_to_matrix_is_orthonormal() -> None:
    rng = np.random.default_rng(0)
    quat = rng.normal(size=(8, 4))
    matrices = geo.quat_to_matrix(quat)
    identity = np.einsum("nij,nkj->nik", matrices, matrices)
    assert np.allclose(identity, np.eye(3), atol=1e-9)
