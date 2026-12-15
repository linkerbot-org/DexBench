"""任务规格与 profile 解析。

这些用例守的是"规格说了算"这条线：judge 的每个阈值都必须来自 YAML，任务里写了
judge 不认识的 checker 要当场失败，``release_ready: false`` 的任务不能混进正式榜。
"""

from __future__ import annotations

import pathlib

import pytest
import yaml

from vtla_bench.benchmark import spec as sp

ALPHA_TASKS = ("bbt_one", "bbt_two")
STAGE_TWO_TASKS = ("bbt_gentle", "bbt_retain", "bbt_count", "bbt_hand_order")
DEMO_TASKS = (
    "bbt_two_shallow",
    "bbt_two_blind_sweep",
    "bbt_one_blind_sweep_wide",
    "bbt_one_blind_sweep_fixed",
    "bbt_two_blind_sweep_fixed",
    "yellow_ball_asset_random_v2",
)


def test_all_shipped_tasks_resolve() -> None:
    tasks = sp.available_tasks()
    assert set(tasks) == set(ALPHA_TASKS + STAGE_TWO_TASKS + DEMO_TASKS)
    for task_id in tasks:
        resolved = sp.load_resolved_task(task_id)
        assert resolved.task_id == task_id
        assert len(resolved.spec_sha256) == 64


def test_only_alpha_tasks_are_release_ready() -> None:
    # 第二阶段四个任务的阈值都还没过自验证，不能进正式榜。
    for task_id in ALPHA_TASKS:
        sp.load_resolved_task(task_id).require_release_ready()
    for task_id in STAGE_TWO_TASKS + DEMO_TASKS:
        resolved = sp.load_resolved_task(task_id)
        with pytest.raises(sp.SpecError, match="benchmark_task_not_release_ready"):
            resolved.require_release_ready()


def test_release_rule_candidate_only_removes_the_draft_marker() -> None:
    draft = sp.load_rule_bundle("0.3.1-draft")
    release = sp.load_rule_bundle("1.0.0-rc1")
    assert release.data == {**draft.data, "rule_version": "1.0.0-rc1"}
    catalog_entry = next(row for row in sp.rule_bundle_catalog() if row["version"] == "1.0.0-rc1")
    assert catalog_entry["draft"] is False


def test_alpha_tasks_are_board_a_only() -> None:
    assert {sp.load_resolved_task(t).task.board for t in ALPHA_TASKS} == {"A"}


def test_shallow_demo_has_explicit_nonrelease_delivery_semantics() -> None:
    demo = sp.load_resolved_task("bbt_two_shallow")
    original = sp.load_resolved_task("bbt_two")
    assert demo.task.data["target_containment"] == "footprint_on_floor"
    assert original.task.data.get("target_containment", "full_volume") == "full_volume"
    assert not demo.task.release_ready
    assert demo.spec_sha256 != original.spec_sha256


def test_unknown_target_containment_is_rejected(tmp_path: pathlib.Path) -> None:
    data = yaml.safe_load((sp.TASK_DIR / "bbt_one.yaml").read_text(encoding="utf-8"))
    data["target_containment"] = "centre_only"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(sp.SpecError, match="benchmark_task_target_containment_invalid"):
        sp.load_task_spec(path)


def test_spec_hash_changes_with_any_threshold(tmp_path: pathlib.Path) -> None:
    """规格哈希覆盖任务与四个 profile：改一个数字就换哈希，report 因此可以自证口径。"""

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for path in sp.PROFILE_DIR.glob("*.yaml"):
        (profiles / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    task = sp.load_task_spec(sp.TASK_DIR / "bbt_one.yaml")
    before = sp.resolve_profiles(task, profiles).spec_sha256

    rules_path = profiles / "rules_0.2.0-draft.yaml"
    data = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    data["checkers"]["lift_clear"]["min_lift_m"] = 0.06
    rules_path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    after = sp.resolve_profiles(task, profiles).spec_sha256
    assert before != after


def test_unknown_checker_is_rejected(tmp_path: pathlib.Path) -> None:
    data = yaml.safe_load((sp.TASK_DIR / "bbt_one.yaml").read_text(encoding="utf-8"))
    data["checkers"].append("vibe_check")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(sp.SpecError, match="benchmark_task_unknown_checker"):
        sp.load_task_spec(path)


def test_success_checker_must_be_listed(tmp_path: pathlib.Path) -> None:
    data = yaml.safe_load((sp.TASK_DIR / "bbt_one.yaml").read_text(encoding="utf-8"))
    data["checkers"].remove("all_done")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(sp.SpecError, match="benchmark_task_success_checker_not_listed"):
        sp.load_task_spec(path)


def test_force_budget_task_must_declare_budget(tmp_path: pathlib.Path) -> None:
    data = yaml.safe_load((sp.TASK_DIR / "bbt_gentle.yaml").read_text(encoding="utf-8"))
    del data["force_budget_n"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(sp.SpecError, match="benchmark_task_force_budget_missing"):
        sp.load_task_spec(path)


def test_missing_rule_key_is_an_error_not_a_default() -> None:
    """阈值取不到必须报错。静默默认值会让"规则改了"变成"判据悄悄变了"。"""

    rules = sp.load_rule_bundle("0.2.0-draft")
    with pytest.raises(sp.SpecError, match="benchmark_rule_missing"):
        rules.number("checkers.held.no_such_threshold")


@pytest.mark.parametrize(
    ("profile_id", "physics_hz", "decimation", "lockstep"),
    [
        ("lab_240_30", 240, 8, True),
        ("sim_60_15_diagnostic", 60, 4, False),
        ("sim_60_30", 60, 2, True),
    ],
)
def test_runtime_profiles(
    profile_id: str, physics_hz: int, decimation: int, lockstep: bool
) -> None:
    profile = sp.load_runtime_profile(profile_id)
    assert profile.physics_hz == physics_hz
    assert profile.control_decimation == decimation
    assert profile.lockstep is lockstep
    assert profile.physics_dt == pytest.approx(1.0 / physics_hz)


def test_duration_to_steps_rounds_up() -> None:
    """时长阈值以秒定义，judge 按 ceil(tau/dt) 换算：同一份规则在两个节拍下含义一致。"""

    lab = sp.load_runtime_profile("lab_240_30")
    sim = sp.load_runtime_profile("sim_60_30")
    assert lab.steps(0.0) == 0
    assert lab.steps(0.025) == 6
    assert lab.steps(0.20) == 48
    assert sim.steps(0.025) == 2
    assert sim.steps(0.20) == 12
    # 恰好整除时不多算一步（0.025 * 240 = 6，不是 7）。
    assert lab.steps(1.0 / 240.0) == 1


def test_scene_profile_records_the_shallow_source_box() -> None:
    """起点盒 5 cm 壁高装 6.5 cm 的球——遮挡必须靠罩体，这是场景事实不是可调参数。"""

    scene = sp.load_scene_profile("ar508_o6_bbt_v0")
    assert scene.object_radius_m * 2 > scene.boxes["A"]["wall_height_m"]
    assert scene.boxes["B"]["wall_height_m"] > scene.object_radius_m * 2
    # alpha 阶段遮挡尚未审核，任何"触觉必需"结论都不成立。
    assert scene.hidden_source_verified is False


def test_sensor_profile_forbids_pre_response_force() -> None:
    """contract.py:133 的 normal_force_n 是响应前的 captured force，不得进观测。"""

    sensor = sp.load_sensor_profile("o6_tactile_v0")
    assert "normal_force_n" in sensor.observation_forbidden
    assert "valid" in sensor.observation_forbidden
    assert sensor.tactile_source == "pipeline"
    assert sensor.tactile_self_contact == "excluded"
