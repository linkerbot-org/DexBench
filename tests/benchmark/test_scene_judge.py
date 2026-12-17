from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from scene_fixtures import fixture, save

from vtla_bench.benchmark.__main__ import main
from vtla_bench.benchmark.scenes import available_scene_tasks, judge_scene, load_scene_task
from vtla_bench.benchmark.scenes.summary import summarize

# Synthetic analytic fixtures in scene_fixtures.py cover rigid-body tasks S1–S5;
# VBD deformable tasks S6–S7 are validated against full Newton VBD rollouts.
ANALYTIC_FIXTURE_TASKS = [t for t in available_scene_tasks() if not t.startswith(("s6_", "s7_"))]


@pytest.mark.parametrize("task", ANALYTIC_FIXTURE_TASKS)
@pytest.mark.parametrize("hz", [60, 240])
def test_positive_analytic_evidence_is_not_a_physical_certification(tmp_path, task, hz):
    record = fixture(task, tmp_path, hz)
    result = judge_scene(record).as_dict()
    assert result["outcome"] == "passed", result
    assert result["success"] is True
    assert result["score"]["status"] == "provisional"
    assert result["score"]["S"] == 1 and result["score"]["P"] == pytest.approx(1.0)
    assert 90 <= result["score"]["value"] <= 100
    metrics = load_scene_task(task).data["metrics"]
    assert set(metrics) <= set(result["metrics"]), "每个声明的指标都要出现在报告里（可为 None）"
    assert result["leaderboard_eligible"] is False
    assert result["safety_status"] == "unverified"
    assert result["controller_kind"] == "synthetic"
    assert result == judge_scene(record).as_dict()


@pytest.mark.parametrize("task", ANALYTIC_FIXTURE_TASKS)
def test_missing_evidence_is_not_zero_or_success(tmp_path, task):
    r = fixture(task, tmp_path)
    del r.manifest["evaluation"]
    r.events = [{"name": "success", "success": True}]
    report = judge_scene(r).as_dict()
    assert report["outcome"] == "insufficient_evidence"
    assert report["success"] is None


def test_s1_measures_grip_response_to_the_hidden_load(tmp_path):
    m = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()["metrics"]
    assert m["load_ratio"] == pytest.approx(2.0)
    assert m["grip_budget_ratio"] == pytest.approx(2 / (0.1 * 9.81 / 0.5))
    assert m["grip_gain"] == pytest.approx(2.0)
    assert m["grip_response_latency_s"] == pytest.approx(0.1, abs=2 / 60)
    assert m["slip_at_arrest_m"] == pytest.approx(0.008, abs=1e-3)
    assert m["arrest_time_s"] == pytest.approx(0.3, abs=2 / 60)


def test_s1_squeezing_hard_from_the_start_is_not_a_slip_recovery(tmp_path):
    report = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path, pre_grip=3.0, grip_gain=1.0)).as_dict()
    assert report["outcome"] == "failed"
    assert report["success"] is False
    assert report["violations"][0]["name"] == "overgrip_before_load"
    assert report["score"]["status"] == "violated"
    assert report["score"]["S"] == 0
    assert report["score"]["value"] == pytest.approx(30.0 * report["score"]["P"] * 0.5, abs=1e-2)
    assert report["score"]["value"] <= 15.0


def test_s1_not_tightening_lets_the_can_slide_too_far(tmp_path):
    report = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path, slip_m=0.03, grip_gain=1.0)).as_dict()
    assert report["outcome"] == "failed"
    assert next(c for c in report["checks"] if c["name"] == "arrest")["status"] == "failed"
    assert report["metrics"]["grip_response_latency_s"] is None
    assert report["metrics"]["max_slip_m"] == pytest.approx(0.03, abs=1e-3)
    assert 0 < report["score"]["value"] < 60


def test_s1_load_must_come_from_physics_and_follow_the_protocol(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["target_external_force_w"][:] = 0
    assert "missing:load_not_applied" in judge_scene(r).as_dict()["missing_evidence"]
    r = fixture("s1_grasp_slip_recovery", tmp_path, load_ratio=1.0)
    assert "load_protocol_violated:below_min_ratio" in judge_scene(r).as_dict()["missing_evidence"]
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["target_external_force_w"][:30, 2] = -2.0
    report = judge_scene(r).as_dict()
    assert report["outcome"] == "insufficient_evidence"
    assert "load_protocol_violated:before_lift" in report["missing_evidence"]
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    del r.truth["target_external_force_w"]
    assert judge_scene(r).as_dict()["success"] is None


def test_s1_friction_must_remain_fixed(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["target_friction"][300:, 1] = 0.1
    report = judge_scene(r).as_dict()
    assert report["outcome"] == "failed"
    assert report["safety_status"] == "unverified"


def test_s1_empty_hand_lift_cannot_prove_object_lift(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["body_pose"][:, 0, 2] = 0.1
    r.truth["target_external_force_w"][:] = 0  # 仿真只在罐子离桌持稳后才加载荷
    assert judge_scene(r).as_dict()["outcome"] == "failed"


def test_s2_wrist_rotation_is_not_in_hand_rotation(tmp_path):
    r = fixture("s2_inhand_reorient", tmp_path)
    r.truth["body_pose"][:, 1, 3:] = r.truth["body_pose"][:, 0, 3:]
    report = judge_scene(r).as_dict()
    assert report["success"] is False
    assert next(c for c in report["checks"] if c["name"] == "reorient")["status"] == "failed"


def test_s3_depth_without_alignment_or_actual_black_pixels_is_not_blind_success(tmp_path):
    r = fixture("s3_blind_insertion", tmp_path)
    r.truth["body_pose"][:, 0, 0] += 0.02
    assert judge_scene(r).as_dict()["outcome"] == "failed"
    r = fixture("s3_blind_insertion", tmp_path)
    r.arrays["obs_rgb"][:] = 255
    result = judge_scene(r).as_dict()
    assert result["outcome"] == "insufficient_evidence"
    assert "blind_protocol_not_full_black" in result["missing_evidence"]


def test_s4_fixed_bolt_and_missing_torque_cannot_certify_bimanual_screw(tmp_path):
    r = fixture("s4_bimanual_screw", tmp_path)
    r.manifest["evaluation"]["roles"]["base"]["dynamic"] = False
    assert judge_scene(r).as_dict()["success"] is None
    r = fixture("s4_bimanual_screw", tmp_path)
    del r.truth["screw_axial_torque_nm"]
    assert judge_scene(r).as_dict()["success"] is None


def test_s5_early_release_and_missing_left_tactile_are_not_success(tmp_path):
    r = fixture("s5_tactile_handover", tmp_path)
    mask = r.truth["contact_actor_b"] == 2
    r.truth["contact_normal_impulse_ns"][mask] = 0
    assert judge_scene(r).as_dict()["success"] is False
    r = fixture("s5_tactile_handover", tmp_path)
    r.meta["runtime"]["tactile_hand_available"] = ["right"]
    assert judge_scene(r).as_dict()["outcome"] == "insufficient_evidence"


@pytest.mark.parametrize("task", ANALYTIC_FIXTURE_TASKS)
def test_overflow_fault_and_timeout_never_pass(tmp_path, task):
    r = fixture(task, tmp_path)
    r.truth["contact_overflow"][2] = True
    assert judge_scene(r).as_dict()["outcome"] == "platform_fault"
    r = fixture(task, tmp_path)
    spec = load_scene_task(task)
    spec.data["timeout_s"] = 0.1
    assert judge_scene(r, spec).as_dict()["success"] is not True


def test_cli_judge_validate_and_summary_are_integrated(tmp_path):
    directory = save(fixture("s5_tactile_handover", tmp_path))
    assert main(["validate", str(directory)]) == 0
    assert main(["judge", str(directory)]) == 0
    assert main(["scene-summary", str(tmp_path)]) == 0
    assert main(["aggregate", str(tmp_path)]) == 0
    assert (tmp_path / "scene-summary.json").is_file()
    assert list(directory.glob("reports/*.json"))


def test_summary_keeps_denominators_and_sources_separate(tmp_path):
    row = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    stopped = copy.deepcopy(row)
    stopped.update(episode_uuid="stopped", outcome="stopped", success=None)
    teleop = copy.deepcopy(row)
    teleop.update(controller_kind="teleop")
    groups = summarize([row, row, stopped, teleop])["groups"]
    assert len(groups) == 2
    synthetic = next(g for g in groups if g["controller_kind"] == "synthetic")
    assert synthetic["recorded"] == 2
    assert synthetic["evaluated"] == 1
    assert synthetic["outcomes"]["stopped"] == 1


def test_nonfinite_input_cannot_become_success(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["body_pose"][100, 0, 0] = np.nan
    assert judge_scene(r).as_dict()["outcome"] == "insufficient_evidence"


def test_full_object_containment_not_just_center(tmp_path):
    r = fixture("s5_tactile_handover", tmp_path)
    r.manifest["evaluation"]["target_region"]["bounds_local_m"][1][0] = 0.001
    assert judge_scene(r).as_dict()["success"] is False


def test_aliased_palm_and_object_and_incomplete_cadence_are_rejected(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.manifest["evaluation"]["roles"]["palm_right"]["body_index"] = 0
    assert judge_scene(r).as_dict()["success"] is None
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.meta["runtime"]["obs_period_ticks"] = 3
    assert judge_scene(r).as_dict()["success"] is None


def test_hand_force_and_thread_without_contact_are_failures(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["contact_normal_impulse_ns"] *= 100
    assert judge_scene(r).as_dict()["safety_status"] == "violated"
    r = fixture("s4_bimanual_screw", tmp_path)
    r.truth["contact_normal_impulse_ns"][r.truth["contact_actor_b"] == 3] = 0
    assert judge_scene(r).as_dict()["success"] is False


def test_grasp_requires_distinct_finger_pads(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["contact_normal_impulse_ns"][r.truth["contact_actor_b"] == 6] = 0
    assert judge_scene(r).as_dict()["success"] is not True


def test_bbt_and_scene_task_identity_cannot_be_relabelled(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.meta["task_id"] = "bbt_one"
    assert judge_scene(r, load_scene_task("s1_grasp_slip_recovery")).as_dict()["success"] is None


def test_model_and_ablation_identities_never_pool(tmp_path):
    r = fixture("s5_tactile_handover", tmp_path)
    r.meta["runtime"]["controller_kind"] = "model"
    assert judge_scene(r).as_dict()["success"] is None
    rows = []
    for controller, condition in [
        ("checkpoint-a", "tactile"),
        ("checkpoint-b", "tactile"),
        ("checkpoint-b", "masked"),
    ]:
        r.meta["runtime"]["controller_id"] = controller
        r.manifest["evaluation"]["condition_id"] = condition
        rows.append(judge_scene(r).as_dict())
    assert len(summarize(rows)["groups"]) == 3


def test_verdict_maps_success_outcome_and_first_failure_reason(tmp_path):
    """平台统一读 ``verdict``：passed 取 success，status 取 outcome，reason 按固定优先级。"""
    passed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    assert passed["verdict"] == {"passed": True, "status": "passed", "reason": None}

    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.truth["target_friction"][300:, 1] = 0.1
    failed = judge_scene(r).as_dict()
    assert failed["verdict"] == {
        "passed": False,
        "status": "failed",
        "reason": failed["violations"][0]["name"],
    }

    r = fixture("s1_grasp_slip_recovery", tmp_path)
    del r.manifest["evaluation"]
    missing = judge_scene(r).as_dict()
    assert missing["verdict"] == {
        "passed": None,
        "status": "insufficient_evidence",
        "reason": missing["missing_evidence"][0],
    }

    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.meta.update(status="aborted", abort_reason="user_stop")
    r.truth["body_pose"][:, 0, 2] = 0.1
    r.truth["target_external_force_w"][:] = 0
    stopped = judge_scene(r).as_dict()
    assert stopped["outcome"] == "stopped"
    assert stopped["verdict"] == {"passed": None, "status": "stopped", "reason": "user_stop"}


def test_cli_judges_the_legacy_s1_task_id_recorded_by_dexgen(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.meta["task_id"] = "s1_can_slip_v1"
    directory = save(r)
    assert main(["judge", str(directory)]) == 0
    report = json.loads(next(directory.glob("reports/*.json")).read_text())
    assert report["task_id"] == "s1_grasp_slip_recovery"
    # 旧录制缺新合同的身份字段：证据不足，而不是 CLI 直接报错。
    assert report["verdict"]["passed"] is None
    assert "task_identity_mismatch" in report["missing_evidence"]


def test_s2_palm_must_face_down_while_reorienting(tmp_path):
    report = judge_scene(fixture("s2_inhand_reorient", tmp_path)).as_dict()
    assert report["metrics"]["rotation_progress"] == pytest.approx(1.0, abs=0.1)
    assert report["metrics"]["min_contact_pads"] == 2
    assert report["metrics"]["contact_loss_events"] == 0
    r = fixture("s2_inhand_reorient", tmp_path)
    r.manifest["evaluation"]["palm_normal_local"] = [0, 0, 1]
    report = judge_scene(r).as_dict()
    assert report["outcome"] == "failed"
    assert report["violations"][0]["name"] == "palm_not_down"


def test_s3_hidden_offset_within_clearance_is_not_a_search_challenge(tmp_path):
    report = judge_scene(fixture("s3_blind_insertion", tmp_path)).as_dict()
    assert report["metrics"]["first_contact_s"] == pytest.approx(1.5, abs=0.05)
    assert report["metrics"]["search_time_s"] is not None
    r = fixture("s3_blind_insertion", tmp_path)
    r.manifest["evaluation"]["hidden_offset_m"] = [0.001, 0.0]
    report = judge_scene(r).as_dict()
    assert report["outcome"] == "insufficient_evidence"
    assert "hidden_offset_not_beyond_clearance" in report["missing_evidence"]


def test_s4_wrist_turning_without_the_cap_lowers_efficiency(tmp_path):
    r = fixture("s4_bimanual_screw", tmp_path)
    q = r.truth["body_pose"][:, 0, 3:]
    half = np.arctan2(q[:, 3], q[:, 0])  # 绕 Z 转角的一半
    r.truth["body_pose"][:, 1, 3:] = np.stack(
        [np.cos(2 * half), 0 * half, 0 * half, np.sin(2 * half)], axis=1
    )
    m = judge_scene(r).as_dict()["metrics"]
    assert m["turn_efficiency"] == pytest.approx(0.5, abs=0.02)
    assert m["in_grasp_slip_deg"] == pytest.approx(360, abs=10)


def test_s5_release_timing_and_tug_are_measured(tmp_path):
    m = judge_scene(fixture("s5_tactile_handover", tmp_path)).as_dict()["metrics"]
    assert m["release_latency_s"] == pytest.approx(0.5, abs=2 / 60)
    assert m["tug_force_peak_n"] == pytest.approx(2.0)
    assert m["object_jump_m"] == pytest.approx(0.0, abs=1e-6)


def test_partial_progress_scores_without_success(tmp_path):
    r = fixture("s5_tactile_handover", tmp_path)
    r.manifest["evaluation"]["target_region"]["bounds_local_m"][1][0] = 0.001
    score = judge_scene(r).as_dict()["score"]
    assert score["S"] == 0 and score["Q"] is None
    assert score["value"] == pytest.approx(30 * 0.75)


def test_summary_pairs_intact_and_masked_instances_for_tactile_dependence(tmp_path):
    passed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    failed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path, slip_m=0.03, grip_gain=1.0)).as_dict()
    rows = []
    for i in range(6):
        for condition, base in (("id.intact", passed), ("id.masked", failed if i < 5 else passed)):
            row = copy.deepcopy(base)
            row.update(episode_uuid=f"{condition}-{i}", condition_id=condition, instance_id=f"seed-{i}")
            rows.append(row)
    unpaired = copy.deepcopy(passed)
    unpaired.update(episode_uuid="lonely", condition_id="id.intact", instance_id="seed-99")
    summary = summarize(rows + [unpaired])
    intact = next(g for g in summary["groups"] if g["condition_id"] == "id.intact")
    assert intact["evaluated"] == 7 and intact["successes"] == 7
    assert intact["success_ci95"][0] < 1 and intact["success_ci95"][1] == 1
    assert intact["stage_reach"]["arrest"] == 1
    masked = next(g for g in summary["groups"] if g["condition_id"] == "id.masked")
    assert masked["first_failed_stage"] == {"arrest": 5}
    assert masked["metric_median"]["max_slip_m"] == pytest.approx(0.03, abs=1e-3)
    (tri,) = summary["tactile_dependence"]
    assert tri["pairs"] == 6 and tri["distribution"] == "id"
    assert (tri["intact_successes"], tri["masked_successes"]) == (6, 1)
    assert tri["tri"] == pytest.approx(5 / 6)
    assert tri["significant"] is True


def test_summary_reports_each_tactile_condition_drop_against_intact(tmp_path):
    passed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    failed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path, slip_m=0.03, grip_gain=1.0)).as_dict()
    rows = []
    for i in range(4):
        for condition, base in (("id.intact", passed), ("id.masked", failed),
                                ("id.noise_l2", failed if i == 0 else passed)):
            row = copy.deepcopy(base)
            row.update(episode_uuid=f"{condition}-{i}", condition_id=condition, instance_id=f"seed-{i}")
            rows.append(row)
    drops = {d["tactile_condition"]: d for d in summarize(rows)["condition_drops"]}
    assert set(drops) == {"masked", "noise_l2"}
    assert drops["masked"]["drop"] == pytest.approx(1.0)
    assert drops["noise_l2"]["pairs"] == 4 and drops["noise_l2"]["condition_successes"] == 3
    assert drops["noise_l2"]["drop"] == pytest.approx(0.25)


def test_summary_reports_each_ood_factor_drop_against_in_distribution(tmp_path):
    passed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    failed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path, slip_m=0.03, grip_gain=1.0)).as_dict()
    rows = []
    for i in range(4):
        for condition, base in (("id.intact", passed), ("ood.mass_friction.intact", failed if i < 3 else passed),
                                ("id.masked", failed), ("ood.mass_friction.masked", failed)):
            row = copy.deepcopy(base)
            row.update(episode_uuid=f"{condition}-{i}", condition_id=condition, instance_id=f"seed-{i}")
            rows.append(row)
    summary = summarize(rows)
    drops = {(d["distribution"], d["tactile_condition"]): d for d in summary["distribution_drops"]}
    assert set(drops) == {("ood.mass_friction", "intact"), ("ood.mass_friction", "masked")}
    intact = drops[("ood.mass_friction", "intact")]
    assert (intact["pairs"], intact["id_successes"], intact["distribution_successes"]) == (4, 4, 1)
    assert intact["drop"] == pytest.approx(0.75)
    assert drops[("ood.mass_friction", "masked")]["drop"] == pytest.approx(0.0)
    # 触觉依赖度仍只在同一分布内配对
    assert {t["distribution"] for t in summary["tactile_dependence"]} == {"id", "ood.mass_friction"}


def test_policy_fault_is_a_scored_failure_even_without_complete_evidence(tmp_path):
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    del r.manifest["evaluation"]
    r.meta["status"] = "policy_fault"
    fault = {
        "category": "policy_fault",
        "scope": "episode",
        "reason": "policy_action_not_finite",
    }
    r.events = [{"name": "policy_fault", "fault": fault}]
    report = judge_scene(r).as_dict()
    assert report["outcome"] == "policy_fault"
    assert report["success"] is False
    assert report["score"]["value"] == 0.0
    assert report["score"]["status"] == "policy_fault"
    assert report["verdict"] == {
        "passed": False,
        "status": "policy_fault",
        "reason": "policy_action_not_finite",
    }


def test_summary_uses_only_final_attempt_and_counts_policy_faults(tmp_path):
    passed = judge_scene(fixture("s1_grasp_slip_recovery", tmp_path)).as_dict()
    first = copy.deepcopy(passed)
    first.update(
        outcome="platform_fault",
        success=None,
        score=None,
        attempt_index=0,
        retry_count=0,
        request_sha256="b" * 64,
    )
    final = copy.deepcopy(passed)
    final.update(
        attempt_index=1,
        retry_count=1,
        request_sha256="b" * 64,
        platform_fault_attempts=1,
    )
    r = fixture("s1_grasp_slip_recovery", tmp_path)
    r.meta["status"] = "policy_fault"
    r.events = [
        {
            "name": "policy_fault",
            "fault": {"category": "policy_fault", "scope": "episode", "reason": "bad_action"},
        }
    ]
    pf = judge_scene(r).as_dict()
    pf["episode_uuid"] = "pf-1"
    (group,) = summarize([final, first, pf])["groups"]
    assert group["recorded"] == 2
    assert group["evaluated"] == 2
    assert group["successes"] == 1
    assert group["n_policy_faults"] == 1
    assert group["retry_count"] == 1
    assert group["platform_fault_attempts"] == 1


def test_seven_scene_032_combined_judge_hash_matches_production():
    import hashlib
    from vtla_bench.benchmark.scenes.judge import JUDGE_VERSION, scene_judge_hash

    assert JUDGE_VERSION == "seven-scene-0.3.2"
    tasks = [
        "s1_grasp_slip_recovery",
        "s2_inhand_reorient",
        "s3_blind_insertion",
        "s4_bimanual_screw",
        "s5_tactile_handover",
        "s6_vbd_cup_stack",
        "s7_vbd_blind_ball_grasp",
    ]
    pairs = [[tid, scene_judge_hash(load_scene_task(tid))] for tid in tasks]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    assert digest == "2fa1eb0eba036454"

