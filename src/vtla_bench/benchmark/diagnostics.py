"""Versioned, evidence-backed dimensions for the ball transfer benchmark."""

from __future__ import annotations

from typing import Any

from .checkers import AttemptOutcome, JudgeContext

DIAGNOSTICS_VERSION = "yellow-ball-complex-v1"

# Metric identifiers are stable; display units never change the stored measurements.
DIMENSIONS = (
    (
        "task",
        "任务与效率",
        "完整取放的完成时间与尝试过程，不以抬升代替最终成功。",
        (
            ("time_to_complete_s", "有效完成时刻"),
            ("episode_duration_s", "录制时长"),
            ("time_to_first_contact_s", "首次触球时刻"),
            ("contact_to_lift_s", "本次触球至抬出"),
            ("attempt_count", "尝试次数"),
            ("regrasp_count", "重抓次数"),
            ("slip_count", "失持次数"),
            ("joint_path_length_rad", "实测关节总行程"),
        ),
    ),
    (
        "grasp",
        "接触与抓持",
        "区分触碰、多指接触、掌系稳定与真正脱离支撑。",
        (
            ("contact_pad_count_mean", "接触指腹数均值"),
            ("contact_pad_count_peak", "最多接触指腹数"),
            ("time_to_stable_grasp_s", "首次掌系稳定时刻"),
            ("stable_grasp_duration_s", "掌系稳定接触累计时长"),
            ("max_object_lift_m", "球心最大抬升"),
            ("max_exit_clearance_m", "球底最大出口净空"),
            ("grasp_force_p95_n", "握持力 P95"),
            ("grasp_force_peak_n", "握持力峰值"),
        ),
    ),
    (
        "transport",
        "搬运与保持",
        "只在合法抬出后的窗口计算；无抬升不是零误差。",
        (
            ("unsupported_hold_longest_s", "脱离支撑最长稳定握持"),
            ("palm_frame_drift_max_m", "连续握持窗最大掌系漂移"),
            ("lift_to_target_s", "抬出至目标上方耗时"),
            ("transport_object_path_m", "完成搬运的球心路径"),
            ("transport_path_directness", "搬运路径直达比"),
            ("transport_speed_peak_mps", "搬运球速峰值"),
            ("transport_held_ratio", "搬运窗稳定握持占比"),
            ("transport_support_ratio", "搬运窗环境支撑占比"),
        ),
    ),
    (
        "placement",
        "释放与放稳",
        "位置误差仅作诊断，完整球体容纳与稳定释放仍由裁判判断。",
        (
            ("release_height_m", "释放时球底高度"),
            ("release_speed_mps", "释放速度"),
            ("first_impact_impulse_ns", "首次落盒冲量"),
            ("release_to_settle_s", "释放至放稳耗时"),
            ("settle_to_commit_s", "放稳至提交耗时"),
            ("post_commit_stable_s", "提交后终局稳定时长"),
            ("final_target_center_error_xy_m", "终局目标中心平面误差"),
            ("final_target_edge_margin_m", "终局球体边缘余量"),
            ("final_object_speed_mps", "终局球速"),
        ),
    ),
    (
        "safety",
        "安全与环境",
        "力来自仿真接触真值；穿透和碰撞覆盖缺证据时不能认定安全。",
        (
            ("wall_contact_impulse_ns", "指腹碰壁总冲量"),
            ("overforce_duration_s", "超过任务力预算时长"),
            ("overforce_exposure_ns", "超力累积量"),
            ("max_penetration_m", "已核验最大穿透"),
            ("source_box_shift_m", "源盒最大位移"),
            ("target_box_shift_m", "目标盒最大位移"),
            ("contact_overflow_steps", "接触记录溢出步数"),
        ),
    ),
    (
        "execution",
        "动作与时序",
        "请求已过闸门；跟踪误差使用后续观测，不能拿动作前状态比较。",
        (
            ("accepted_step_p95_rad", "接受目标单步变化 P95"),
            ("accepted_step_peak_rad", "接受目标最大单步变化"),
            ("joint_jerk_rms_rad_s3", "实测关节 jerk RMS"),
            ("clipped_action_frame_ratio", "记录裁剪标志的动作占比"),
            ("action_request_accept_gap_rad", "请求与接受最大差值"),
            ("next_observation_target_rmse_rad", "下一观测相对目标 RMSE"),
            ("post_action_observation_pairs", "有效动作后观测对数"),
            ("policy_wall_latency_p95_s", "记录策略调用墙钟延迟 P95"),
        ),
    ),
    (
        "tactile",
        "触觉与观测",
        "触觉counts不是牛顿；接触与合手时序不能单独证明模型利用了触觉。",
        (
            ("contact_exposure_ratio", "触球接触占比"),
            ("closure_onset_right_s", "右手合手起点"),
            ("contact_to_closure_right_s", "触球至右手合手时间差"),
            ("tactile_first_feedback_right_s", "右手首次触觉读数时刻"),
            ("pre_touch_hand_change_right_rad", "摸到前手指指令变化量"),
            ("touch_to_hand_motion_right_s", "摸到至开始动手时间差"),
            ("contact_to_hand_motion_right_s", "真实触球至开始动手时间差"),
            ("tactile_counts_peak", "触觉计数峰值"),
            ("tactile_saturation_ratio", "触觉饱和占比"),
            ("obs_capture_rate", "观测采集机会覆盖率"),
            ("obs_transport_valid_ratio", "观测传输有效率"),
            ("obs_delivery_lag_s", "观测交付仿真延迟"),
        ),
    ),
)

STAGES = (
    ("touch", "触球"),
    ("caged", "多指接触"),
    ("lift_clear", "合法抬出"),
    ("above_target", "到达目标上方"),
    ("release_in", "合法释放"),
    ("settled_in", "目标内放稳"),
    ("commit", "撤手提交"),
)


def build_diagnostics(
    context: JudgeContext, outcome: AttemptOutcome, metrics: dict
) -> dict[str, Any]:
    dimensions = []
    for key, title, description, definitions in DIMENSIONS:
        if (
            key == "execution"
            and context.record.meta["runtime"].get("execution_mode") == "model_capability"
        ):
            description = "模型目标仅经关节限位，不经示范闸门；跟踪误差使用动作后的观测。"
        entries = []
        for metric_id, label in definitions:
            if metric_id not in metrics:
                continue
            metric = metrics[metric_id]
            entries.append({"id": metric_id, "label": label, **metric})
        dimensions.append(
            {
                "id": key,
                "title": title,
                "description": description,
                "available": sum(entry["value"] is not None for entry in entries),
                "total": len(entries),
                "metrics": entries,
            }
        )

    stages = []
    for name, label in STAGES:
        reached, retained = [], []
        for attempt in outcome.attempts:
            tick = attempt.caged_index if name == "caged" else attempt.milestones.get(name)
            if tick is None:
                continue
            item = {
                "object_uid": attempt.object_uid,
                "attempt_id": attempt.attempt_id,
                "tick": int(tick),
                "time_s": tick * context.dt,
            }
            reached.append(item)
            if attempt.active if name == "caged" else attempt.achieved(name):
                retained.append(item)
        stages.append(
            {
                "id": name,
                "label": label,
                "ever_reached": bool(reached),
                "retained": bool(retained),
                "first_reached_s": min((item["time_s"] for item in reached), default=None),
                "evidence": reached,
            }
        )

    return {
        "schema": "vtla.manipulation_diagnostics.v1",
        "version": DIAGNOSTICS_VERSION,
        "dimensions": dimensions,
        "stages": stages,
        "attempts": [attempt.as_dict(context.dt) for attempt in outcome.attempts],
        "runtime_warnings": [
            {**event, "time_s": float(event["tick"]) * context.dt}
            for event in context.record.events
            if event.get("name") == "runtime_guard_observed" and event.get("stop_enforced") is False
        ],
        "protocol": {
            "task_id": context.spec.task.task_id,
            "success_checker": context.spec.task.success_checker,
            "target_containment": context.spec.task.data.get("target_containment", "full_volume"),
            "required_objects": context.spec.task.required_objects,
            "rule_version": context.spec.rules.version,
            "spec_sha256": context.spec.spec_sha256,
            "physics_hz": context.spec.runtime.physics_hz,
            "control_hz": context.spec.runtime.physics_hz / context.spec.runtime.control_decimation,
            "task_timeout_s": context.spec.task.timeout_s,
            "execution_mode": context.record.meta["runtime"].get(
                "execution_mode", "legacy_unspecified"
            ),
            "contact_guard_behavior": context.record.meta["runtime"].get(
                "contact_guard_behavior", "legacy_unspecified"
            ),
            "checkers": context.spec.rules.data["checkers"],
            "hard_violations": context.spec.rules.data["hard_violations"],
        },
        "scope": "Evidence-backed diagnostics of a full ball transfer. No new composite score or causal tactile-use claim.",
    }
