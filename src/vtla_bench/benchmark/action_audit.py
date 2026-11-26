"""Attribute recorded execution changes without treating adapters as model skill."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .signals import build_signals

VERSION = "raw-action-audit-v1"
TOLERANCE_RAD = 1e-5


def build_action_audit(source_run, *, channel="unknown"):
    signals = build_signals(source_run, max_points=2**31 - 1)
    raw, requested, accepted = (
        signals["series"][key] for key in ("model_raw", "requested", "accepted")
    )
    measured = signals["series"]["measured"]
    metrics = []

    def add(key, label, value, unit, support, reason="", source="model_event+act"):
        metrics.append(
            {
                "id": key,
                "label": label,
                "value": value,
                "unit": unit,
                "source": source,
                "window": "paired_model_output_and_executed_action",
                "support_n": support,
                "missing_reason": reason,
                "rule_version": VERSION,
            }
        )

    pairs, ambiguous = [], set()
    predictions = {}
    for index, packet in enumerate(raw["obs_packet_ids"]):
        if type(packet) is not int or packet < 0:
            continue
        if packet in predictions:
            ambiguous.add(packet)
        predictions[packet] = index
    if signals["mapping"]["available"] and requested["available"] and accepted["available"]:
        for index, packet in enumerate(requested["obs_packet_ids"]):
            raw_index = predictions.get(packet)
            if raw_index is None or packet in ambiguous or not 0 <= packet < len(measured["ticks"]):
                continue
            if (
                index >= len(accepted["obs_packet_ids"])
                or accepted["obs_packet_ids"][index] != packet
                or raw["ticks"][raw_index] != measured["ticks"][packet]
                or requested["ticks"][index] <= raw["ticks"][raw_index]
                or not np.isclose(
                    raw["time_s"][raw_index],
                    raw["ticks"][raw_index] / signals["physics_hz"],
                    atol=1e-7,
                    rtol=0,
                )
            ):
                continue
            pairs.append((raw_index, index))
    gap = np.asarray([np.asarray(requested["values"][a]) - raw["values"][p] for p, a in pairs])
    reason = (
        "" if pairs else signals["mapping"].get("missing_reason") or "no_paired_raw_model_actions"
    )
    add(
        "model_request_modified_ratio",
        "模型输出被修改的动作占比",
        float(np.any(np.abs(gap) > TOLERANCE_RAD, axis=1).mean()) if pairs else None,
        "fraction",
        len(pairs),
        reason,
    )
    add(
        "model_request_gap_rmse_rad",
        "原始输出至执行请求 RMSE",
        float(np.sqrt(np.mean(gap**2))) if pairs else None,
        "rad",
        len(pairs),
        reason,
    )
    add(
        "model_request_gap_peak_rad",
        "原始输出至执行请求最大差值",
        float(np.abs(gap).max()) if pairs else None,
        "rad",
        len(pairs),
        reason,
    )
    add(
        "raw_action_pair_coverage",
        "动作与原始预测配对覆盖率",
        len(pairs) / requested["total_samples"] if requested["total_samples"] else None,
        "fraction",
        requested["total_samples"],
        "" if requested["total_samples"] else "no_actions",
    )
    latency = [value for value in raw["inference_wall_s"] if value is not None]
    for percentile in (50, 95, 99):
        add(
            f"model_inference_wall_p{percentile}_s",
            f"模型推理墙钟延迟 P{percentile}",
            float(np.percentile(latency, percentile)) if latency else None,
            "s",
            len(latency),
            "" if latency else "model_inference_timing_not_recorded",
            source="model_event",
        )
    projection = [
        event for event in signals["events"] if event.get("name") == "sweep_projection_end"
    ]
    return {
        "schema": "vtla.action_audit.v1",
        "version": VERSION,
        "channel": channel,
        "source_sha256": signals["source_sha256"],
        "mapping": signals["mapping"],
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tolerance_rad": TOLERANCE_RAD,
        "paired_actions": len(pairs),
        "ambiguous_prediction_packets": sorted(ambiguous),
        "metrics": metrics,
        "projection_events": projection,
        "scope": "Differences are not actuator tracking error. The release channel declares whether demonstration projection/gate/freeze are enabled; raw_joint_targets only retains actuator joint limits and recording precision. Timing is recorded model-call wall time, not simulation time or a tactile-use causal test.",
    }
