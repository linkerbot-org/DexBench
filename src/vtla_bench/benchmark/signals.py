"""Read recorded signal samples for offline analysis and UI, without interpolation."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np

SCHEMA = "vtla.recorded_signals.v1"
HAND_NAMES = [
    "rh_thumb_cmc_pitch",
    "rh_thumb_cmc_yaw",
    "rh_index_mcp_pitch",
    "rh_middle_mcp_pitch",
    "rh_ring_mcp_pitch",
    "rh_pinky_mcp_pitch",
]
PROJECTION = list(range(7)) + list(range(14, 20))
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Little"]


def _indices(count, limit):
    if count <= limit:
        return np.arange(count), 1
    stride = math.ceil((count - 1) / (limit - 1))
    return np.unique(np.r_[np.arange(0, count, stride), count - 1]), stride


def _missing(reason, source, time_basis):
    return {
        "available": False,
        "missing_reason": reason,
        "source": source,
        "time_basis": time_basis,
        "time_s": [],
        "ticks": [],
        "values": [],
        "total_samples": 0,
        "sample_stride": 1,
        "sampled_indices": [],
    }


def _series(values, times, ticks, *, source, time_basis, limit):
    try:
        values = np.asarray(values, dtype=float)
        times = np.asarray(times, dtype=float)
        if values.size == 0 and times.size == 0:
            return _missing("no_recorded_samples", source, time_basis)
        if (
            values.ndim != 2
            or times.ndim != 1
            or len(values) != len(times)
            or len(ticks) != len(times)
            or not np.isfinite(values).all()
            or not np.isfinite(times).all()
            or np.any(times < 0)
            or np.any(np.diff(times) < 0)
            or any(tick is not None and (type(tick) is not int or tick < 0) for tick in ticks)
        ):
            return _missing("invalid_recorded_samples", source, time_basis)
    except (TypeError, ValueError):
        return _missing("invalid_recorded_samples", source, time_basis)
    if not len(times):
        return _missing("no_recorded_samples", source, time_basis)
    selected, stride = _indices(len(times), limit)
    return {
        "available": True,
        "missing_reason": None,
        "source": source,
        "time_basis": time_basis,
        "time_s": times[selected].tolist(),
        "ticks": [ticks[int(i)] for i in selected],
        "values": values[selected].tolist(),
        "total_samples": len(times),
        "sample_stride": stride,
        "sampled_indices": selected.tolist(),
    }


def _model_names(model):
    names = model.get("joint_names")
    return (
        names
        if (
            isinstance(names, list)
            and len(names) == 13
            and all(isinstance(name, str) and name for name in names)
            and len(set(names)) == 13
        )
        else []
    )


def _mapping(meta, arrays, names, model_error):
    reason = model_error
    if not reason and (
        meta.get("episode_schema") != "evolabs.vtla_bench.episode.v0"
        or meta.get("runtime", {}).get("synth_env") != "dexgen.synth.env"
    ):
        reason = "unsupported_recorded_joint_layout"
    arm = re.fullmatch(r"(arm_right_[A-Za-z0-9_]+_joint_)1", names[0]) if names else None
    if not reason and (
        not arm or names[:7] != [f"{arm[1]}{i}" for i in range(1, 8)] or names[7:] != HAND_NAMES
    ):
        reason = "model_right_arm_hand_names_unverified"
    hands = meta.get("action", {}).get("hand_joint_indices", {})
    if not reason and (
        hands.get("right") != list(range(14, 20)) or hands.get("left") != list(range(20, 26))
    ):
        reason = "recorded_hand_joint_indices_unverified"
    available = [
        arrays[name]
        for name in ("obs_q_rad", "act_requested_q", "act_accepted_q")
        if name in arrays
    ]
    if not reason and (
        not available or any(value.ndim != 2 or value.shape[1] != 26 for value in available)
    ):
        reason = "recorded_joint_dimension_not_26"
    return {
        "available": reason is None,
        "version": "legacy_synth_v0" if reason is None else None,
        "missing_reason": reason,
        "recorded_dimensions": {
            name: list(arrays[name].shape)
            for name in ("obs_q_rad", "act_requested_q", "act_accepted_q")
            if name in arrays
        },
        "projection_indices": PROJECTION if reason is None else [],
        "source": "episode runtime.synth_env, action.hand_joint_indices, recorded model joint_names",
        "warnings": [
            (
                "The 26-column recording has no complete ordered joint-name contract. "
                "This is an explicit legacy SynthEnv layout adapter, not a general robot mapping."
            ),
            "Unverified recorded columns retain recorded_joint_N labels.",
        ],
    }


def build_signals(source_run, *, max_points=1000):
    """Return real right-side samples, keeping every stream's own simulation time."""
    if type(max_points) is not int or max_points < 2:
        raise ValueError("max_points_must_be_at_least_two")
    source_run = Path(source_run).resolve()
    episodes = sorted((source_run / "benchmark").glob("episode_*"))
    if len(episodes) != 1 or not episodes[0].is_dir() or episodes[0].is_symlink():
        raise ValueError("signals_require_one_recorded_episode")
    episode = episodes[0]
    hashes, missing = {}, []

    def read(relative, *, optional=False):
        path = source_run / relative
        if any(parent.is_symlink() for parent in (path, *path.parents) if parent != source_run):
            raise ValueError("signal_source_symlink_not_allowed")
        if not path.exists() and optional:
            missing.append(str(relative))
            return None
        raw = path.read_bytes()
        hashes[str(relative)] = hashlib.sha256(raw).hexdigest()
        return raw

    ep_relative = episode.relative_to(source_run)
    meta = json.loads(read(ep_relative / "meta.json"))
    raw = read(ep_relative / "arrays.npz", optional=True)
    if raw is not None:
        with np.load(io.BytesIO(raw), allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
    else:
        arrays = {}
    raw = read(ep_relative / "events.jsonl", optional=True)
    events = [json.loads(line) for line in raw.splitlines() if line] if raw else []
    raw = read("runtime_contract_000000.json", optional=True)
    runtime = json.loads(raw) if raw else {}
    raw = read("inference_metadata.json", optional=True)
    inference = json.loads(raw) if raw else {}
    model = runtime.get("model") or inference
    model_error = (
        "recorded_model_metadata_mismatch"
        if inference and runtime.get("model") and inference != runtime["model"]
        else None
    )
    names = _model_names(model)
    if not names:
        model_error = model_error or "recorded_model_joint_names_missing"
    hz = meta.get("runtime", {}).get("physics_hz")
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("recorded_physics_hz_invalid")
    mapping = _mapping(meta, arrays, names, model_error)
    joints = [
        {
            "name": name,
            "label": f"J{i + 1}" if i < 7 else name,
            "source_index": PROJECTION[i] if mapping["available"] else None,
        }
        for i, name in enumerate(names)
    ]
    widths = {shape[1] for shape in mapping["recorded_dimensions"].values() if len(shape) == 2}
    recorded_width = next(iter(widths)) if len(widths) == 1 else 0
    recorded = [
        {"index": i, "name": "recorded_joint_" + str(i), "verified_name": False}
        for i in range(recorded_width)
    ]
    if mapping["available"]:
        for name, index in zip(names, PROJECTION, strict=True):
            recorded[index].update(name=name, verified_name=True, name_source="legacy_synth_v0")
    series = {}
    for name, field, clock in (
        ("measured", "obs_q_rad", "obs_capture_tick"),
        ("requested", "act_requested_q", "act_applied_tick"),
        ("accepted", "act_accepted_q", "act_applied_tick"),
    ):
        source, basis = f"arrays.npz:{field}", f"arrays.npz:{clock} / physics_hz"
        if not mapping["available"]:
            series[name] = _missing(mapping["missing_reason"], source, basis)
        elif field not in arrays or clock not in arrays:
            series[name] = _missing("recorded_field_missing", source, basis)
        else:
            ticks = arrays[clock]
            series[name] = _series(
                arrays[field][:, PROJECTION],
                ticks / hz,
                ticks.tolist(),
                source=source,
                time_basis=basis,
                limit=max_points,
            )
    for name in ("requested", "accepted"):
        packets = arrays.get("act_obs_packet_id")
        series[name]["obs_packet_ids"] = (
            [int(packets[i]) for i in series[name]["sampled_indices"]]
            if packets is not None and len(packets) == series[name]["total_samples"]
            else []
        )
    series["requested"]["semantics"] = (
        "Post-gate, post-freeze/clipping execution request; not raw model output."
    )
    series["accepted"]["semantics"] = (
        "Recorded accepted actuation target. Equality with requested does not imply no gate intervention."
    )
    series["measured"]["semantics"] = (
        "Measured state at original observation capture ticks (pre-action)."
    )
    predictions = [event for event in events if event.get("name") == "model_prediction"]
    source, basis = (
        "events.jsonl:model_prediction.position_rad",
        "model_prediction.timestamp_s (policy-input simulation time)",
    )
    if model_error:
        series["model_raw"] = _missing(model_error, source, basis)
    elif any("position_rad" not in event or "timestamp_s" not in event for event in predictions):
        series["model_raw"] = _missing("model_prediction_fields_missing", source, basis)
    else:
        values = [event["position_rad"] for event in predictions]
        if any(not isinstance(value, list) or len(value) != len(names) for value in values):
            series["model_raw"] = _missing("model_prediction_dimension_mismatch", source, basis)
        else:
            ticks = [event.get("policy_capture_tick") for event in predictions]
            series["model_raw"] = _series(
                values,
                [event["timestamp_s"] for event in predictions],
                ticks,
                source=source,
                time_basis=basis,
                limit=max_points,
            )
    series["model_raw"]["event_ticks"] = [
        predictions[i].get("tick") for i in series["model_raw"]["sampled_indices"]
    ]
    series["model_raw"]["semantics"] = (
        "Raw 13-joint prediction before adapter/gate intervention; not a recorded applied action."
    )
    series["model_raw"]["obs_packet_ids"] = [
        predictions[i].get("policy_packet_id") for i in series["model_raw"]["sampled_indices"]
    ]
    series["model_raw"]["inference_wall_s"] = [
        value
        if type(value := predictions[i].get("inference_wall_s")) in (int, float)
        and math.isfinite(value)
        and value >= 0
        else None
        for i in series["model_raw"]["sampled_indices"]
    ]
    tactile_source = "arrays.npz:obs_tactile_counts[:, right, finger, row, column]"
    tactile_basis = "arrays.npz:obs_capture_tick / physics_hz"
    counts = arrays.get("obs_tactile_counts")
    if counts is None or "obs_capture_tick" not in arrays:
        tactile = _missing("recorded_tactile_missing", tactile_source, tactile_basis)
    elif (
        meta.get("episode_schema") != "evolabs.vtla_bench.episode.v0"
        or counts.ndim != 5
        or counts.shape[1:] != (2, 5, 10, 4)
        or counts.dtype != np.uint8
    ):
        tactile = _missing("unsupported_tactile_layout", tactile_source, tactile_basis)
    else:
        ticks = arrays["obs_capture_tick"]
        tactile = _series(
            counts[:, 1].max(axis=(2, 3)),
            ticks / hz,
            ticks.tolist(),
            source=tactile_source,
            time_basis=tactile_basis,
            limit=max_points,
        )
    tactile.update(
        peaks=tactile.pop("values"),
        fingers=FINGERS,
        unit="uint8_counts",
        hand="right",
        layout="episode_v0:left,right,finger,row,column",
    )
    timeline = []
    for event in events:
        if event.get("name") == "model_prediction":
            continue
        tick = event.get("policy_capture_tick")
        if type(tick) is not int or tick < 0:
            tick, basis = event.get("tick"), "recorded_event_tick"
        else:
            basis = "policy_capture_tick"
        timeline.append(
            {
                **event,
                "time_s": tick / hz if type(tick) is int and tick >= 0 else None,
                "time_basis": basis,
                "recorded_tick": event.get("tick"),
            }
        )
    n_obs = len(arrays.get("obs_capture_tick", []))
    packets = arrays.get("act_obs_packet_id")
    unacted = (
        sorted(set(range(n_obs)) - {int(x) for x in packets})
        if packets is not None
        and packets.ndim == 1
        and packets.dtype.kind in "iu"
        and np.all((packets >= 0) & (packets < n_obs))
        else None
    )
    return {
        "schema": SCHEMA,
        "source_run": str(source_run),
        "source_episode": str(episode),
        "source_sha256": hashes,
        "missing_files": missing,
        "physics_hz": hz,
        "time_origin_s": 0,
        "joints": joints,
        "recorded_joints": recorded,
        "mapping": mapping,
        "series": series,
        "tactile": tactile,
        "events": timeline,
        "coverage": {
            "observations": n_obs,
            "actions": len(arrays.get("act_applied_tick", [])),
            "model_predictions": len(predictions),
            "observations_without_actions": unacted,
        },
        "sampling": {
            "max_points_per_series": max_points,
            "interpolation": "none",
            "tail_sample_retained": True,
        },
        "notes": [
            (
                "Each series retains its own recorded time; model input capture, measured state and "
                "actuation ticks are not interchangeable."
            ),
            "An observed tail frame with no action is preserved; it is not an extra control step.",
            "These signals explain recorded execution, not task success or causal attribution.",
        ],
    }
