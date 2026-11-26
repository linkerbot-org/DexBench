"""Independent S1 diagnostic analysis, not the BBT judge or a certified score."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .episode import content_digest, load_episode, validate_episode
from .geometry import quat_to_matrix, sustained, world_to_local

VERSION = "s1-slip-diagnostic-v1"


def motion_metrics(time, object_pose, palm_pose, object_velocity, palm_velocity, palm_angular_velocity,
                   supported, finger_contacts):
    """Use measured rigid-body motion and contacts, never scripted phase labels."""
    dt = float(np.median(np.diff(time)))
    height = object_pose[:, 2] - object_pose[0, 2]
    relative = world_to_local(object_pose[:, :3], palm_pose[:, :3], palm_pose[:, 3:])
    offset_w = object_pose[:, :3] - palm_pose[:, :3]
    relative_velocity = object_velocity - palm_velocity - np.cross(palm_angular_velocity, offset_w)
    airborne = (height >= .008) & ~supported & (finger_contacts >= 2)
    established = np.flatnonzero(sustained(airborne, max(1, round(.05 / dt))))
    result = {"max_lift_m": float(height.max()), "airborne_contact_reached": bool(established.size),
              "slip_reached": False, "recovered_hold_reached": False,
              "max_downward_slip_m": None, "slip_time_s": None, "recovered_hold_end_s": None}
    if not established.size:
        return result
    start = int(established[0])
    up_in_palm = quat_to_matrix(palm_pose[start, 3:])[0].T @ np.array([0., 0., 1.])
    down = -(relative - relative[start]) @ up_in_palm
    # End the opportunity at first sustained loss of support by the hand or return to the table.
    ended = np.flatnonzero(sustained(~airborne[start:], max(1, round(.05 / dt))))
    end = start + int(ended[0]) if ended.size else len(time)
    valid = np.zeros(len(time), bool)
    valid[start:end] = True
    slips = np.flatnonzero(valid & airborne & (down >= .003))
    result["max_downward_slip_m"] = float(max(0., down[start:end].max(initial=0)))
    result["airborne_start_s"] = float(time[start])
    if slips.size:
        slip = int(slips[0])
        result.update(slip_reached=True, slip_time_s=float(time[slip]))
        stable = valid & airborne & (height >= .10) & (np.linalg.norm(relative_velocity, axis=1) < .01)
        stable[:slip + 1] = False
        held = np.flatnonzero(sustained(stable, max(1, round(3. / dt))))
        if held.size:
            result.update(recovered_hold_reached=True, recovered_hold_end_s=float(time[held[0]]))
    return result


def assess(directory):
    record = load_episode(directory)
    errors = validate_episode(record)
    report = {"analysis_version": VERSION, "diagnostic_only": True, "official_eligible": False,
              "source": str(record.path), "source_sha256": content_digest(record.path),
              "validation_errors": errors, "execution_status": record.status,
              "task_success": None, "safety_status": "unverified"}
    if errors or record.n_steps < 2:
        report["evidence_status"] = "insufficient"
        return report
    if record.manifest.get("task_kind") != "s1_can_slip_recovery":
        raise ValueError("s1_task_kind_mismatch")
    truth = record.truth
    target = record.manifest["objects"]["test_can_light"]
    oid, aid = target["body_index"], target["actor_id"]
    palm = record.manifest["palms"]["right"]["body_index"]
    actors = record.meta["actors"]
    supports = [a["actor_id"] for a in actors if a["role"] == "support"]
    finger_forces = np.stack([
        record.contacts.force_by_step(record.dt, [aid], [a["actor_id"] for a in actors
                                                        if a.get("finger_index") == i])
        for i in range(5)], axis=1)
    support = record.contacts.force_by_step(record.dt, [aid], supports)
    time = truth["tick"] * record.dt
    metrics = motion_metrics(time, truth["body_pose"][:, oid], truth["body_pose"][:, palm],
                             truth["body_linear_velocity"][:, oid], truth["body_linear_velocity"][:, palm],
                             truth["body_angular_velocity"][:, palm], support > .2,
                             (finger_forces > .2).sum(axis=1))
    events = [e for e in record.events if e.get("name") == "s1_slip_suspected"]
    capture = record.arrays["obs_capture_tick"]
    reports = []
    for event in events:
        frame = event.get("frame_index")
        if isinstance(frame, int) and 0 <= frame < len(capture):
            reports.append(float(capture[frame] * record.dt))
    report.update(evidence_status="recorded", motion=metrics, detector_times_s=reports,
                  peak_finger_force_n=finger_forces.max(axis=0).tolist(),
                  peak_hand_force_n=float(finger_forces.sum(axis=1).max()),
                  counts_peak=int(record.arrays["obs_tactile_counts"].max()),
                  limitations=["Motion recovery does not certify safe force, placement or sensor realism.",
                               "No BBT S/P/G score; task_success stays unset during demo development.",
                               "Detector events are policy claims; slip and stable hold are recomputed from physics."])
    if np.any(truth["contact_overflow"]) or not np.all(truth["physics_health"]):
        report["evidence_status"] = "invalid_physics"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = assess(args.episode)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
