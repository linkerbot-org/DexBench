"""Derived rigid-body and contact evidence; never use policy success/phase claims."""

from __future__ import annotations

import math

import numpy as np

from ..geometry import quat_to_matrix, sustained, world_to_local

SCHEMA = "evolabs.vtla_bench.scene_evidence.v1"


class MissingEvidence(ValueError):
    pass


def vector(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise MissingEvidence(f"invalid:{name}")
    return array


def axis(value, name):
    a = vector(value, (3,), name)
    if not np.isclose(np.linalg.norm(a), 1.0, atol=1e-5):
        raise MissingEvidence(f"nonunit:{name}")
    return a


def angles(rotation):
    return np.degrees(np.arccos(np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


class Evidence:
    def __init__(self, record, spec):
        self.r, self.spec = record, spec
        self.n, self.dt = record.n_steps, record.dt
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise MissingEvidence("invalid:physics_dt")
        self.time = (record.truth["tick"] - record.truth["tick"][0]) * self.dt
        self.m = record.manifest.get("evaluation", {})
        if self.m.get("schema") != SCHEMA:
            raise MissingEvidence("missing:scene_manifest.evaluation.v1")
        if self.m.get("task_id") != spec.task_id or record.meta.get("task_id") != spec.task_id:
            raise MissingEvidence("task_identity_mismatch")
        if self.m.get("contact_coverage") != "all_pairs":
            raise MissingEvidence("missing:complete_contact_coverage")
        self.roles = self.m.get("roles", {})
        self._body_roles = {}
        self.known = {a["actor_id"] for a in record.actor_table()}
        self.series = {}
        self.checks = []
        self.metrics = {}
        self.missing = []
        self.violations = []
        self.cursor = 0
        self.chain = True
        for key in (
            "body_pose",
            "body_linear_velocity",
            "body_angular_velocity",
            "contact_normal_impulse_ns",
            "contact_separation_m",
        ):
            if not np.isfinite(record.truth[key]).all():
                raise MissingEvidence(f"nonfinite:{key}")
        poses = record.truth["body_pose"]
        if not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1.0, atol=0.01):
            raise MissingEvidence("invalid:body_quaternion")

    def ids(self, values, label):
        if not isinstance(values, list) or not values or any(type(v) is not int for v in values):
            raise MissingEvidence(f"missing:actor_ids:{label}")
        if len(set(values)) != len(values) or not set(values) <= self.known:
            raise MissingEvidence(f"invalid:actor_ids:{label}")
        return values

    def role(self, name):
        role = self.roles.get(name, {})
        i = role.get("body_index")
        if type(i) is not int or not 0 <= i < self.r.truth["body_pose"].shape[1]:
            raise MissingEvidence(f"missing:role:{name}")
        previous = self._body_roles.get(i)
        if previous is not None and previous != name:
            raise MissingEvidence(f"aliased_body_roles:{previous}:{name}")
        self._body_roles[i] = name
        return role

    def pose(self, name):
        return self.r.body_pose(self.role(name)["body_index"])

    def force(self, name, actors):
        target = self.ids(self.role(name).get("actor_ids"), name)
        if set(target) & set(actors):
            raise MissingEvidence(f"overlapping_contact_roles:{name}")
        return self.r.contacts.force_by_step(self.dt, target, actors)

    def hand_actors(self, hand):
        actors = self.m.get("hands", {}).get(hand, {})
        ids = self.ids(actors.get("actor_ids"), hand)
        table = {a["actor_id"]: a for a in self.r.actor_table()}
        if any(table[i].get("hand_uid") != hand for i in ids):
            raise MissingEvidence(f"invalid:hand_identity:{hand}")
        return ids

    def hand_force(self, hand, target="target"):
        return self.force(target, self.hand_actors(hand))

    def contact(self, hand, target="target"):
        return self.hand_force(hand, target) > self.spec.common["contact_n"]

    def support(self):
        return (
            self.force("target", self.ids(self.m.get("support_actor_ids"), "supports"))
            > self.spec.common["contact_n"]
        )

    def stable(self, name="target"):
        i = self.role(name)["body_index"]
        return (self.r.body_linear_speed(i) <= self.spec.common["stable_speed_mps"]) & (
            self.r.body_angular_speed(i) <= self.spec.common["stable_angular_speed_rps"]
        )

    def relative(self, hand):
        palm, obj = self.pose("palm_" + hand), self.pose("target")
        return world_to_local(obj[:, :3], palm[:, :3], palm[:, 3:])

    def relative_speed(self, hand):
        i, j = self.role("target")["body_index"], self.role("palm_" + hand)["body_index"]
        offset = self.pose("target")[:, :3] - self.pose("palm_" + hand)[:, :3]
        t = self.r.truth
        velocity = (
            t["body_linear_velocity"][:, i]
            - t["body_linear_velocity"][:, j]
            - np.cross(t["body_angular_velocity"][:, j], offset)
        )
        return np.linalg.norm(velocity, axis=1)

    def pad_contacts(self, hand, target="target"):
        """每个不同指腹（同一手指的多个碰撞体合并）对目标的接触掩码。"""
        groups = {}
        ids = self.hand_actors(hand)
        for actor in self.r.actor_table():
            if actor["actor_id"] in ids and actor.get("role") == "pad":
                finger = actor.get("finger_index", actor.get("pad_uid"))
                if finger is not None:
                    groups.setdefault(finger, []).append(actor["actor_id"])
        return {
            finger: self.force(target, pad_ids) > self.spec.common["contact_n"]
            for finger, pad_ids in groups.items()
        }

    def pad_count(self, hand, target="target"):
        return sum(self.pad_contacts(hand, target).values(), np.zeros(self.n, int))

    def held(self, hand):
        return (
            (self.pad_count(hand) >= self.spec.common["min_contact_pads"])
            & ~self.support()
            & (self.relative_speed(hand) <= self.spec.common["stable_speed_mps"])
        )

    def number(self, data, key):
        value = data.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise MissingEvidence(f"invalid:{key}")
        return float(value)

    def add_series(self, name, values, unit):
        values = vector(values, (self.n,), name)
        self.series[name] = {"unit": unit, "values": values}
        return values

    def stage(self, name, mask, duration=0.0, *, required=True):
        valid = np.asarray(mask, dtype=bool).copy()
        valid[: self.cursor] = False
        valid &= self.time <= self.spec.data["timeout_s"]
        matches = np.flatnonzero(sustained(valid, math.ceil(duration / self.dt - 1e-9)))
        reached = bool(matches.size) and self.chain
        index = int(matches[0]) if reached else None
        status = "passed" if reached else ("failed" if self.chain else "blocked")
        self.checks.append(
            {
                "name": name,
                "status": status,
                "required": required,
                "evidence_index": index,
                "time_s": float(self.time[index]) if reached else None,
            }
        )
        if reached:
            self.cursor = index
        elif required:
            self.chain = False
        return index

    def require_tactile(self):
        available = self.r.meta.get("runtime", {}).get("tactile_hand_available", [])
        counts = self.r.arrays["obs_tactile_counts"]
        capture = self.r.arrays["obs_capture_tick"]
        # Episodes without runtime.tactile_hand_model are O6 (10x4 per finger). Other hands must
        # declare a known sensor grid; arbitrary shapes would hide missing fingers or resized counts.
        model = self.r.meta.get("runtime", {}).get("tactile_hand_model", "o6")
        grid = {"o6": (10, 4), "l20": (12, 6), "l25": (12, 6)}.get(model)
        if grid is None:
            self.missing.append("invalid:tactile_hand_model")
        elif counts.shape != (len(capture), 2, 5, *grid) or not len(capture):
            self.missing.append(f"missing:dual_slot_{model}_tactile_stream")
        if not len(self.r.arrays["act_applied_tick"]):
            self.missing.append("missing:executed_actions")
        runtime = self.r.meta["runtime"]
        if runtime.get("controller_kind") == "model" and (
            not isinstance(runtime.get("controller_id"), str)
            or not runtime["controller_id"].strip()
        ):
            self.missing.append("missing:model_controller_identity")
        period = runtime.get("obs_period_ticks")
        decimation = runtime.get("control_decimation")
        if type(period) is not int or period <= 0 or np.any(np.diff(capture) != period):
            self.missing.append("incomplete:observation_cadence")
        applied = self.r.arrays["act_applied_tick"]
        if type(decimation) is not int or decimation <= 0 or np.any(np.diff(applied) != decimation):
            self.missing.append("incomplete:action_cadence")
        if np.any(self.r.arrays["obs_delivered_tick"] < capture):
            self.missing.append("invalid:observation_delivery_time")
        if self.dt > self.spec.common["contact_hold_s"] / 3 + 1e-9:
            self.missing.append("underresolved:physical_contact_timing")
        for hand in self.spec.data["hands"]:
            if hand not in available:
                self.missing.append(f"missing:sampled_tactile:{hand}")

    def target_region(self):
        region = self.m.get("target_region", {})
        vertices = np.asarray(self.m.get("target_vertices_local_m", []), dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1:] != (3,)
            or len(vertices) < 4
            or not np.isfinite(vertices).all()
        ):
            raise MissingEvidence("missing:target_vertices_local_m")
        if np.any(np.ptp(vertices, axis=0) <= 0):
            raise MissingEvidence("degenerate:target_vertices_local_m")
        bounds = vector(region.get("bounds_local_m"), (2, 3), "target_region.bounds")
        if np.any(bounds[0] >= bounds[1]):
            raise MissingEvidence("invalid:target_region.bounds")
        if "body_role" in region:
            rp = self.pose(region["body_role"])
        else:
            pose = vector(region.get("pose_w"), (7,), "target_region.pose_w")
            if not np.isclose(np.linalg.norm(pose[3:]), 1.0):
                raise MissingEvidence("invalid:target_region.quaternion")
            rp = np.broadcast_to(pose, (self.n, 7))
        obj = self.pose("target")
        world = np.einsum("nij,vj->nvi", quat_to_matrix(obj[:, 3:]), vertices) + obj[:, None, :3]
        local = np.einsum("nji,nvj->nvi", quat_to_matrix(rp[:, 3:]), world - rp[:, None, :3])
        inside = ((local >= bounds[0]) & (local <= bounds[1])).all(axis=(1, 2))
        ids = self.ids(region.get("support_actor_ids"), "target_region")
        supported = self.force("target", ids) > self.spec.common["contact_n"]
        released = ~np.logical_or.reduce([self.contact(h) for h in self.spec.data["hands"]])
        return inside & supported & released & self.stable()

    def violation(self, name, mask):
        indices = np.flatnonzero(mask)
        if indices.size:
            i = int(indices[0])
            self.violations.append(
                {"name": name, "evidence_index": i, "time_s": float(self.time[i])}
            )

    def external_support_during(self, start, end):
        if start is None or end is None:
            return
        mask = self.support()
        mask[:start] = False
        mask[end + 1 :] = False
        self.violation(
            "external_support_during_manipulation", sustained(mask, math.ceil(0.05 / self.dt))
        )
