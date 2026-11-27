"""Versioned embodiment contracts: joint order, per-hand tactile shape and reduced-DOF projection."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

SCHEMA = "evolabs.vtla.embodiment.v1"
FINGERS = 5
#: 未声明合同的旧登记：13 维、只有右手 O6 触觉（拇指到小指 5 指，每指 10×4 counts）。
LEGACY_TACTILE_SHAPE = (FINGERS, 10, 4)
#: 本机线上 npz 只有右手一路时沿用 v1 的 ``tactile`` 键，多路为 ``tactile_<侧>``。
LEGACY_SIDES = ("right",)
LEGACY_DIMS = 13
ROOT = Path(__file__).with_name("contracts")


@dataclass(frozen=True)
class Embodiment:
    """``id`` 为 None 是未声明合同的旧登记：只约束 13 个不重复关节名，触觉只有右手 O6。

    ``joint_names`` 是策略看到的状态与动作；带 ``projection`` 的降维合同（如 L20-6）在执行前
    由 :meth:`expand` 把主动关节展开成整手关节，从动关节按固定比例跟随，其余固定。
    """

    id: str | None
    joint_names: tuple[str, ...]
    tactile_sides: tuple[str, ...]
    tactile_shapes: dict = field(default_factory=lambda: {"right": LEGACY_TACTILE_SHAPE})
    projection: dict = field(default_factory=dict)

    @property
    def dims(self):
        return len(self.joint_names)

    def expand(self, positions):
        """策略动作 → 执行关节表 ``(names, values)``；无降维时原样返回。"""
        positions = np.asarray(positions, dtype=float)
        if positions.shape != (self.dims,) or not np.isfinite(positions).all():
            raise ValueError("embodiment_action_invalid")
        names, values = list(self.joint_names), list(positions)
        leader = dict(zip(self.joint_names, positions, strict=True))
        for side in self.tactile_sides:
            rule = self.projection.get(side, {})
            for name, coupling in rule.get("coupled", {}).items():
                names.append(name)
                values.append(coupling["ratio"] * leader[coupling["leader"]])
            for name, value in rule.get("fixed", {}).items():
                names.append(name)
                values.append(value)
        return tuple(names), np.asarray(values, dtype=float)


def tactile_key(side, sides):
    return "tactile" if tuple(sides) == LEGACY_SIDES else "tactile_" + side


def _names(values):
    return (isinstance(values, list) and bool(values) and len(set(values)) == len(values)
            and all(isinstance(name, str) and name for name in values))


def _projection(rule, side, names):
    """从动 / 固定关节必须属于这一侧、不在策略关节里；从动的主动关节必须在策略关节里。"""
    prefix = "lh_" if side == "left" else "rh_"
    coupled, fixed = rule.get("coupled", {}), rule.get("fixed", {})
    if (set(rule) - {"coupled", "fixed"} or not isinstance(coupled, dict) or not isinstance(fixed, dict)
            or set(coupled) & set(fixed) or (set(coupled) | set(fixed)) & set(names)
            or not all(name.startswith(prefix) for name in (*coupled, *fixed))):
        return False
    for value in coupled.values():
        if not isinstance(value, dict) or set(value) != {"leader", "ratio"}:
            return False
        ratio = value["ratio"]
        if (not isinstance(value["leader"], str) or value["leader"] not in names
                or not value["leader"].startswith(prefix) or type(ratio) not in (int, float)
                or not math.isfinite(ratio) or ratio <= 0):
            return False
    return all(type(value) in (int, float) and math.isfinite(value) for value in fixed.values())


@cache
def load(contract_id):
    if not isinstance(contract_id, str) or not re.fullmatch(r"[a-z0-9_]+\.v[0-9]+", contract_id):
        raise ValueError("embodiment_unknown")
    path = ROOT / (contract_id + ".json")
    if not path.is_file():
        raise ValueError("embodiment_unknown")
    doc = json.loads(path.read_text(encoding="utf-8"))
    names, sides, hands = doc.get("joint_names"), doc.get("tactile_sides"), doc.get("hands")
    valid = (doc.get("schema") == SCHEMA and doc.get("id") == contract_id
             and doc.get("control_hz") == 30 and isinstance(doc.get("workcell"), str)
             and doc.get("action_semantics") == "absolute_joint_position_rad"
             and _names(names) and _names(sides) and not set(sides) - {"left", "right"}
             and len(doc.get("tactile_fingers", [])) == FINGERS
             and isinstance(hands, dict) and list(hands) == sides)
    shapes, projection = {}, {}
    for side in sides if valid else ():
        hand = hands[side]
        grid = hand.get("tactile_grid") if isinstance(hand, dict) else None
        if (not isinstance(hand, dict) or set(hand) - {"model", "tactile_grid", "projection"}
                or not isinstance(hand.get("model"), str) or not isinstance(grid, list) or len(grid) != 2
                or not all(type(n) is int and n > 0 for n in grid)
                or "projection" in hand and not _projection(hand["projection"], side, names)):
            valid = False
            break
        shapes[side] = (FINGERS, *grid)
        if "projection" in hand:
            projection[side] = hand["projection"]
    if not valid:
        raise ValueError("embodiment_contract_invalid")
    return Embodiment(contract_id, tuple(names), tuple(sides), shapes, projection)


def resolve(metadata):
    """登记 metadata 声明了 ``embodiment`` 时，关节顺序与触觉侧必须逐项等于合同。

    顺序不能由模型方自定；未声明的旧登记只约束 13 个不重复关节名。
    """
    if "embodiment" not in metadata:
        names = metadata.get("joint_names", [])
        if (not isinstance(names, list) or len(names) != LEGACY_DIMS
                or len(set(names)) != LEGACY_DIMS
                or not all(isinstance(name, str) and name for name in names)):
            raise ValueError("remote_joint_contract_invalid")
        if "tactile_sides" in metadata:
            raise ValueError("remote_embodiment_required")
        return Embodiment(None, tuple(names), LEGACY_SIDES)
    try:
        contract = load(metadata["embodiment"])
    except ValueError as error:
        if str(error) != "embodiment_unknown":
            raise
        raise ValueError("remote_embodiment_unknown") from None
    if (metadata.get("joint_names") != list(contract.joint_names)
            or metadata.get("tactile_sides") != list(contract.tactile_sides)):
        raise ValueError("remote_embodiment_mismatch")
    return contract
