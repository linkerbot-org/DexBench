"""Pure-NumPy dual-arm 7-DoF FK/IK chains for ar508_l20_bimanual.v1.

Reuses ArmKinematics and the shared ROKAE AR5-08 trunk/arm chains from
baselines/rua/kinematics.py, replacing only the fixed wrist flange offset
for LinkerHand L20 (z = 0.096 m vs O6 z = 0.1185 m).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [
    *(Path(p) for p in [os.environ.get("VTLA_RUA_SRC", "").strip()] if p),
    _HERE.parents[1] / "rua" if len(_HERE.parents) >= 2 else _HERE.parent / "rua",
    _HERE.parent / "rua",
    Path("/app/rua"),
]
for _cand in _CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from kinematics import (
    ArmKinematics,
    ArmSide,
    JointSpec,
    LEFT_ARM_CHAIN,
    LEFT_ARM_SLICE,
    PALM_DOWN_ROT,
    RIGHT_ARM_CHAIN,
    RIGHT_ARM_SLICE,
    WORKSPACE_BOUNDS_M,
)

# Public L20 wrist flange offset: z=0.096 m, yaw=+pi/2 (left) / -pi/2 (right)
L20_LEFT_ARM_CHAIN: tuple[JointSpec, ...] = LEFT_ARM_CHAIN[:-1] + (
    JointSpec("left_link7_to_l20", "fixed", (0.0, 0.0, 0.096), (0.0, 0.0, 1.57079627)),
)
L20_RIGHT_ARM_CHAIN: tuple[JointSpec, ...] = RIGHT_ARM_CHAIN[:-1] + (
    JointSpec("right_link7_to_l20", "fixed", (0.0, 0.0, 0.096), (0.0, 0.0, -1.57079627)),
)


class DualArmL20Kinematics:
    """Dual-arm ar508_l20_bimanual.v1 kinematics helper."""

    def __init__(self) -> None:
        self.left = ArmKinematics(L20_LEFT_ARM_CHAIN)
        self.right = ArmKinematics(L20_RIGHT_ARM_CHAIN)

    def arm(self, side: ArmSide) -> ArmKinematics:
        return self.left if side == "left" else self.right

    def fk(self, side: ArmSide, q46_or_q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(q46_or_q7, dtype=np.float64)
        if arr.size == 46:
            q7 = arr[LEFT_ARM_SLICE] if side == "left" else arr[RIGHT_ARM_SLICE]
        else:
            q7 = arr[:7]
        return self.arm(side).fk(q7)


__all__ = [
    "ArmKinematics",
    "ArmSide",
    "DualArmL20Kinematics",
    "JointSpec",
    "L20_LEFT_ARM_CHAIN",
    "L20_RIGHT_ARM_CHAIN",
    "PALM_DOWN_ROT",
    "WORKSPACE_BOUNDS_M",
]
