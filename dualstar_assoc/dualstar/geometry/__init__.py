"""Geometry shared by numerical baselines; no truth-data dependencies."""

from .essential import (
    decompose_essential,
    essential_from_pose,
    essential_from_quaternion,
    quaternion_from_rotation,
    rotation_from_quaternion,
    tangent_basis,
)
from .objective import OBJECTIVE_VERSION, evaluate_objective, observations_for_mapping

__all__ = [
    "OBJECTIVE_VERSION", "decompose_essential", "essential_from_pose",
    "essential_from_quaternion", "evaluate_objective", "observations_for_mapping",
    "quaternion_from_rotation", "rotation_from_quaternion", "tangent_basis",
]
