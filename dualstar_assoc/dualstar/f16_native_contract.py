"""First-epoch v3 projection and versioned F16 development contracts.

This module defines the native method identity and the first-epoch input
projection. It does not run a pose search, propose numerical evidence, or
admit the method as a formal reference by itself.
"""

from dataclasses import dataclass, replace
from math import pi
from pathlib import Path
import re

from dualstar.io.v3_reader import read_scene
from dualstar.utils import canonical_hash


REFERENCE_METHOD_ID = "F16-native-epoch"
METHOD_ID = "f16-inspired-native-epoch-integration-v1"
NATIVE_METHOD_ID = "f16-native-epoch-separator-prototype-v1"
SCHEMA = "f16-native-epoch-integration-contract-v1"
NATIVE_SCHEMA = "f16-native-epoch-evidence-v1"
ROTATION_PROBE_DEPTH = 6
ROTATION_MAX_DEPTH = 12


@dataclass(frozen=True)
class NativeEpochPolicy:
    lambda_ang: int
    split_budget: int
    pose_budget: int
    cell_budget: int
    wall_seconds: int
    replay_reserve_seconds: int

    def __post_init__(self):
        if any(type(value) is not int for value in vars(self).values()):
            raise ValueError("Native F16 policy values must be integers")
        if self.lambda_ang not in (1, 2, 3, 4, 6):
            raise ValueError("lambda_ang must use the registered development grid")
        if not 0 <= self.split_budget <= 24:
            raise ValueError("split_budget is outside the integration prototype range")
        if not 0 <= self.pose_budget <= 64:
            raise ValueError("pose_budget is outside the integration prototype range")
        if not 0 <= self.cell_budget <= 240:
            raise ValueError("cell_budget is outside the integration prototype range")
        if not 0 < self.replay_reserve_seconds < self.wall_seconds == 60:
            raise ValueError("Native F16 uses one 60-second shared deadline")


@dataclass(frozen=True)
class NativeEpochCase:
    scene_id: str
    input_sha256: str
    bearing_a: tuple
    bearing_b: tuple
    ids_a: tuple[int, ...]
    ids_b: tuple[int, ...]
    source_epochs: tuple[int, ...]
    sigma_rad: float
    normalized_rows: int
    policy: NativeEpochPolicy

    @property
    def epsilon_rad(self):
        return self.policy.lambda_ang * self.sigma_rad

    @property
    def epochs(self):
        return self.source_epochs[:1]

    @property
    def mode(self):
        return "first_epoch"

    @property
    def shape(self):
        return len(self.ids_a), len(self.ids_b)

    def opaque_pairs(self, pairs):
        return [[self.ids_a[i], self.ids_b[j]] for i, j in pairs]

    def contract(self):
        return {
            "schema": SCHEMA,
            "method": METHOD_ID,
            "reference_target": REFERENCE_METHOD_ID,
            "formal_reference_admitted": False,
            "scene_id": self.scene_id,
            "input_sha256": self.input_sha256,
            "normalized_bearing_sha256": canonical_hash([self.bearing_a, self.bearing_b]),
            "reader_normalization_adjustments": self.normalized_rows,
            "ids_a": list(self.ids_a),
            "ids_b": list(self.ids_b),
            "source_epochs": list(self.source_epochs),
            "epochs_used": list(self.epochs),
            "sigma_rad": self.sigma_rad,
            "epsilon_rad": self.epsilon_rad,
            "policy": vars(self.policy).copy(),
            "objective": "maximum_cardinality_one_to_one_partial_matching",
            "edge_semantics": "one_shared_pose_and_one_local_point_per_edge_and_epoch",
            "identity_semantics": "competition_required_for_full_bijection",
            "tracklet_adaptation": False,
        }

    def native_contract(self):
        if (self.epochs != (0,) or any(not 1 <= n <= 8 for n in self.shape)
                or not isinstance(self.policy, NativeEpochPolicy)
                or not 0 < self.epsilon_rad < pi / 2):
            raise ValueError("The native prototype requires epoch 0 and 1..8 rays per camera")
        return {
            **self.contract(),
            "schema": NATIVE_SCHEMA,
            "method": NATIVE_METHOD_ID,
            "search_schedule": "nested_rotation_then_sphere; upper/depth/stable-id; competition_after_full_witness",
            "rotation_probe_depth": ROTATION_PROBE_DEPTH,
            "rotation_max_depth": ROTATION_MAX_DEPTH,
            "combined_probe_budget": min(self.policy.pose_budget, self.policy.cell_budget),
            "cell_bound": "independently_checked_support_separator_sufficient_only",
            "evidence": "ordered_split_and_probe_events_replayed_from_the_root_cover",
        }


def bearing_tuple(array):
    return tuple(tuple(tuple(ray) for ray in epoch) for epoch in array.tolist())


def load_native_epoch_case(path: Path, scene_id: str, policy: NativeEpochPolicy):
    """Validate the source v3 case and only hand first-epoch arrays to search."""
    if type(scene_id) is not str or re.fullmatch(r"[0-9a-f]{16}", scene_id) is None:
        raise ValueError("Unexpected opaque F16 scene ID")
    if not isinstance(policy, NativeEpochPolicy):
        raise TypeError("Expected a NativeEpochPolicy")
    batch = read_scene(path, scene_id=scene_id)
    batch.require_core()
    projected = replace(batch, **{field: getattr(batch, field)[:1].copy() for field in (
        "epochs", "times_a_s", "times_b_s", "bearing_a", "bearing_b",
        "valid_a", "valid_b", "sigma_a_rad", "sigma_b_rad",
    )})
    case = NativeEpochCase(
        scene_id=scene_id,
        input_sha256=batch.input_hash,
        bearing_a=bearing_tuple(projected.bearing_a),
        bearing_b=bearing_tuple(projected.bearing_b),
        ids_a=tuple(map(int, batch.tracklet_ids_a)),
        ids_b=tuple(map(int, batch.tracklet_ids_b)),
        source_epochs=tuple(map(int, batch.epochs)),
        sigma_rad=float(batch.sigma_a_rad[0, 0]),
        normalized_rows=batch.normalization_adjustments,
        policy=policy,
    )
    if not 0 < case.epsilon_rad < pi / 2:
        raise ValueError("Public sigma and lambda imply an unsupported angular threshold")
    return case, projected

