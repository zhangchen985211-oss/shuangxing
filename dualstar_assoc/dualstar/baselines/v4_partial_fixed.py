"""Gate A only: partial association on two original exposures at a synthetic pose.

No image reader, truth, pose estimation or v4 training admission is invoked.
The inputs are in-memory original synthetic observations, not interpolated rays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from dualstar.geometry.essential import (
    quaternion_from_rotation, rotation_from_quaternion, skew, tangent_basis, unit_vector,
)
from dualstar.geometry.objective_v2 import (
    BASIS_ATOL, CovariantPairs, CovariantRays, objective_v2, validated_covariance,
)
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_candidate import CENTER_S, DURATION_S, SYNC_TOLERANCE_S, TARGET_TOLERANCE_S
from dualstar.io.v4_reader import ExposurePair
from dualstar.search.partial_assignment import Edge, PartialAssignment, solve_partial_assignment


@dataclass(frozen=True, eq=False)
class OriginalRay:
    frame: int
    time_s: float
    bearing: ArrayLike
    covariance: ArrayLike  # In dualstar.geometry.essential.tangent_basis.


@dataclass(frozen=True)
class TrackIssue:
    frame: int | None
    reason: str


@dataclass(frozen=True)
class EdgeIssue:
    reason: str
    epochs: tuple[int, ...] = ()  # Zero-based positions in the exposure pairs.


@dataclass(frozen=True)
class FixedPoseGraph:
    exposures: tuple[ExposurePair, ExposurePair]
    ids_a: tuple[int, ...]
    ids_b: tuple[int, ...]
    costs: Mapping[Edge, float]
    rejected_a: Mapping[int, tuple[TrackIssue, ...]]
    rejected_b: Mapping[int, tuple[TrackIssue, ...]]
    rejected_edges: Mapping[Edge, EdgeIssue]

    def solve(self, penalties_a: Mapping[int, float], penalties_b: Mapping[int, float], *,
              require_full: bool = False) -> PartialAssignment:
        if penalties_a.keys() != set(self.ids_a) or penalties_b.keys() != set(self.ids_b):
            raise ValueError("Supply exactly one penalty per complete track, including isolated tracks")
        return solve_partial_assignment(self.costs, penalties_a, penalties_b, require_full=require_full)


def _validate_exposures(exposures: tuple[ExposurePair, ...]) -> None:
    half = DURATION_S / 2
    if len(exposures) != 2 or tuple(p.target_s for p in exposures) != (CENTER_S - half, CENTER_S + half):
        raise ValueError("Expected the two original v4 window slots")
    for side in ("a", "b"):
        frames = [getattr(p, f"frame_{side}") for p in exposures]
        times = [getattr(p, f"time_{side}_s") for p in exposures]
        if (any(type(f) is not int or f < 0 for f in frames) or frames[0] >= frames[1]
                or not all(map(math.isfinite, times)) or times[0] >= times[1]
                or any(abs(time - p.target_s) > TARGET_TOLERANCE_S for time, p in zip(times, exposures))):
            raise ValueError("Expected distinct original frames in time order at both slots")
    if any(abs(p.time_a_s - p.time_b_s) > SYNC_TOLERANCE_S for p in exposures):
        raise ValueError("Original exposure pair is not synchronized")


def _complete_tracks(tracks: Mapping[int, Sequence[OriginalRay]], exposures: tuple[ExposurePair, ...], side: str):
    if any(type(i) is not int or i < 0 for i in tracks):
        raise ValueError("Track IDs must be nonnegative integers")
    slots = {getattr(p, f"frame_{side}"): getattr(p, f"time_{side}_s") for p in exposures}
    complete, rejected = {}, {}
    for track_id in sorted(tracks):
        by_frame, issues = {}, []
        for ray in tracks[track_id]:
            if type(ray.frame) is not int or ray.frame < 0:
                issues.append(TrackIssue(None, "INVALID_FRAME"))
                continue
            by_frame.setdefault(ray.frame, []).append(ray)
        issues.extend(TrackIssue(f, "UNSELECTED_FRAME") for f in sorted(by_frame.keys() - slots.keys()))
        bearings, covariances = [], []
        for frame, time_s in slots.items():
            rows = by_frame.get(frame, ())
            if len(rows) != 1:
                issues.append(TrackIssue(frame, "DUPLICATE_OBSERVATION" if rows else "MISSING_OBSERVATION"))
                continue
            ray = rows[0]
            if ray.time_s != time_s:
                issues.append(TrackIssue(frame, "EXPOSURE_TIME_MISMATCH"))
                continue
            try:
                if np.iscomplexobj(ray.bearing):
                    raise ValueError("Invalid bearing")
                bearing = np.asarray(ray.bearing, dtype=float)
                if bearing.shape != (3,) or not math.isclose(math.hypot(*bearing), 1., abs_tol=BASIS_ATOL, rel_tol=0):
                    raise ValueError("Invalid bearing")
            except (TypeError, ValueError, OverflowError):
                issues.append(TrackIssue(frame, "INVALID_BEARING"))
                continue
            try:
                if np.iscomplexobj(ray.covariance):
                    raise ValueError("Invalid covariance")
                cov = np.asarray(ray.covariance, dtype=float)
                with np.errstate(over="raise", invalid="raise"):
                    validated_covariance(cov, (2, 2))
            except (TypeError, ValueError, OverflowError, FloatingPointError):
                issues.append(TrackIssue(frame, "INVALID_COVARIANCE"))
                continue
            bearings.append(bearing)
            covariances.append(cov)
        if issues:
            rejected[track_id] = tuple(issues)
        else:
            complete[track_id] = CovariantRays(bearings, tangent_basis(bearings), covariances)
    return complete, rejected


def build_fixed_pose_graph(exposures: Sequence[ExposurePair], tracks_a: Mapping[int, Sequence[OriginalRay]],
                           tracks_b: Mapping[int, Sequence[OriginalRay]], rotation: ArrayLike,
                           translation: ArrayLike) -> FixedPoseGraph:
    """Keep all complete tracks and forbid any edge failing either epoch's depth check.

    Only rows for the selected original frames are valid input to this adapter.
    Rejected tracks are audited separately; their incident edges are never scored.
    """
    exposures = tuple(exposures)
    _validate_exposures(exposures)
    # Use exactly the same rotation and oriented unit translation for the
    # objective and the existing two-ray depth check (X_B = R X_A + t).
    if np.iscomplexobj(rotation) or np.iscomplexobj(translation):
        raise ValueError("Expected a real synthetic pose")
    R = rotation_from_quaternion(quaternion_from_rotation(rotation))
    t = np.asarray(translation, dtype=float)
    if t.shape != (3,):
        raise ValueError("Expected a translation vector of shape (3,)")
    with np.errstate(over="ignore", under="ignore"):
        t = unit_vector(t)
    if not math.isclose(math.hypot(*t), 1., abs_tol=BASIS_ATOL, rel_tol=0):
        raise ValueError("Could not normalize translation to a unit direction")
    E = skew(t) @ R

    complete_a, rejected_a = _complete_tracks(tracks_a, exposures, "a")
    complete_b, rejected_b = _complete_tracks(tracks_b, exposures, "b")
    costs, rejected_edges = {}, {}
    for a, rays_a in complete_a.items():
        for b, rays_b in complete_b.items():
            observations = CovariantPairs(rays_a, rays_b, (0,))
            positive, depth_a, depth_b, info = check_positive_depth(R, t, observations)
            if not positive:
                margin = info["depth_margin"]
                valid = np.isfinite(depth_a) & np.isfinite(depth_b) & (depth_a > margin) & (depth_b > margin)
                rejected_edges[a, b] = EdgeIssue("NONPOSITIVE_OR_UNSTABLE_DEPTH", tuple(np.flatnonzero(~valid).tolist()))
                continue
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    value = objective_v2(E, observations)
                if not (math.isfinite(value.J) and np.isfinite(value.variances).all()):
                    raise FloatingPointError("Non-finite edge objective")
            except FloatingPointError:
                rejected_edges[a, b] = EdgeIssue("INVALID_OBJECTIVE")
                continue
            costs[a, b] = value.J  # Exactly K=2; no q normalization or complete-model threshold.
    return FixedPoseGraph(exposures, tuple(complete_a), tuple(complete_b), MappingProxyType(costs),
                          MappingProxyType(rejected_a), MappingProxyType(rejected_b), MappingProxyType(rejected_edges))
