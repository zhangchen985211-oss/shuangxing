"""Numerical feasible-witness primitive for a supplied pose.

Triangulated points provide sufficient angular feasibility witnesses, not a
complete edge-feasibility test. Maximum matching over those witnessed edges
is a numerical cardinality lower bound. No pose search or upper bound exists
in this primitive; it cannot implement the original F16 method by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from dualstar.schema import TrackletBatch


METHOD_ID = "f16-inspired-fixed-pose-witness-v1"


@dataclass(frozen=True)
class F16Result:
    method: str
    state: str
    predicted_mapping: list[list[int]]
    cardinality: int
    witnessed_edges_columns: list[list[int]]
    epsilon_rad: float
    scope: str
    reason_codes: list[str]
    confirmation_policy: str = "candidate_only"
    cardinality_is_lower_bound: bool = True
    cardinality_upper_bound: int | None = None
    edge_witnesses: list[dict] | None = None


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= np.finfo(float).tiny:
        return float("inf")
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def _edge_witness(rotation: np.ndarray, translation: np.ndarray, ua: np.ndarray, ub: np.ndarray, epsilon: float) -> dict | None:
    matrix = np.column_stack([rotation @ ua, -ub])
    depths, _, rank, _ = np.linalg.lstsq(matrix, -translation, rcond=None)
    if rank < 2 or not np.all(np.isfinite(depths)) or np.any(depths <= 1e-9):
        return None
    first = depths[0] * ua
    second = rotation.T @ (depths[1] * ub - translation)
    # Each candidate is a single local 3D point for this edge and epoch.
    for x in ((first+second)*0.5, first, second):
        y = rotation @ x + translation
        if np.linalg.norm(x) <= 1e-12 or np.linalg.norm(y) <= 1e-12:
            continue
        angle_a, angle_b = _angle(ua, x), _angle(ub, y)
        if angle_a <= epsilon and angle_b <= epsilon:
            return {"X_A": x.tolist(), "angle_A_rad": angle_a, "angle_B_rad": angle_b}
    return None


def _matching(edges: np.ndarray) -> tuple[int, tuple[int, ...]]:
    n_a, n_b = edges.shape
    weight = np.where(edges, 1., 0.)
    rows, cols = linear_sum_assignment(-weight)
    mapping = [-1] * n_a
    for row, col in zip(rows, cols):
        if edges[row, col]:
            mapping[int(row)] = int(col)
    return sum(col >= 0 for col in mapping), tuple(mapping)


def score_fixed_pose(
    batch: TrackletBatch, rotation: np.ndarray, translation: np.ndarray, *,
    lambda_ang: float = 3.0, mode: Literal["first_epoch_witness", "all_epoch_witness"] = "all_epoch_witness",
) -> F16Result:
    """Find sufficient edge witnesses; missing witnesses do not prove infeasibility."""
    if mode not in {"first_epoch_witness", "all_epoch_witness"}:
        raise ValueError("mode must be first_epoch_witness or all_epoch_witness")
    if not np.isfinite(lambda_ang) or lambda_ang <= 0:
        raise ValueError("lambda_ang must be finite and positive")
    rotation, translation = np.asarray(rotation,dtype=float), np.asarray(translation,dtype=float)
    if rotation.shape != (3, 3) or translation.shape != (3,) or not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise ValueError("A finite R and t are required")
    if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-8, rtol=0) or abs(np.linalg.det(rotation)-1)>1e-8 or np.linalg.norm(translation)<=1e-12:
        raise ValueError("R must belong to SO(3) and t must be nonzero")
    if batch.n_a == 0 or batch.n_b == 0 or batch.k == 0:
        return F16Result(METHOD_ID, "undetermined", [], 0, [], 0., mode, ["EMPTY_INPUT"])
    if not np.all(batch.valid_a) or not np.all(batch.valid_b):
        return F16Result(METHOD_ID, "undetermined", [], 0, [], 0., mode, ["MISSING_OBSERVATION"])
    sigma = float(batch.sigma_a_rad[0, 0])
    if not np.isfinite(sigma) or sigma<=0 or not np.all(batch.sigma_a_rad == sigma) or not np.all(batch.sigma_b_rad == sigma):
        return F16Result(METHOD_ID, "undetermined", [], 0, [], 0., mode, ["SIGMA_POLICY_MISMATCH"])
    epsilon = float(lambda_ang * sigma)
    if not np.isfinite(epsilon) or epsilon >= np.pi/2:
        raise ValueError("Angular tolerance must be smaller than pi/2")
    epochs = [0] if mode == "first_epoch_witness" else list(range(batch.k))
    edge = np.ones((batch.n_a, batch.n_b), dtype=bool)
    witnesses = {}
    for epoch in epochs:
        current = np.zeros_like(edge)
        for i in range(batch.n_a):
            for j in range(batch.n_b):
                witness = _edge_witness(rotation, translation, batch.bearing_a[epoch, i], batch.bearing_b[epoch, j], epsilon)
                current[i, j] = witness is not None
                if witness is not None:
                    witnesses.setdefault((i,j),[]).append({"epoch": int(batch.epochs[epoch]), **witness})
        edge &= current
    cardinality, mapping = _matching(edge)
    pairs = [[int(batch.tracklet_ids_a[i]), int(batch.tracklet_ids_b[j])] for i, j in enumerate(mapping) if j >= 0]
    return F16Result(
        METHOD_ID, "candidate_match" if cardinality else "undetermined", pairs, cardinality,
        [[int(i), int(j)] for i, j in zip(*np.where(edge))], epsilon, mode,
        ["POSE_SEARCH_UNIMPLEMENTED", "UPPER_BOUND_UNAVAILABLE", "WITNESS_SEARCH_INCOMPLETE"],
        edge_witnesses=[{"A_column":int(i), "B_column":int(j), "epochs":witnesses[(i,j)]}
                        for i,j in zip(*np.where(edge))],
    )

