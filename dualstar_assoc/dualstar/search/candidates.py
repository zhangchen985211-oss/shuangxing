"""Center-pose mapping proposals and candidate-only feasible upper bounds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective import (
    DEFAULT_V_FLOOR,
    PairedObservations,
    observations_for_mapping,
)
from dualstar.geometry.refinement import PoseCandidate, fit_mapping
from dualstar.schema import TrackletBatch
from dualstar.search.assignment import (
    CompetitionResult,
    competition_assignment,
    integer_assignment,
    quantize_lower_costs,
)
from dualstar.search.b1 import combined_cost_lower
from dualstar.search.pose_charts import PoseCell, decode_pose


@dataclass(frozen=True)
class CenterProposal:
    mapping: tuple[int, ...]
    cost: float
    costs: np.ndarray


def center_cost_matrix(
    batch: TrackletBatch,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    v_floor: float = DEFAULT_V_FLOOR,
) -> np.ndarray:
    """Return objective_v1 edge costs at one fixed pose for all K epochs."""
    batch.require_core(k_supported=(1, 2, 3))
    observations_for_mapping(batch, range(batch.n_a))
    if not math.isfinite(v_floor) or v_floor <= 0.:
        raise ValueError("v_floor must be finite and positive")
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("Expected a 3x3 rotation and a length-3 translation")
    if (not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or abs(float(np.linalg.det(rotation)) - 1.) > 1e-8
            or abs(float(np.linalg.norm(translation)) - 1.) > 1e-8):
        raise ValueError("Pose must belong to SO(3) x S2")

    E = essential_from_pose(rotation, translation)
    costs = np.zeros((batch.n_a, batch.n_b), dtype=np.float64)
    for k in range(batch.k):
        for i in range(batch.n_a):
            a = batch.bearing_a[k, i]
            Ea = E @ a
            for j in range(batch.n_b):
                b = batch.bearing_b[k, j]
                Etb = E.T @ b
                residual = float(b @ Ea)
                grad_a = Etb - a * float(a @ Etb)
                grad_b = Ea - b * float(b @ Ea)
                variance = (
                    batch.sigma_a_rad[k, i]**2 * float(grad_a @ grad_a)
                    + batch.sigma_b_rad[k, j]**2 * float(grad_b @ grad_b)
                )
                costs[i, j] += residual**2 / max(variance, v_floor)
    if not np.all(np.isfinite(costs)) or np.any(costs < 0.):
        raise FloatingPointError("Center-pose objective produced invalid edge costs")
    return costs


def propose_center_mappings(
    batch: TrackletBatch,
    cell: PoseCell,
    *,
    incumbent: Sequence[int] | None = None,
    v_floor: float = DEFAULT_V_FLOOR,
) -> list[CenterProposal]:
    """Propose ordinary and banned-incumbent-edge mappings at the actual center.

    A shared power-of-two denominator encodes the given binary64 edge costs
    exactly. The integer solver supplies deterministic lexicographic ties;
    these costs are center evaluations, not cell lower bounds.
    """
    rotation, translation = decode_pose(cell, cell.center)
    costs = center_cost_matrix(batch, rotation, translation, v_floor=v_floor)
    ratios = [[float(value).as_integer_ratio() for value in row] for row in costs]
    denominator = max(den for row in ratios for _, den in row)
    exact = [[num * (denominator // den) for num, den in row] for row in ratios]
    if incumbent is None:
        assignments = [integer_assignment(exact)]
    else:
        result = competition_assignment(exact, incumbent)
        assignments = [result.ordinary, *result.forbidden_edge_results]
    mappings = {assignment.mapping for assignment in assignments if assignment.feasible}
    proposals = [CenterProposal(mapping, math.fsum(float(costs[i, j]) for i, j in enumerate(mapping)), costs)
                 for mapping in mappings]
    return sorted(proposals, key=lambda proposal: (proposal.cost, proposal.mapping))


def propose_center_mapping(
    batch: TrackletBatch,
    cell: PoseCell,
    *,
    v_floor: float = DEFAULT_V_FLOOR,
) -> CenterProposal:
    return propose_center_mappings(batch, cell, v_floor=v_floor)[0]


def fit_center_mapping(
    batch: TrackletBatch,
    cell: PoseCell,
    mapping: Sequence[int],
    *,
    seed: int = 20261117,
    seed_family: str = "shared_mapping_fit_v1",
    five_point_subsets: int = 1,
    max_nfev: int = 200,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
    v_floor: float = DEFAULT_V_FLOOR,
    deadline: float | None = None,
) -> tuple[PoseCandidate | None, PoseCandidate | None, dict]:
    """Refine a center-proposed mapping with common seeds plus the cell center."""
    rotation, translation = decode_pose(cell, cell.center)
    observations: PairedObservations = observations_for_mapping(batch, mapping)
    return fit_mapping(
        observations,
        input_hash=batch.input_hash,
        global_seed=seed,
        seed_family=seed_family,
        five_point_subsets=five_point_subsets,
        max_nfev=max_nfev,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        v_floor=v_floor,
        deadline=deadline,
        extra_seeds=[(rotation, translation, f"tca_center:{cell.cell_id}")],
    )


def competition_lower_bound(
    batch: TrackletBatch,
    cell: PoseCell,
    incumbent: Sequence[int],
    *,
    v_floor: float = DEFAULT_V_FLOOR,
    scale_bits: int = 32,
) -> tuple[CompetitionResult, np.ndarray]:
    """Compute the numerical B0/B1 competing-assignment diagnostic for a cell."""
    bounds = combined_cost_lower(batch, cell, v_floor=v_floor)
    costs = quantize_lower_costs(bounds.edge_lower, scale_bits=scale_bits)
    return competition_assignment(costs, incumbent), bounds.edge_lower
