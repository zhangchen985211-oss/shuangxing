"""Experimental full-mapping proposals at a bounded set of fixed physical poses."""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from dualstar.baselines import g0_v4_rank as rank
from dualstar.geometry.essential import decompose_essential, essential_from_pose
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, residual_components
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N
from dualstar.search.assignment import integer_assignment

WIDTH = rank.v1.BEAM_WIDTH
PROTECTED = 16
DEPTH_MARGIN = 1e-9


@dataclass(frozen=True)
class Shortlists:
    original: tuple
    proposed: tuple
    pose_evaluations: int
    feasible_poses: int
    novel_proposals: tuple


def _all_pair_observations(batch):
    n = len(batch.ids_a)
    sides = []
    for rays, indices in ((batch.rays_a, np.repeat(np.arange(n), n)),
                          (batch.rays_b, np.tile(np.arange(n), n))):
        order = np.r_[indices, indices + n]
        sides.append(CovariantRays(rays.bearing[order], rays.tangent[order], rays.covariance[order]))
    return CovariantPairs(*sides, tuple(range(n*n)))


def _solve_edges(costs, feasible):
    # Binary64 edge totals are dyadic. A common denominator preserves their
    # exact order for assignment without a tunable quantization scale.
    ratios = [[float(cost).as_integer_ratio() if allowed else None
               for cost, allowed in zip(row, mask, strict=True)]
              for row, mask in zip(costs, feasible, strict=True)]
    denom = max((entry[1] for row in ratios for entry in row if entry is not None), default=1)
    result = integer_assignment([[None if e is None else e[0]*(denom//e[1]) for e in row] for row in ratios])
    return (Fraction(result.integer_cost, denom), result.mapping) if result.feasible else None


def _proposal_at_pose(observations, n, rotation, translation):
    _, _, residual = residual_components(essential_from_pose(rotation, translation), observations)
    costs = np.sum(residual.reshape(2, n, n)**2, axis=0)
    if not np.isfinite(costs).all():
        raise ValueError("Non-finite fixed-pose pairing cost")
    _, a, b, _ = check_positive_depth(rotation, translation, observations, margin=DEPTH_MARGIN)
    positive = np.isfinite(a) & np.isfinite(b) & (a > DEPTH_MARGIN) & (b > DEPTH_MARGIN)
    return _solve_edges(costs, positive.reshape(2, n, n).all(axis=0))


def _select(ranked, proposals, pose_evaluations, feasible_poses):
    original = tuple(p for _, p in ranked[:WIDTH])
    novel = {p: cost for p, cost in proposals.items() if p not in original}
    proxy = {p: j for j, p in ranked if p in novel}
    novel = tuple(sorted(novel, key=lambda p: (novel[p], proxy[p], p)))
    added = novel[:WIDTH-PROTECTED]
    proposed = (*original[:PROTECTED], *added, *original[PROTECTED:WIDTH-len(added)])
    if len(proposed) != WIDTH or len(set(proposed)) != WIDTH:
        raise ValueError("Fixed shortlist width or uniqueness violated")
    return Shortlists(original, proposed, pose_evaluations, feasible_poses, novel)


def shortlists(batch, *, deadline):
    """Keep the first 16 control mappings and fill spare slots with novel assignments."""
    if not isinstance(batch, CandidateBatch) or not math.isfinite(deadline):
        raise ValueError("Expected an admitted endpoint batch and finite monotonic deadline")
    n = len(batch.ids_a)
    if (n not in SUPPORTED_N or len(batch.ids_b) != n
            or tuple(e.target_s for e in batch.exposures) != (44., 76.)
            or len(batch.rays_a.bearing) != 2*n or len(batch.rays_b.bearing) != 2*n):
        raise ValueError("Expected both endpoints for every track")
    ranked = sorted(rank._rankings(batch, "norm_r2", deadline))
    a, ta = rank._normalize(batch.rays_a.bearing)
    b, tb = rank._normalize(batch.rays_b.bearing)
    pairs = _all_pair_observations(batch)
    proposals = {}
    evaluated = feasible = 0
    for _, mapping in ranked[:PROTECTED]:
        rank.v1._check(deadline)
        order = batch.observations(mapping).order_b
        for rotation, translation in decompose_essential(rank._rank2_matrix(a, ta, b[order], tb)):
            rank.v1._check(deadline)
            evaluated += 1
            result = _proposal_at_pose(pairs, n, rotation, translation)
            if result is not None:
                feasible += 1
                cost, proposal = result
                if proposal not in proposals or cost < proposals[proposal]:
                    proposals[proposal] = cost
    selected = _select(ranked, proposals, evaluated, feasible)
    rank.v1._check(deadline)
    return selected
