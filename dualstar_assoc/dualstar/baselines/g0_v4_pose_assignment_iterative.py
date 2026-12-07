"""Artificial-only comparison of two equal-count pose proposal schedules."""

from dataclasses import dataclass
import math

from dualstar.baselines import g0_v4_pose_assignment as fixed
from dualstar.baselines import g0_v4_rank as rank
from dualstar.geometry.essential import decompose_essential
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

WIDTH = fixed.WIDTH
PROTECTED = 28
ROUNDS = 4
ROUND_WIDTH = 16
MAPPING_BUDGET = ROUNDS * ROUND_WIDTH
POSE_BUDGET = 4 * MAPPING_BUDGET
DEPTH_MARGIN = fixed.DEPTH_MARGIN


@dataclass(frozen=True)
class ProposalPool:
    proposed: tuple
    pose_evaluations: int
    feasible_poses: int
    novel_proposals: tuple
    expanded_mappings: tuple
    feedback_mappings: int
    feedback_outside_static_prefix: int


@dataclass(frozen=True)
class Shortlists:
    original: tuple
    static: ProposalPool
    feedback: ProposalPool


def _select(ranked, proposals):
    original = tuple(mapping for _, mapping in ranked[:WIDTH])
    proxy = {mapping: cost for cost, mapping in ranked}
    novel = {mapping: cost for mapping, cost in proposals.items() if mapping not in original}
    ordered = tuple(sorted(novel, key=lambda mapping: (novel[mapping], proxy[mapping], mapping)))
    added = ordered[:WIDTH-PROTECTED]
    proposed = (*original[:PROTECTED], *added, *original[PROTECTED:WIDTH-len(added)])
    if len(proposed) != WIDTH or len(set(proposed)) != WIDTH:
        raise ValueError("Invalid fixed-width iterative shortlist")
    return proposed, ordered


def _pool(batch, ranked, a, ta, b, tb, pairs, *, feedback, deadline):
    n = len(batch.ids_a)
    rank_cost = {mapping: cost for cost, mapping in ranked}
    static_prefix = {p for _, p in ranked[:MAPPING_BUDGET]}
    proposals = {}
    frontier = {}
    visited = set()
    ordered = []
    evaluated = feasible = feedback_count = outside_count = 0
    proxy_order = iter(p for _, p in ranked)
    for _ in range(ROUNDS):
        chosen = sorted((p for p in frontier if p not in visited),
                        key=lambda p: (frontier[p], rank_cost[p], p))[:ROUND_WIDTH] if feedback else []
        feedback_count += len(chosen)
        outside_count += sum(p not in static_prefix for p in chosen)
        visited.update(chosen)
        while len(chosen) < ROUND_WIDTH:
            candidate = next(proxy_order)
            if candidate not in visited:
                chosen.append(candidate)
                visited.add(candidate)
        ordered.extend(chosen)
        frontier = {}
        for mapping in chosen:
            rank.v1._check(deadline)
            obs = batch.observations(mapping)
            matrix = rank._rank2_matrix(a, ta, b[obs.order_b], tb)
            for rotation, translation in decompose_essential(matrix):
                rank.v1._check(deadline)
                evaluated += 1
                result = fixed._proposal_at_pose(pairs, n, rotation, translation)
                if result is None:
                    continue
                feasible += 1
                cost, proposal = result
                proposals[proposal] = min(cost, proposals.get(proposal, cost))
                if proposal not in visited:
                    frontier[proposal] = min(cost, frontier.get(proposal, cost))
    proposed, novel = _select(ranked, proposals)
    if len(visited) != MAPPING_BUDGET or evaluated != POSE_BUDGET:
        raise ValueError("Unequal proposal work")
    rank.v1._check(deadline)
    return ProposalPool(proposed, evaluated, feasible, novel, tuple(ordered), feedback_count, outside_count)


def shortlists(batch, *, deadline):
    """Compare fixed seed order to DLT/assignment feedback, without final fitting.

    DLT plus projection proposes a pose; it need not decrease the common
    physical objective. This is not convergent alternating minimization.
    """
    if not isinstance(batch, CandidateBatch) or not math.isfinite(deadline):
        raise ValueError("Expected an admitted batch and finite monotonic deadline")
    n = len(batch.ids_a)
    if (n not in SUPPORTED_N or len(batch.ids_b) != n
            or tuple(e.target_s for e in batch.exposures) != (44., 76.)
            or len(batch.rays_a.bearing) != 2*n or len(batch.rays_b.bearing) != 2*n):
        raise ValueError("Expected both endpoint observations for every track")

    ranked = sorted(rank._rankings(batch, "norm_r2", deadline))
    a, ta = rank._normalize(batch.rays_a.bearing)
    b, tb = rank._normalize(batch.rays_b.bearing)
    pairs = fixed._all_pair_observations(batch)
    static = _pool(batch, ranked, a, ta, b, tb, pairs, feedback=False, deadline=deadline)
    feedback = _pool(batch, ranked, a, ta, b, tb, pairs, feedback=True, deadline=deadline)
    return Shortlists(tuple(mapping for _, mapping in ranked[:WIDTH]), static, feedback)
