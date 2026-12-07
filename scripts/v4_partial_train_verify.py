"""Public-only replay of a frozen partial prediction (never search new poses)."""

from fractions import Fraction
from itertools import combinations, permutations
import math

import numpy as np

from dualstar.baselines import v4_partial_unknown as core
from dualstar.geometry.essential import quaternion_from_rotation, rotation_from_quaternion, skew, tangent_basis, unit_vector
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, objective_v2
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_partial_candidate import semantic_hash
from v4_candidate_artifacts import require
from v4_partial_train_worker import METHOD


def finite_nonnegative(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _mapping(raw, public_edges, minimum=core.SEED_EDGES):
    require(isinstance(raw, list) and len(raw) >= minimum
            and all(isinstance(e, list) and len(e) == 2 and all(type(i) is int for i in e) for e in raw), "Invalid mapping payload")
    edges = tuple(map(tuple, raw))
    require(set(edges) <= public_edges and edges == tuple(sorted(edges))
            and all(len({e[k] for e in edges}) == len(edges) for k in (0, 1)), "Mapping not one-to-one in public graph")
    return edges


def _ledger(pred, a, b, graph):
    rows = pred["ledger"]
    total = math.comb(len(a), 3) * math.perm(len(b), 3)
    # Reconstruct the preregistered order without invoking the pose proposal loop.
    schedule = sorted((tuple(zip(x, y)) for x in combinations(a, 3) for y in permutations(b, 3)), key=core._seed_key)
    cap = min(total, core.MAX_SEEDS)
    started, completed = pred["seeds_started"], pred["seeds_completed"]
    termination = pred["termination"]
    require(pred["seeds_total"] == total and type(started) is type(completed) is int and 0 <= completed <= started == len(rows) <= cap
            and started - completed <= 1, "Invalid seed ledger size")
    if termination != "WALL_TIMEOUT":
        expected = "SEED_LIMIT" if cap < total else "SEED_SPACE_EXHAUSTED"
        require(termination == expected and started == completed == cap, "Unexpected or incomplete seed traversal")
    indexed = {}
    for pos, row in enumerate(rows):
        edges = _mapping(row["edges"], graph)
        returned, visited, branches = (row[k] for k in ("roots_returned", "roots_started", "branches_started"))
        require(edges == schedule[pos] and row["m"] == 6 and row["complete"] is (pos < completed)
                and type(row["five_point_attempted"]) is bool and type(returned) is type(visited) is type(branches) is int
                and 0 <= visited <= min(returned, core.MAX_ROOTS) and 0 <= branches <= 4 * visited
                and (not row["complete"] or visited == min(returned, core.MAX_ROOTS))
                and (row["five_point_attempted"] or returned == 0), "Invalid seed ledger entry")
        if row["five_point_attempted"]:
            slots = row["five_rows"]
            require(len(slots) == 5 and all(type(i) is int and 0 <= i < 6 for i in slots)
                    and slots == sorted(set(slots)) and finite_nonnegative(row["five_design_ratio"])
                    and row["five_design_ratio"] >= core.MIN_DESIGN_RATIO, "Invalid five-point rows")
        indexed[edges] = row
    require(all(type(v) is int and v > 0 for v in pred["rejections"].values()), "Invalid rejection counts")
    return indexed


def _rays(track):
    b = np.array([r.bearing for r in track])
    return CovariantRays(b, tangent_basis(b), [r.covariance for r in track])


def _fixed_pose_cost(costs, a, b):
    """Independent exact DP over used B masks, not Gate A's augmented matcher."""
    penalty = Fraction.from_float(core.PENALTY)
    states = {0: Fraction(0)}
    for i in a:
        next_cost = {}
        for mask, current in states.items():
            unmatched = current + penalty
            next_cost[mask] = min(next_cost.get(mask, unmatched), unmatched)
            for k, j in enumerate(b):
                bit = 1 << k
                if not mask & bit and (i, j) in costs:
                    key, value = mask | bit, current + costs[i, j]
                    next_cost[key] = min(next_cost.get(key, value), value)
        states = next_cost
    return min(value + penalty * (len(b) - mask.bit_count()) for mask, value in states.items())


def _replay_witness(row, a, b, graph, indexed):
    edges = _mapping(row["edges"], graph)
    origin = row["origin"]
    seed = indexed[_mapping(origin["seed_edges"], graph)]
    require(seed["five_point_attempted"] is True and seed["five_rows"] == origin["five_rows"]
            and type(origin["root"]) is type(origin["branch"]) is int and 0 <= origin["root"] < seed["roots_started"]
            and 0 <= origin["branch"] < 4 and seed["branches_started"] > 0, "Unvisited witness origin")
    R = rotation_from_quaternion(quaternion_from_rotation(row["pose"]["R"]))
    direction = np.asarray(row["pose"]["t"], dtype=float)
    require(direction.shape == (3,) and math.isclose(math.hypot(*direction), 1., rel_tol=0, abs_tol=1e-10), "Invalid t direction")
    t = unit_vector(direction)
    seed_obs = core._pairs(a, b, tuple(map(tuple, origin["seed_edges"])))
    require(core._pose_support(R, t, seed_obs)[0] is None and core._seed_cost_passes(R, t, seed_obs), "Witness seed did not replay")
    five, ratio = core._best_five_rows(seed_obs)
    require(list(five) == origin["five_rows"] and ratio == seed["five_design_ratio"], "Witness five-point subset did not replay")
    E = skew(t) @ R
    costs = {}
    for i, j in sorted(graph):
        obs = CovariantPairs(a[i], b[j], (0,))
        if check_positive_depth(R, t, obs)[0]:
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    value = objective_v2(E, obs)
                if math.isfinite(value.J) and np.isfinite(value.variances).all():
                    costs[i, j] = Fraction.from_float(value.J)
            except FloatingPointError:
                pass  # Same declared edge feasibility policy as the original objective.
    require(set(edges) <= costs.keys(), "Witness uses a depth- or objective-infeasible edge")
    support_reason, support = core._pose_support(R, t, core._pairs(a, b, edges))
    require(support_reason is None and canonical_json(support) == canonical_json(row["support"]), "Witness support did not replay")
    value = sum(costs[e] for e in edges) + Fraction.from_float(core.PENALTY) * (len(a) + len(b) - 2 * len(edges))
    require(row["J_part_exact_binary64_sum"] == [value.numerator, value.denominator] and row["J_part"] == float(value)
            and value == _fixed_pose_cost(costs, a, b), "Fixed-pose witness cost or assignment did not replay")
    return value, edges


def check_prediction(pred, batch, decision, sid):
    a, b = ({i: _rays(r) for i, r in tracks.items()} for tracks in (batch.tracks_a, batch.tracks_b))
    require(pred["scene_id"] == sid and pred["method"] == METHOD and pred["input_hash"] == decision["raw_batch_sha256"]
            and pred["public_admission_sha256"] == semantic_hash(decision) and pred["confirmation_policy"] == "candidate_only"
            and pred["pose_domain_covered"] is pred["identity_excluded"] is False
            and pred["complete_track_ids_a"] == list(a) and pred["complete_track_ids_b"] == list(b)
            and pred["structural_m_max"] == decision["structural_m_max"] and pred["penalty_per_track"] == core.PENALTY
            and pred["rejected_a"] == pred["rejected_b"] == [], "Prediction differs from admitted input or method")
    graph = set(map(tuple, decision["public_edges"]))
    indexed = _ledger(pred, a, b, graph)
    candidates = pred["candidates"]
    require(len(candidates) <= 2, "Unexpected witness count")
    scores = [_replay_witness(r, a, b, graph, indexed) for r in candidates]
    require(scores == sorted(scores) and len({edges for _, edges in scores}) == len(scores), "Witness order or identities differ")
    gap = float(scores[1][0] - scores[0][0]) if len(scores) == 2 else None
    require(pred["observed_rival_gap"] == gap and pred["observed_ambiguity"] is (gap is not None and gap <= core.RIVAL_GAP)
            and pred["state"] == ("candidate_only" if scores else "undetermined")
            and pred["predicted_mapping"] == (candidates[0]["edges"] if scores else []), "Published candidate differs from replay")
