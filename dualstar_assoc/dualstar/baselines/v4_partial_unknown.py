"""Gate B.1 synthetic pilot: bounded pose proposals from anonymous original rays.

Only fixed-pose assignment is exact. Neither exhausting the discrete seed
list nor finding no rival closes the continuous pose or identity search.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
import math
from time import monotonic

import numpy as np

from dualstar.baselines.v4_partial_fixed import (
    OriginalRay, _complete_tracks, _validate_exposures, build_fixed_pose_graph,
)
from dualstar.geometry.essential import (
    decompose_essential, quaternion_from_rotation, rotation_from_quaternion, skew, tangent_basis, unit_vector,
)
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, residual_components
from dualstar.geometry.refinement import _five_point_matrix, check_positive_depth, design_matrix
from dualstar.io.v4_reader import ExposurePair
from dualstar.search.partial_assignment import Edge

METHOD = "v4-partial-unknown-synthetic-v1"
SEED = 20261120
MAX_TRACKS = 8
SEED_EDGES = 3
MAX_SEEDS = 512
MAX_ROOTS = 10
WALL_S = 20.
PENALTY = 4.5
MIN_SPAN = 1e-6
MIN_DESIGN_RATIO = 1e-8
MIN_PARALLAX = 1e-4
MIN_JACOBIAN = 1e-6
MIN_JACOBIAN_RATIO = 1e-6
RIVAL_GAP = 1e-6


class _Deadline(Exception):
    pass


def _check(stop):
    if monotonic() >= stop:
        raise _Deadline


def _pairs(a, b, edges: tuple[Edge, ...]) -> CovariantPairs:
    # The B columns are ordered by the hypothesized A partners. The choice
    # of partners stays fixed across the two original epoch-major blocks.
    def stack(rays, ids):
        selected = [rays[i] for i in ids]
        return CovariantRays(*(np.stack([getattr(ray, name) for ray in selected], axis=1).reshape(-1, *shape)
                               for name, shape in (("bearing", (3,)), ("tangent", (3, 2)), ("covariance", (2, 2)))))

    ai, bi = zip(*edges)
    return CovariantPairs(stack(a, ai), stack(b, bi), tuple(range(len(edges))))


def _bearing_spans(obs):
    return tuple(float(np.linalg.svd(rays, compute_uv=False)[-1] / math.sqrt(obs.m))
                 for rays in (obs.bearing_a, obs.bearing_b))


def _best_five_rows(obs):
    design = design_matrix(obs)
    best_rows, best_ratio = (), -1.
    for rows in combinations(range(obs.m), 5):
        s = np.linalg.svd(design[list(rows)], compute_uv=False)
        ratio = float(s[-1] / s[0])
        if ratio > best_ratio:
            best_rows, best_ratio = rows, ratio
    return best_rows, best_ratio


def epipolar_pose_jacobian(R, t, obs):
    """Derivative of u_B^T [t]_x R u_A, with left rotation and unit-t increments."""
    rotated, ub = obs.bearing_a @ R.T, obs.bearing_b
    return np.column_stack((np.cross(rotated, np.cross(ub, t)),
                            np.cross(rotated, ub) @ tangent_basis(t)))


def _pose_support(R, t, obs):
    diagnostics = {"m": obs.m}
    if obs.m < 2 * SEED_EDGES:
        return "INSUFFICIENT_MATCHED_RAYS", diagnostics
    good, _, _, depth = check_positive_depth(R, t, obs)
    diagnostics["min_parallax_sine"] = parallax = depth["parallax_sine_min"]
    if not good:
        return "NONPOSITIVE_OR_UNSTABLE_DEPTH", diagnostics
    if parallax < MIN_PARALLAX:
        return "WEAK_PARALLAX", diagnostics
    diagnostics["bearing_spans"] = spans = _bearing_spans(obs)
    if min(spans) < MIN_SPAN:
        return "WEAK_BEARING_SPAN", diagnostics
    s = np.linalg.svd(epipolar_pose_jacobian(R, t, obs), compute_uv=False)
    diagnostics["jacobian_singular_values"] = s.tolist()
    if s[-1] < max(MIN_JACOBIAN * math.sqrt(obs.m), MIN_JACOBIAN_RATIO * s[0]):
        return "WEAK_POSE_JACOBIAN", diagnostics
    return None, diagnostics


def _seed_key(edges):
    return sha256(str((SEED, edges)).encode("ascii")).digest(), edges


def _seed_rows(a, b):
    return sorted((tuple(zip(aa, bb)) for aa in combinations(a, SEED_EDGES)
                   for bb in permutations(b, SEED_EDGES)), key=_seed_key)


def _seed_cost_passes(R, t, obs):
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            _, variance, white = residual_components(skew(t) @ R, obs)
            return bool(np.isfinite(variance).all() and np.all(np.sum(white.reshape(2, SEED_EDGES)**2, axis=0)
                                                              <= 2 * PENALTY))
        except FloatingPointError:
            return False


def _keep(witnesses, score: Fraction, edges, row):
    # Keep the two best distinct real mappings, not repeated proposals or
    # dummy permutations. A better witness can replace an earlier one.
    if any(old_edges == edges and old_score <= score for old_score, old_edges, _ in witnesses):
        return
    witnesses[:] = sorted([w for w in witnesses if w[1] != edges] + [(score, edges, row)],
                          key=lambda w: (w[0], w[1]))[:2]


def _check_branch(exposures, tracks_a, tracks_b, a, b, obs, R, t, stop, origin, witnesses, rejected):
    # Evaluate support at the same normalized pose used by the Gate A graph.
    rotation = rotation_from_quaternion(quaternion_from_rotation(R))
    translation = unit_vector(t)
    reason, _ = _pose_support(rotation, translation, obs)
    if reason is not None:
        rejected[f"seed:{reason}"] += 1
        return
    if not _seed_cost_passes(rotation, translation, obs):
        rejected["seed:EDGE_COST_ABOVE_PENALTIES"] += 1
        return
    _check(stop)
    graph = build_fixed_pose_graph(exposures, tracks_a, tracks_b, R, t)
    _check(stop)
    assignment = graph.solve(dict.fromkeys(a, PENALTY), dict.fromkeys(b, PENALTY))
    _check(stop)
    for edges in (assignment.edges, assignment.alternative_edges):
        if edges is None:
            continue
        if len(edges) < SEED_EDGES:
            rejected["assignment:INSUFFICIENT_MATCHED_RAYS"] += 1
            continue
        reason, support = _pose_support(rotation, translation, _pairs(a, b, edges))
        if reason is not None:
            rejected[f"assignment:{reason}"] += 1
            continue
        row = {"edges": [list(e) for e in edges], "J_part": float(assignment.J),
               "J_part_exact_binary64_sum": [assignment.J.numerator, assignment.J.denominator],
               "pose": {"R": R.tolist(), "t": t.tolist()}, "support": support, "origin": origin}
        _check(stop)  # No publication of a witness that was only partly checked at expiry.
        _keep(witnesses, assignment.J, edges, row)


def _visit_seed(exposures, tracks_a, tracks_b, a, b, edges, row, stop, witnesses, rejected):
    obs = _pairs(a, b, edges)
    row["bearing_spans"] = spans = _bearing_spans(obs)
    if min(spans) < MIN_SPAN:
        rejected["WEAK_BEARING_SPAN"] += 1
        row["seed_status"] = "WEAK_BEARING_SPAN"
        return
    rows, ratio = _best_five_rows(obs)
    row.update(five_rows=list(rows), five_design_ratio=ratio)
    if ratio < MIN_DESIGN_RATIO:
        rejected["WEAK_FIVE_POINT_DESIGN"] += 1
        row["seed_status"] = "WEAK_FIVE_POINT_DESIGN"
        return
    _check(stop)
    row["five_point_attempted"] = True
    seed = int.from_bytes(_seed_key(edges)[0][:4], "big") & 0x7fffffff
    roots, info = _five_point_matrix(obs.bearing_a[list(rows)], obs.bearing_b[list(rows)], seed=seed)
    row.update(seed_status=info["status"], roots_returned=len(roots))
    if not roots:
        rejected[f"five_point:{info['status']}"] += 1
    for i, root in enumerate(roots[:MAX_ROOTS]):
        _check(stop)
        row["roots_started"] += 1
        try:
            branches = decompose_essential(root)
        except (ValueError, np.linalg.LinAlgError):
            rejected["five_point:INVALID_ROOT"] += 1
            continue
        for j, (R, t) in enumerate(branches):
            _check(stop)
            row["branches_started"] += 1
            origin = {"seed_edges": row["edges"], "five_rows": row["five_rows"], "root": i, "branch": j}
            _check_branch(exposures, tracks_a, tracks_b, a, b, obs, R, t, stop, origin, witnesses, rejected)
            _check(stop)


def solve_partial_unknown_synthetic(exposures: Sequence[ExposurePair], tracks_a: Mapping[int, Sequence[OriginalRay]],
                                    tracks_b: Mapping[int, Sequence[OriginalRay]], *, deadline: float | None = None) -> dict:
    """Pose and correspondence proposals from public synthetic observations only.

    Single-threaded by contract (the reused OpenCV code sets its RNG seed).
    A deadline can shorten but never enlarge the registered wall budget.
    """
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    start = monotonic()
    stop = min(start + WALL_S, deadline) if deadline is not None else start + WALL_S
    exposures = tuple(exposures)
    _validate_exposures(exposures)
    a, bad_a = _complete_tracks(tracks_a, exposures, "a")
    b, bad_b = _complete_tracks(tracks_b, exposures, "b")
    m_max = 2 * min(len(a), len(b))
    total = math.comb(len(a), SEED_EDGES) * math.perm(len(b), SEED_EDGES)
    witnesses, ledger, rejected = [], [], Counter()
    try:
        _check(stop)
        if max(len(a), len(b)) > MAX_TRACKS:
            termination = "TRACK_COUNT_UNSUPPORTED"
        elif m_max < 2 * SEED_EDGES:
            termination = "STRUCTURAL_SUPPORT_INSUFFICIENT"
        else:
            termination = "SEED_LIMIT" if total > MAX_SEEDS else "SEED_SPACE_EXHAUSTED"
            for edges in _seed_rows(a, b)[:MAX_SEEDS]:
                _check(stop)
                row = {"edges": [list(e) for e in edges], "m": 2 * len(edges), "roots_returned": 0,
                       "roots_started": 0, "branches_started": 0, "five_point_attempted": False, "complete": False}
                ledger.append(row)
                _visit_seed(exposures, tracks_a, tracks_b, a, b, edges, row, stop, witnesses, rejected)
                _check(stop)
                row["complete"] = True
    except _Deadline:
        termination = "WALL_TIMEOUT"

    gap = float(witnesses[1][0] - witnesses[0][0]) if len(witnesses) == 2 else None

    def audit(bad):
        return [{"track_id": i, "issues": [{"frame": d.frame, "reason": d.reason} for d in issues]}
                for i, issues in bad.items()]

    return {"method": METHOD, "state": "candidate_only" if witnesses else "undetermined",
            "termination": termination, "pose_domain_covered": False, "identity_excluded": False,
            "complete_track_ids_a": list(a), "complete_track_ids_b": list(b), "structural_m_max": m_max,
            "rejected_a": audit(bad_a), "rejected_b": audit(bad_b), "penalty_per_track": PENALTY,
            "seeds_total": total, "seeds_started": len(ledger), "seeds_completed": sum(r["complete"] for r in ledger),
            "ledger": ledger, "rejections": dict(sorted(rejected.items())), "observed_rival_gap": gap,
            "observed_ambiguity": gap is not None and gap <= RIVAL_GAP,
            "candidates": [row for _, _, row in witnesses]}
