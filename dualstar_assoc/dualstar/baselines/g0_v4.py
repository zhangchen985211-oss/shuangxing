"""Numerical candidate-only G0 for admitted v4 observations."""

from __future__ import annotations

from itertools import permutations
import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import essential_from_pose, tangent_basis, unit_vector
from dualstar.geometry.objective_v2 import VERSION, V_FLOOR, objective_v2, residual_components
from dualstar.geometry.refinement import check_positive_depth, linear_essential_seed, pose_seeds
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

METHOD = "g0-v4-covariant-beam-v1"
SEED = 20261119
BEAM_WIDTH = 32
FIVE_POINT_SUBSETS = 1
REFINE_SEEDS = 4
MAX_NFEV = 80
TOL = 1e-10
BUDGET_S = 60.


def solver_configuration():
    return {"method": METHOD, "objective_version": VERSION, "v_floor": V_FLOOR,
            "confirmation_policy": "candidate_only", "seed": SEED, "seed_family": METHOD,
            "five_point_subsets": FIVE_POINT_SUBSETS, "beam_width": BEAM_WIDTH, "refine_seeds": REFINE_SEEDS,
            "max_nfev": MAX_NFEV, "ftol": TOL, "xtol": TOL, "gtol": TOL, "budget_s": BUDGET_S,
            "ranking": "linear_essential_seed_then_objective_v2_all_mappings",
            "seed_ranking": "positive_depth_first_then_objective_v2_then_seed_index",
            "refinement": "so3_s2_local_trf_2point_objective_v2",
            "stopping": "mapping_seed_and_residual_monotonic_deadline_checks"}


class DeadlineExceeded(Exception):
    pass


def _check(stop):
    if time.monotonic() >= stop:
        raise DeadlineExceeded


def _pose(z, R, t, basis):
    return Rotation.from_rotvec(z[:3]).as_matrix() @ R, unit_vector(t + basis @ z[3:])


def _evaluate(R, t, obs):
    value = objective_v2(essential_from_pose(R, t), obs)
    feasible, _, _, diagnostics = check_positive_depth(R, t, obs)
    return value, feasible, diagnostics


def _pose_row(R, t, value, depth, source, *, nfev=0, success=True):
    return {"pose": {"R": R.tolist(), "t": t.tolist()}, "J": value.J, "q": value.q,
            "source": source, "nfev": nfev, "local_stop_success": success, "depth": depth}


def _refine(R, t, obs, source, stop):
    basis = tangent_basis(t)

    def residual(z):
        _check(stop)
        rotation, translation = _pose(z, R, t, basis)
        return residual_components(essential_from_pose(rotation, translation), obs)[2]

    fit = least_squares(residual, np.zeros(5), method="trf", jac="2-point", max_nfev=MAX_NFEV,
                        ftol=TOL, xtol=TOL, gtol=TOL)
    _check(stop)
    R, t = _pose(fit.x, R, t, basis)
    value, feasible, depth = _evaluate(R, t, obs)
    return (_pose_row(R, t, value, depth, f"refined:{source}", nfev=int(fit.nfev), success=bool(fit.success))
            if feasible and np.isfinite(value.J) else None)


def solve_g0_v4(batch: CandidateBatch, *, deadline=None):
    """Rank all permutations by v2, then locally refine the fixed beam by v2.

    Retain only completed feasible fits; a timeout never turns into a confirmation.
    """
    if not isinstance(batch, CandidateBatch) or len(batch.ids_a) not in SUPPORTED_N or len(batch.ids_a) != len(batch.ids_b):
        raise ValueError("Expected an admitted v4 CandidateBatch")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    start = time.monotonic()
    stop = min(start + BUDGET_S, deadline) if deadline is not None else start + BUDGET_S
    n = len(batch.ids_a)
    ranked, fits, seed_rows = [], [], []
    mappings_started, mappings_completed, fit_attempts, fit_errors = 0, 0, 0, 0
    timed_out = False
    phase = "ranking"
    try:
        for mapping in permutations(range(n)):
            _check(stop)
            observations = batch.observations(mapping)
            E, _ = linear_essential_seed(observations)
            rank_cost = objective_v2(E, observations).J
            if not math.isfinite(rank_cost):
                raise ValueError("Non-finite ranking cost")
            ranked.append((rank_cost, mapping))
        phase = "refinement"
        ranked.sort()
        for rank_cost, mapping in ranked[:BEAM_WIDTH]:
            _check(stop)
            mappings_started += 1
            observations = batch.observations(mapping)
            seeds, seed_info = pose_seeds(observations, input_hash=batch.input_hash, global_seed=SEED,
                                         seed_family=METHOD, five_point_subsets=FIVE_POINT_SUBSETS, deadline=stop)
            if seed_info["timed_out"]:
                raise DeadlineExceeded
            seed_rows.append({"mapping_columns": list(mapping), "rank_J": rank_cost,
                              "linear_rank": (seed_info["linear"] or {}).get("rank"),
                              "five_point_subsets": seed_info["five_point_subsets"], "roots": seed_info["five_point_roots"],
                              "seed_count": len(seeds)})
            pool = []
            for i, (R, t, source) in enumerate(seeds):
                _check(stop)
                value, feasible, depth = _evaluate(R, t, observations)
                if math.isfinite(value.J):
                    pool.append((not feasible, value.J, i, _pose_row(R, t, value, depth, source)))
            mapping_fits = []
            for nonpositive, _, i, initial in sorted(pool)[:REFINE_SEEDS]:
                _check(stop)
                R, t, source = seeds[i]
                if not nonpositive:
                    mapping_fits.append(initial)
                fit_attempts += 1
                try:
                    row = _refine(R, t, observations, source, stop)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    fit_errors += 1
                    continue
                if row is not None:
                    mapping_fits.append(row)
            if mapping_fits:
                best = min(mapping_fits, key=lambda row: row["J"])
                fits.append((best["J"], mapping, best))
            mappings_completed += 1
        phase = "complete"
    except DeadlineExceeded:
        timed_out = True

    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    return {"scene_id": batch.scene_id, "input_hash": batch.input_hash,
            "method": METHOD, "objective_version": VERSION, "confirmation_policy": "candidate_only",
            "state": "candidate_only" if fits else "undetermined",
            "reason_codes": (["SOLVER_TIMEOUT"] if timed_out else []) + ([] if fits else ["NO_FEASIBLE_CANDIDATE"]),
            "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            "J": best.get("J"), "q": best.get("q"), "pose": best.get("pose"),
            "top2_gap": fits[1][0] - fits[0][0] if len(fits) > 1 else None,
            "elapsed_s": time.monotonic() - start,
            "diagnostics": {"timed_out": timed_out, "last_phase": phase, "mappings_possible": math.factorial(n),
                            "mappings_ranked": len(ranked), "mappings_started": mappings_started,
                            "mappings_completed": mappings_completed, "feasible_mappings": len(fits),
                            "refinement_attempts": fit_attempts, "refinement_errors": fit_errors,
                            "mapping_seeds": seed_rows,
                            "candidates": [{"mapping_columns": list(m), **row} for _, m, row in fits]}}
