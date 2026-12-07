"""Candidate-only V4 solver using a fixed Huber loss on whitened residuals.

The original objective_v2 J/q remain available as diagnostics and for the
existing q gate. Huber is used only to rank mappings and refine poses.
"""

from __future__ import annotations

from itertools import permutations
import math
import time

import numpy as np
from scipy.optimize import least_squares

from dualstar.baselines import g0_v4 as base
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective_v2 import objective_v2, residual_components
from dualstar.geometry.refinement import linear_essential_seed, pose_seeds
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

METHOD = "g0-v4-huber-local-refit-v1"
LOSS = "huber_on_objective_v2_whitened_residuals"
DELTA = 1.345
BEAM_WIDTH = base.BEAM_WIDTH
REFINE_SEEDS = base.REFINE_SEEDS
FIVE_POINT_SUBSETS = base.FIVE_POINT_SUBSETS
MAX_NFEV = base.MAX_NFEV
TOL = base.TOL
BUDGET_S = base.BUDGET_S


def configuration():
    return {
        "method": METHOD,
        "objective_version": "objective_v2_whitened_residuals+huber",
        "base_objective_version": "objective_v2",
        "loss": LOSS,
        "delta": DELTA,
        "delta_units": "standardized_whitened_residual_sigma",
        "mapping_ranking": "all_permutations_linear_essential_seed_then_huber_J",
        "beam_width": BEAM_WIDTH,
        "five_point_subsets": FIVE_POINT_SUBSETS,
        "refine_seeds": REFINE_SEEDS,
        "max_nfev": MAX_NFEV,
        "ftol": TOL,
        "xtol": TOL,
        "gtol": TOL,
        "budget_s": BUDGET_S,
        "seed": base.SEED,
        "seed_family": base.METHOD,
        "refinement": "so3_s2_local_trf_2point_huber",
        "positive_depth_check": True,
        "timeout_policy": "discard_partial_search_and_return_undetermined",
        "reported_J_q": "unmodified_objective_v2_at_huber_selected_pose",
    }


def huber_J(white_residuals, delta=DELTA):
    """Return a squared-scale Huber cost equal to sum(r**2) inside delta."""
    residuals = np.asarray(white_residuals, dtype=float)
    if residuals.size == 0 or not np.isfinite(residuals).all():
        raise ValueError("Expected non-empty finite whitened residuals")
    if type(delta) not in (int, float) or not math.isfinite(delta) or delta <= 0:
        raise ValueError("Expected a positive finite Huber delta")
    absolute = np.abs(residuals)
    outliers = absolute > delta
    costs = np.empty_like(absolute)
    costs[outliers] = 2.0 * delta * absolute[outliers] - delta * delta
    costs[~outliers] = residuals[~outliers] * residuals[~outliers]
    value = float(np.sum(costs))
    if not math.isfinite(value):
        raise ValueError("Non-finite Huber objective")
    return value


def _row(rotation, translation, observations, source, *, nfev=0, success=True):
    essential = essential_from_pose(rotation, translation)
    l2 = objective_v2(essential, observations)
    robust = huber_J(residual_components(essential, observations)[2])
    _, feasible, depth = base._evaluate(rotation, translation, observations)
    # _evaluate returns the same L2 feasibility check; retain its diagnostics.
    if not math.isfinite(l2.J) or not math.isfinite(robust):
        raise ValueError("Non-finite candidate objective")
    return {
        "pose": {"R": rotation.tolist(), "t": translation.tolist()},
        "J": l2.J,
        "q": l2.q,
        "robust_J": robust,
        "source": source,
        "nfev": nfev,
        "local_stop_success": success,
        "depth": depth,
        "feasible": feasible,
    }


def _rankings(batch, stop):
    """Rank every mapping by Huber cost of the same linear essential seed."""
    for mapping in permutations(range(len(batch.ids_a))):
        base._check(stop)
        observations = batch.observations(mapping)
        matrix, _ = linear_essential_seed(observations)
        robust = huber_J(residual_components(matrix, observations)[2])
        if not math.isfinite(robust):
            raise ValueError("Non-finite Huber ranking cost")
        yield robust, mapping


def _refine(rotation, translation, observations, source, stop):
    basis = base.tangent_basis(translation)

    def residual(parameters):
        base._check(stop)
        fitted_rotation, fitted_translation = base._pose(parameters, rotation, translation, basis)
        return residual_components(essential_from_pose(fitted_rotation, fitted_translation), observations)[2]

    fit = least_squares(
        residual,
        np.zeros(5),
        method="trf",
        jac="2-point",
        loss="huber",
        f_scale=DELTA,
        max_nfev=MAX_NFEV,
        ftol=TOL,
        xtol=TOL,
        gtol=TOL,
    )
    base._check(stop)
    fitted_rotation, fitted_translation = base._pose(fit.x, rotation, translation, basis)
    row = _row(fitted_rotation, fitted_translation, observations, f"refined:{source}",
               nfev=int(fit.nfev), success=bool(fit.success))
    return row if row["feasible"] else None


def _fit_mapping(batch, mapping, rank_cost, stop, diagnostics):
    observations = batch.observations(mapping)
    seeds, info = pose_seeds(
        observations,
        input_hash=batch.input_hash,
        global_seed=base.SEED,
        seed_family=base.METHOD,
        five_point_subsets=FIVE_POINT_SUBSETS,
        deadline=stop,
    )
    if info["timed_out"]:
        raise base.DeadlineExceeded
    diagnostics["mapping_seeds"].append({
        "mapping_columns": list(mapping),
        "rank_huber_J": rank_cost,
        "linear_rank": (info["linear"] or {}).get("rank"),
        "five_point_subsets": info["five_point_subsets"],
        "roots": info["five_point_roots"],
        "seed_count": len(seeds),
        "subset_indices": [row["subset"] for row in info["virtual_cameras"]],
    })

    pool = []
    for index, (rotation, translation, source) in enumerate(seeds):
        base._check(stop)
        row = _row(rotation, translation, observations, source)
        pool.append((not row["feasible"], row["robust_J"], index, row))

    fits = []
    for nonpositive, _, index, initial in sorted(pool)[:REFINE_SEEDS]:
        base._check(stop)
        if not nonpositive:
            fits.append(initial)
        diagnostics["refinement_attempts"] += 1
        try:
            fit = _refine(*seeds[index][:2], observations, seeds[index][2], stop)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            diagnostics["refinement_errors"] += 1
            continue
        if fit is not None:
            fits.append(fit)
    return min(fits, key=lambda row: (row["robust_J"], row["J"]), default=None)


def _empty_result(batch, started, diagnostics, timed_out):
    diagnostics["timed_out"] = timed_out
    diagnostics["candidates"] = []
    diagnostics["feasible_mappings"] = 0
    return {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": METHOD,
        "objective_version": "objective_v2_whitened_residuals+huber",
        "confirmation_policy": "candidate_only",
        "state": "undetermined",
        "reason_codes": ["SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"] if timed_out
        else ["NO_FEASIBLE_CANDIDATE"],
        "predicted_mapping": [],
        "J": None,
        "q": None,
        "robust_J": None,
        "robust_delta": DELTA,
        "pose": None,
        "top2_gap": None,
        "elapsed_s": time.monotonic() - started,
        "diagnostics": diagnostics,
    }


def solve(batch: CandidateBatch, *, deadline=None):
    """Rank and refine complete bijections using Huber; preserve L2 J/q output.

    Any timeout discards all partial work so an unfinished beam cannot be
    admitted as a completed candidate.
    """
    if not isinstance(batch, CandidateBatch) or len(batch.ids_a) not in SUPPORTED_N \
            or len(batch.ids_a) != len(batch.ids_b):
        raise ValueError("Expected an admitted v4 CandidateBatch")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    started = time.monotonic()
    stop = min(started + BUDGET_S, deadline) if deadline is not None else started + BUDGET_S
    n = len(batch.ids_a)
    diagnostics = {
        "loss": LOSS,
        "delta": DELTA,
        "timed_out": False,
        "last_phase": "ranking",
        "mappings_possible": math.factorial(n),
        "mappings_ranked": 0,
        "mappings_started": 0,
        "mappings_completed": 0,
        "refinement_attempts": 0,
        "refinement_errors": 0,
        "mapping_seeds": [],
        "rank_wall_s": None,
        "ranked_beam": [],
        "candidates": [],
    }
    ranked, fits, beam = [], [], []
    timed_out = False
    try:
        ranked.extend(_rankings(batch, stop))
        ranked.sort(key=lambda row: (row[0], row[1]))
        beam = ranked[:BEAM_WIDTH]
        diagnostics["mappings_ranked"] = len(ranked)
        diagnostics["rank_wall_s"] = time.monotonic() - started
        diagnostics["last_phase"] = "refinement"
        for rank_cost, mapping in beam:
            base._check(stop)
            diagnostics["mappings_started"] += 1
            fit = _fit_mapping(batch, mapping, rank_cost, stop, diagnostics)
            if fit is not None:
                fits.append((fit["robust_J"], mapping, fit))
            diagnostics["mappings_completed"] += 1
        diagnostics["last_phase"] = "complete"
    except base.DeadlineExceeded:
        timed_out = True

    if timed_out:
        # The robust beam's best mapping is unknown until every beam member is
        # evaluated; do not let partial results pass the outer q gate.
        diagnostics["mappings_ranked"] = len(ranked)
        diagnostics["ranked_beam"] = [
            {"mapping_columns": list(mapping), "rank_huber_J": cost}
            for cost, mapping in beam
        ]
        diagnostics["timed_out"] = True
        return _empty_result(batch, started, diagnostics, timed_out=True)

    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    diagnostics.update(
        feasible_mappings=len(fits),
        ranked_beam=[{"mapping_columns": list(candidate), "rank_huber_J": cost}
                     for cost, candidate in beam],
        candidates=[{"mapping_columns": list(candidate), **row}
                    for _, candidate, row in fits],
    )
    return {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": METHOD,
        "objective_version": "objective_v2_whitened_residuals+huber",
        "confirmation_policy": "candidate_only",
        "state": "candidate_only" if fits else "undetermined",
        "reason_codes": [] if fits else ["NO_FEASIBLE_CANDIDATE"],
        "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
        "J": best.get("J"),
        "q": best.get("q"),
        "robust_J": best.get("robust_J"),
        "robust_delta": DELTA,
        "pose": best.get("pose"),
        "top2_gap": fits[1][0] - fits[0][0] if len(fits) > 1 else None,
        "elapsed_s": time.monotonic() - started,
        "diagnostics": diagnostics,
    }
