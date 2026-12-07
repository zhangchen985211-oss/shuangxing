"""Epoch-vote-v1 baseline.

Each epoch gets an independent public-only mapping search.  The retained
mapping sets vote on explicit A/B tracklet columns, then a shared all-epoch
refinement checks the aggregate mapping.  A vote winner is always a candidate;
the implementation never turns a vote gap into a confirmation.
"""

from __future__ import annotations

import itertools
import hashlib
import math
import time
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from dualstar.geometry.objective import observations_for_mapping
from dualstar.geometry.refinement import fit_mapping
from dualstar.schema import TrackletBatch

from .g0 import _candidate_row, _ranking_score, _json_safe


METHOD_ID = "epoch-vote-v1"


def _epoch_batch(batch: TrackletBatch, epoch: int) -> TrackletBatch:
    return replace(
        batch,
        epochs=batch.epochs[epoch:epoch + 1],
        times_a_s=batch.times_a_s[epoch:epoch + 1],
        times_b_s=batch.times_b_s[epoch:epoch + 1],
        bearing_a=batch.bearing_a[epoch:epoch + 1],
        bearing_b=batch.bearing_b[epoch:epoch + 1],
        valid_a=batch.valid_a[epoch:epoch + 1],
        valid_b=batch.valid_b[epoch:epoch + 1],
        sigma_a_rad=batch.sigma_a_rad[epoch:epoch + 1],
        sigma_b_rad=batch.sigma_b_rad[epoch:epoch + 1],
        scene_id=f"{batch.scene_id}:epoch{epoch}",
        input_hash=hashlib.sha256(f"{batch.input_hash}|epoch={epoch}".encode()).hexdigest(),
    )


def _fit_epoch(batch: TrackletBatch, mapping: tuple[int, ...], *, seed: int,
               five_point_subsets: int, max_nfev: int, seed_family: str,
               ftol: float, xtol: float, gtol: float, v_floor: float,
               deadline: float) -> tuple[dict, dict]:
    observations = observations_for_mapping(batch, mapping)
    feasible, any_pose, diagnostics = fit_mapping(
        observations, input_hash=batch.input_hash, global_seed=seed,
        seed_family=seed_family, five_point_subsets=five_point_subsets,
        max_nfev=max_nfev, ftol=ftol, xtol=xtol, gtol=gtol,
        v_floor=v_floor, deadline=deadline,
    )
    return _candidate_row(mapping, feasible, any_pose), diagnostics


def _epoch_candidates(batch: TrackletBatch, *, seed: int, budget_s: float,
                      beam_width: int, five_point_subsets: int, max_nfev: int,
                      seed_family: str, ftol: float, xtol: float, gtol: float,
                      v_floor: float) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + budget_s
    n = batch.n_a
    if n not in (5, 6, 7, 8):
        return {"state": "undetermined", "reason_codes": ["N_UNSUPPORTED"],
                "candidates": [], "diagnostics": {"completion_state": "unsupported"}}
    observations = observations_for_mapping(batch, tuple(range(n)))
    ranked = []
    for mapping in itertools.permutations(range(n)):
        if time.monotonic() >= deadline:
            break
        try:
            score, ranking = _ranking_score(batch, tuple(mapping), v_floor, prepared=observations)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            score, ranking = float("inf"), {"error": str(exc)}
        ranked.append((score, tuple(mapping), ranking))
    ranked.sort(key=lambda item: (item[0], item[1]))
    total = math.factorial(n)
    selected = ranked if n <= 6 else ranked[:beam_width]
    rows, fits = [], []
    timed_out = len(ranked) < total
    for _, mapping, ranking in selected:
        if time.monotonic() >= deadline:
            timed_out = True
            break
        row, fit = _fit_epoch(
            batch, mapping, seed=seed, five_point_subsets=five_point_subsets,
            max_nfev=max_nfev, seed_family=seed_family, ftol=ftol, xtol=xtol,
            gtol=gtol, v_floor=v_floor, deadline=deadline,
        )
        row["ranking"] = ranking
        fits.append({"mapping_columns": list(mapping), **fit})
        if row.get("feasible") and row.get("J") is not None:
            rows.append(row)
        if fit.get("timed_out"):
            timed_out = True
            break
    planned = total if n <= 6 else min(beam_width, total)
    completed = sum(bool(fit.get("completed")) for fit in fits)
    incomplete = len(ranked) < total or completed < planned
    reasons = (["REFERENCE_INCOMPLETE"] if incomplete else []) + (["TIMEOUT"] if timed_out else [])
    completion_state = "beam_complete" if n > 6 and not incomplete else ("incomplete" if incomplete else "complete")
    if not rows:
        return {
            "state": "undetermined", "reason_codes": ["NO_FEASIBLE_CANDIDATE"] + reasons,
            "candidates": [], "diagnostics": {"mappings_ranked": len(ranked), "mappings_total": total,
                                                   "mappings_started": len(fits), "planned_fits": planned,
                                                   "mappings_completed": completed, "fit_attempts": fits,
                                                   "completion_state": completion_state},
        }
    best_j = min(float(row["J"]) for row in rows)
    return {
        "state": "candidate_match", "reason_codes": reasons,
        "candidates": rows, "best_J": best_j,
        "diagnostics": {"mappings_ranked": len(ranked), "mappings_total": total,
                         "mappings_started": len(fits), "planned_fits": planned,
                         "mappings_completed": completed, "fit_attempts": fits,
                         "candidate_count": len(rows),
                         "completion_state": completion_state},
    }


def _max_vote(votes: np.ndarray, *, banned: tuple[int, int] | None = None) -> tuple[float, tuple[int, ...]]:
    weights = votes.copy()
    if banned is not None:
        weights[banned] = -np.inf
    rows, cols = linear_sum_assignment(-weights)
    mapping = [-1] * votes.shape[0]
    for row, col in zip(rows, cols):
        mapping[int(row)] = int(col)
    if any(col < 0 or not np.isfinite(weights[row, col]) for row, col in enumerate(mapping)):
        return -float("inf"), tuple(mapping)
    return float(sum(votes[row, col] for row, col in enumerate(mapping))), tuple(mapping)


def solve_epoch_vote(
    batch: TrackletBatch, *, seed: int = 20261117, budget_s: float = 60.0,
    beam_width: int = 128, five_point_subsets: int = 1, max_nfev: int = 200,
    delta_vote: float = 1.0, seed_family: str = "shared_mapping_fit_v1",
    ftol: float = 1e-10, xtol: float = 1e-10, gtol: float = 1e-10,
    v_floor: float = 1e-24,
) -> dict[str, Any]:
    """Run Epoch-vote-v1 with a shared scene budget."""
    started = time.monotonic()
    if not np.isfinite(budget_s) or budget_s < 0 or not np.isfinite(delta_vote) or delta_vote < 0:
        raise ValueError("budget_s and delta_vote must be finite and nonnegative")
    for key, value, minimum in (("beam_width", beam_width, 1), ("five_point_subsets", five_point_subsets, 0), ("max_nfev", max_nfev, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {key}")
    if type(seed) is not int or not isinstance(seed_family, str) or not seed_family:
        raise ValueError("Invalid shared seed configuration")
    if not np.isfinite(v_floor) or v_floor <= 0:
        raise ValueError("v_floor must be finite and positive")
    for tolerance in (ftol, xtol, gtol):
        if not np.isfinite(tolerance) or tolerance <= np.finfo(float).eps:
            raise ValueError("Refinement tolerances must exceed machine epsilon")
    base = {"scene_id": batch.scene_id, "method": METHOD_ID, "state": "undetermined",
            "confirmation_policy": "candidate_only", "predicted_mapping": [],
            "objective_version": "objective_v1", "J": None, "q": None, "pose": None,
            "discrete_exhaustive": False, "reason_codes": [], "mappings_total": math.factorial(batch.n_a),
            "mappings_refined": 0, "elapsed_s": 0.0}
    reasons = batch.core_reasons(n_supported=(5, 6, 7, 8), k_supported=(1, 2, 3))
    if reasons:
        return {**base, "reason_codes": reasons, "diagnostics": {"completion_state": "invalid_input"},
                "elapsed_s": time.monotonic()-started}

    per_epoch = []
    for epoch in range(batch.k):
        remaining = max(0., budget_s * 0.8 - (time.monotonic() - started))
        allocation = min(budget_s * 0.8 / batch.k, remaining)
        per_epoch.append(_epoch_candidates(
            _epoch_batch(batch, epoch), seed=seed, budget_s=allocation,
            beam_width=beam_width, five_point_subsets=five_point_subsets,
            max_nfev=max_nfev, seed_family=seed_family, ftol=ftol, xtol=xtol,
            gtol=gtol, v_floor=v_floor,
        ))
    n = batch.n_a
    votes = np.zeros((n, n), dtype=float)
    retained = []
    for epoch, result in enumerate(per_epoch):
        candidates = [row for row in result["candidates"] if row.get("J") is not None]
        if not candidates:
            retained.append({"epoch": epoch, "mapping_columns": [], "reason": result.get("reason_codes", ["NO_FEASIBLE_CANDIDATE"])})
            continue
        best = min(float(row["J"]) for row in candidates)
        kept = [row for row in candidates if float(row["J"]) <= best + delta_vote]
        for row in kept:
            for a, b in enumerate(row["mapping_columns"]):
                votes[a, b] += 1. / len(kept)
        retained.append({"epoch": epoch, "mapping_columns": [row["mapping_columns"] for row in kept],
                         "best_J": best, "candidate_count": len(kept)})
    if not np.any(votes):
        return {**base,
                "reason_codes": list(dict.fromkeys(["NO_EPOCH_CANDIDATES", "EPOCH_INCOMPLETE"] +
                                                    (["TIMEOUT"] if any("TIMEOUT" in r.get("reason_codes", []) for r in per_epoch) else []))),
                "per_epoch": per_epoch,
                "vote_matrix": votes.tolist(), "retained": retained,
                "elapsed_s": time.monotonic() - started}
    best_vote, mapping = _max_vote(votes)
    alternatives = [_max_vote(votes, banned=(row, mapping[row]))[0] for row in range(n)]
    second = max(alternatives) if alternatives else -float("inf")
    vote_gap = best_vote - second if np.isfinite(second) else None
    tied_mappings = []
    tie_scan_complete = True
    tie_scan_deadline = started + budget_s * 0.9
    for alternative in itertools.permutations(range(n)):
        if time.monotonic() >= tie_scan_deadline:
            tie_scan_complete = False
            break
        score = sum(votes[i, j] for i, j in enumerate(alternative))
        if abs(score - best_vote) <= 1e-10:
            tied_mappings.append(list(alternative))
    if tie_scan_complete and tied_mappings:
        # Make the diagnostic representative independent of assignment-solver tie behavior.
        mapping = tuple(min(tuple(row) for row in tied_mappings))
    observations = observations_for_mapping(batch, mapping)
    feasible, _, shared_diagnostics = fit_mapping(
        observations, input_hash=batch.input_hash, global_seed=seed,
        seed_family=seed_family, five_point_subsets=five_point_subsets,
        max_nfev=max_nfev, ftol=ftol, xtol=xtol, gtol=gtol,
        v_floor=v_floor, deadline=started + budget_s,
    )
    pose = feasible
    predicted = [[int(batch.tracklet_ids_a[a]), int(batch.tracklet_ids_b[b])] for a, b in enumerate(mapping)]
    result = {
        **base, "state": "candidate_match" if pose else "undetermined",
        "confirmation_policy": "candidate_only", "predicted_mapping": predicted if pose else [],
        "objective_version": "objective_v1", "J": float(pose.objective.J) if pose and pose.objective else None,
        "q": float(pose.objective.q) if pose and pose.objective and pose.objective.q is not None else None,
        "pose": {"R": pose.rotation.tolist(), "t": pose.translation.tolist()} if pose else None,
        "reason_codes": (["NO_SHARED_FEASIBLE_POSE"] if not pose else []) +
                        (["EPOCH_INCOMPLETE"] if any(r.get("reason_codes") for r in per_epoch) else []) +
                        (["SHARED_REFINEMENT_INCOMPLETE"] if not shared_diagnostics.get("completed") else []) +
                        (["VOTE_TIE"] if vote_gap is not None and vote_gap <= 1e-10 else []) +
                        (["VOTE_TIE_SCAN_INCOMPLETE"] if not tie_scan_complete else []) +
                        (["TIMEOUT"] if (time.monotonic() >= started + budget_s
                                         or any("TIMEOUT" in r.get("reason_codes", []) for r in per_epoch)
                                         or shared_diagnostics.get("timed_out", False)) else []),
        "elapsed_s": time.monotonic() - started,
        "per_epoch": per_epoch, "retained": retained, "vote_matrix": votes.tolist(),
        "vote_gap": vote_gap, "best_vote": best_vote, "second_vote": second if np.isfinite(second) else None,
        "mapping_columns": list(mapping), "shared_fit": shared_diagnostics,
        "tied_vote_mappings": tied_mappings, "vote_tie_scan_complete": tie_scan_complete,
        "diagnostics": {"delta_vote": delta_vote, "seed_family": seed_family,
                        "confirmation_policy": "candidate_only", "continuous_global_certificate": False},
    }
    result["mappings_refined"] = sum(r["diagnostics"].get("mappings_started", 0) for r in per_epoch)
    result["diagnostics"]["completion_state"] = "incomplete" if result["reason_codes"] else "complete"
    return _json_safe(result)

