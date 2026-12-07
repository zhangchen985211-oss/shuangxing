"""Paired Huber refinement with the frozen L2 pose as a same-map seed.

This development candidate keeps the original Huber solver intact. It accepts
only completed candidates whose unchanged objective_v2 q is within the
project's existing q<=10 gate, and uses the matching frozen L2 candidate pose
as an extra deterministic Huber-refinement start.
"""

from __future__ import annotations

import math
import time

import numpy as np

from dualstar.baselines import g0_v4_huber as huber
from dualstar.baselines import g0_v4_uniform_refit as l2_solver
from dualstar.geometry.refinement import linear_essential_seed
from dualstar.geometry.objective_v2 import residual_components
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

METHOD = "g0-v4-huber-paired-l2-seed-qguard-v1"
Q_MAX = 10.0
BEAM_WIDTH = huber.BEAM_WIDTH
BUDGET_S = huber.BUDGET_S


def configuration():
    return {
        **huber.configuration(),
        "method": METHOD,
        "paired_l2_method": l2_solver.METHOD,
        "initializer": "same_mapping_frozen_l2_candidate_pose",
        "candidate_rule": "preserve_feasible_l2_seed_and_huber_refits_with_objective_v2_q<=10",
        "candidate_selection": "minimum_huber_J_then_objective_v2_J_then_mapping_columns",
        "q_max": Q_MAX,
        "baseline_mapping_policy": "ensure_best_l2_mapping_is_in_huber_beam",
        "timeout_policy": "discard_all_candidates_if_either_search_phase_times_out",
    }


def _mapping_from_ids(batch, pairs):
    if not isinstance(pairs, list) or len(pairs) != len(batch.ids_a):
        raise ValueError("Invalid paired L2 prediction mapping")
    if any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs):
        raise ValueError("Invalid paired L2 prediction mapping row")
    id_to_column = {track_id: column for column, track_id in enumerate(batch.ids_b)}
    if [pair[0] for pair in pairs] != list(batch.ids_a):
        raise ValueError("Paired L2 prediction does not follow the batch A track order")
    try:
        mapping = tuple(id_to_column[pair[1]] for pair in pairs)
    except (KeyError, TypeError) as exc:
        raise ValueError("Paired L2 prediction references an unknown B track") from exc
    if sorted(mapping) != list(range(len(batch.ids_b))):
        raise ValueError("Paired L2 prediction is not a complete bijection")
    return mapping


def _baseline_seeds(batch, prediction):
    if (not isinstance(prediction, dict)
            or prediction.get("method") != l2_solver.METHOD
            or prediction.get("scene_id") != batch.scene_id
            or prediction.get("input_hash") != batch.input_hash):
        raise ValueError("Expected the frozen L2 prediction bound to this exact candidate batch")

    seeds = {}
    diagnostics = prediction.get("diagnostics", {})
    rows = diagnostics.get("candidates", []) if isinstance(diagnostics, dict) else []
    if not isinstance(rows, list):
        raise ValueError("Invalid paired L2 candidate diagnostics")

    for row in rows:
        if not isinstance(row, dict) or row.get("pose") is None:
            continue
        mapping = row.get("mapping_columns")
        if (not isinstance(mapping, list) or len(mapping) != len(batch.ids_a)
                or any(type(column) is not int for column in mapping)
                or sorted(mapping) != list(range(len(batch.ids_b)))):
            raise ValueError("Invalid mapping in paired L2 candidate diagnostics")
        mapping = tuple(mapping)
        pose = row["pose"]
        rotation = np.asarray(pose.get("R"), dtype=float)
        translation = np.asarray(pose.get("t"), dtype=float)
        if (rotation.shape != (3, 3) or translation.shape != (3,)
                or not np.isfinite(rotation).all() or not np.isfinite(translation).all()):
            raise ValueError("Invalid pose in paired L2 candidate diagnostics")
        current = seeds.get(mapping)
        if current is None or float(row.get("J", math.inf)) < float(current.get("J", math.inf)):
            seeds[mapping] = {"R": rotation, "t": translation, "source": "paired_l2_candidate"}

    # Include the published incumbent even when a producer omitted it from its
    # per-mapping diagnostics. Its mapping is also protected in the Huber beam.
    if prediction.get("state") == "candidate_only" and prediction.get("pose") is not None:
        mapping = _mapping_from_ids(batch, prediction.get("predicted_mapping"))
        pose = prediction["pose"]
        rotation = np.asarray(pose.get("R"), dtype=float)
        translation = np.asarray(pose.get("t"), dtype=float)
        if (rotation.shape != (3, 3) or translation.shape != (3,)
                or not np.isfinite(rotation).all() or not np.isfinite(translation).all()):
            raise ValueError("Invalid pose in paired L2 incumbent")
        seeds.setdefault(mapping, {"R": rotation, "t": translation, "source": "paired_l2_incumbent"})
    return seeds


def _rank_cost(batch, mapping):
    observations = batch.observations(mapping)
    matrix, _ = linear_essential_seed(observations)
    return huber.huber_J(residual_components(matrix, observations)[2])


def _empty(batch, started, diagnostics, timed_out):
    diagnostics["timed_out"] = timed_out
    diagnostics["candidates"] = []
    diagnostics["q_feasible_mappings"] = 0
    reasons = ["SOLVER_TIMEOUT"] if timed_out else []
    reasons.append("NO_Q_FEASIBLE_CANDIDATE")
    return {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": METHOD,
        "objective_version": "objective_v2_whitened_residuals+huber",
        "confirmation_policy": "candidate_only",
        "state": "undetermined",
        "reason_codes": reasons,
        "predicted_mapping": [],
        "J": None,
        "q": None,
        "robust_J": None,
        "robust_delta": huber.DELTA,
        "q_max": Q_MAX,
        "pose": None,
        "top2_gap": None,
        "elapsed_s": time.monotonic() - started,
        "diagnostics": diagnostics,
    }


def solve(batch: CandidateBatch, baseline_prediction: dict, *, deadline=None):
    """Refine the frozen L2 candidates with Huber while enforcing the fixed q gate.

    Both ranking and same-mapping robust refits must finish inside the shared
    deadline. If either phase times out, all partial candidates are discarded.
    """
    if (not isinstance(batch, CandidateBatch) or len(batch.ids_a) not in SUPPORTED_N
            or len(batch.ids_a) != len(batch.ids_b)):
        raise ValueError("Expected an admitted v4 CandidateBatch")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    baseline_seeds = _baseline_seeds(batch, baseline_prediction)
    started = time.monotonic()
    stop = min(started + BUDGET_S, deadline) if deadline is not None else started + BUDGET_S
    diagnostics = {
        "loss": huber.LOSS,
        "delta": huber.DELTA,
        "q_max": Q_MAX,
        "paired_l2_method": l2_solver.METHOD,
        "timed_out": False,
        "last_phase": "huber_ranking_and_refinement",
        "mappings_possible": math.factorial(len(batch.ids_a)),
        "baseline_seed_mappings": len(baseline_seeds),
        "baseline_seed_mappings_in_beam": 0,
        "baseline_warm_refinement_attempts": 0,
        "baseline_warm_refinement_errors": 0,
        "ranked_beam": [],
        "initial_huber": None,
        "candidates": [],
    }
    try:
        initial = huber.solve(batch, deadline=stop)
        diagnostics["initial_huber"] = {
            "state": initial.get("state"),
            "reason_codes": initial.get("reason_codes"),
            "predicted_mapping": initial.get("predicted_mapping"),
            "J": initial.get("J"),
            "q": initial.get("q"),
            "robust_J": initial.get("robust_J"),
            "timed_out": initial.get("diagnostics", {}).get("timed_out", False),
        }
        if initial.get("diagnostics", {}).get("timed_out"):
            diagnostics["ranked_beam"] = initial.get("diagnostics", {}).get("ranked_beam", [])
            return _empty(batch, started, diagnostics, timed_out=True)

        beam_rows = initial.get("diagnostics", {}).get("ranked_beam", [])
        beam = {tuple(row["mapping_columns"]): float(row["rank_huber_J"]) for row in beam_rows}
        incumbent_mapping = None
        if baseline_prediction.get("state") == "candidate_only" and baseline_prediction.get("predicted_mapping"):
            incumbent_mapping = _mapping_from_ids(batch, baseline_prediction["predicted_mapping"])
            if incumbent_mapping not in beam:
                beam[incumbent_mapping] = _rank_cost(batch, incumbent_mapping)
                if len(beam) > BEAM_WIDTH:
                    replaceable = [mapping for mapping in beam if mapping != incumbent_mapping]
                    worst = max(replaceable, key=lambda mapping: (beam[mapping], mapping))
                    del beam[worst]
                if incumbent_mapping not in beam:
                    raise ValueError("Could not retain the paired L2 incumbent in the Huber beam")

        diagnostics["ranked_beam"] = [
            {"mapping_columns": list(mapping), "rank_huber_J": cost}
            for mapping, cost in sorted(beam.items(), key=lambda item: (item[1], item[0]))
        ]
        diagnostics["baseline_seed_mappings_in_beam"] = sum(mapping in beam for mapping in baseline_seeds)

        by_mapping = {}

        def consider(mapping, row):
            if (row is None or not row.get("feasible") or row.get("q") is None
                    or not math.isfinite(float(row["q"])) or float(row["q"]) > Q_MAX):
                return
            current = by_mapping.get(mapping)
            key = (float(row["robust_J"]), float(row["J"]), str(row.get("source", "")))
            if current is None or key < current[0]:
                by_mapping[mapping] = (key, row)

        for row in initial.get("diagnostics", {}).get("candidates", []):
            mapping = tuple(row["mapping_columns"])
            if mapping in beam:
                consider(mapping, row)

        for mapping, cost in sorted(beam.items(), key=lambda item: (item[1], item[0])):
            huber.base._check(stop)
            seed = baseline_seeds.get(mapping)
            if seed is None:
                continue
            observations = batch.observations(mapping)
            initial_row = huber._row(seed["R"], seed["t"], observations, seed["source"])
            consider(mapping, initial_row)
            diagnostics["baseline_warm_refinement_attempts"] += 1
            try:
                fit = huber._refine(seed["R"], seed["t"], observations,
                                    f"{seed['source']}:{mapping}", stop)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
                diagnostics["baseline_warm_refinement_errors"] += 1
                continue
            consider(mapping, fit)

        huber.base._check(stop)
        fits = [(key, mapping, row) for mapping, (key, row) in by_mapping.items()]
        fits.sort(key=lambda item: (item[0], item[1]))
        diagnostics.update(
            last_phase="complete",
            q_feasible_mappings=len(fits),
            candidates=[{"mapping_columns": list(mapping), **row} for _, mapping, row in fits],
        )
    except huber.base.DeadlineExceeded:
        return _empty(batch, started, diagnostics, timed_out=True)

    if not fits:
        return _empty(batch, started, diagnostics, timed_out=False)
    best = fits[0][2]
    mapping = fits[0][1]
    return {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": METHOD,
        "objective_version": "objective_v2_whitened_residuals+huber",
        "confirmation_policy": "candidate_only",
        "state": "candidate_only",
        "reason_codes": [],
        "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
        "J": best["J"],
        "q": best["q"],
        "robust_J": best["robust_J"],
        "robust_delta": huber.DELTA,
        "q_max": Q_MAX,
        "pose": best["pose"],
        "top2_gap": fits[1][2]["robust_J"] - best["robust_J"] if len(fits) > 1 else None,
        "q_gate": {"applied": True, "accepted": True, "q": best["q"],
                   "q_max": Q_MAX, "reason": "Q_WITHIN_LIMIT"},
        "elapsed_s": time.monotonic() - started,
        "diagnostics": diagnostics,
    }
