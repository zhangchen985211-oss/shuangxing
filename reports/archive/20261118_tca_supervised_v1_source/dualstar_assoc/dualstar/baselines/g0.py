"""G0 numerical mapping search for the objective_v1 reference baseline.

This implementation enumerates assignments and performs local numerical
refinement. It is not a continuous-global solver or a matching certificate;
every returned state is candidate_only.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import replace
from typing import Sequence

import numpy as np

from dualstar.geometry.essential import project_essential
from dualstar.geometry.objective import (
    DEFAULT_V_FLOOR,
    PairedObservations,
    evaluate_objective,
    observations_for_mapping,
)
from dualstar.geometry.refinement import PoseCandidate, design_matrix, fit_mapping
from dualstar.schema import InputError, TrackletBatch


def _json_float(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _mapping_ids(batch: TrackletBatch, mapping: Sequence[int]) -> list[list[int]]:
    return [[int(a_id), int(batch.tracklet_ids_b[j])] for a_id, j in zip(batch.tracklet_ids_a, mapping)]


def _ranking_score(batch: TrackletBatch, mapping: tuple[int, ...], v_floor: float, *, prepared: PairedObservations | None = None) -> tuple[float, dict]:
    if prepared is None:
        observations = observations_for_mapping(batch, mapping)
    else:
        k, n = batch.k, batch.n_b
        observations = replace(
            prepared,
            bearing_b=prepared.bearing_b.reshape(k, n, 3)[:, mapping, :].reshape(-1, 3),
            sigma_b_rad=prepared.sigma_b_rad.reshape(k, n)[:, mapping].reshape(-1),
            tangent_b=prepared.tangent_b.reshape(k, n, 3, 2)[:, mapping, :, :].reshape(-1, 3, 2),
            mapping=mapping,
        )
    design = design_matrix(observations)
    _, singular_values, vh = np.linalg.svd(design, full_matrices=design.shape[0] < 9)
    E = project_essential(vh[-1].reshape((3, 3), order="F"))
    value = evaluate_objective(E, observations, v_floor=v_floor)
    return value.J, {
        "linear_singular_values": singular_values.tolist(),
        "linear_rank": int(np.sum(singular_values > max(float(singular_values[0]) * 1e-12, 1e-15))),
        "ranking_J": value.J,
    }


def _candidate_row(mapping: tuple[int, ...], feasible: PoseCandidate | None, any_pose: PoseCandidate | None) -> dict:
    candidate = feasible if feasible is not None else any_pose
    if candidate is None or candidate.objective is None:
        return {
            "mapping_columns": list(mapping),
            "J": None,
            "q": None,
            "feasible": False,
            "pose": None,
            "fit": None,
        }
    return {
        "mapping_columns": list(mapping),
        "J": float(candidate.objective.J),
        "q": _json_float(candidate.objective.q),
        "feasible": bool(candidate.feasible),
        "pose": {"R": candidate.rotation.tolist(), "t": candidate.translation.tolist()},
        "fit": {
            "source": candidate.source,
            "nfev": int(candidate.nfev),
            "success": bool(candidate.success),
            "diagnostics": candidate.diagnostics,
        },
    }


def _fit_one(
    batch: TrackletBatch,
    mapping: tuple[int, ...],
    *, seed: int,
    five_point_subsets: int,
    max_nfev: int,
    seed_family: str,
    ftol: float,
    xtol: float,
    gtol: float,
    v_floor: float,
    deadline: float,
) -> tuple[dict, dict]:
    observations = observations_for_mapping(batch, mapping)
    feasible, any_pose, diagnostics = fit_mapping(
        observations, input_hash=batch.input_hash, global_seed=seed,
        five_point_subsets=five_point_subsets, max_nfev=max_nfev,
        seed_family=seed_family, ftol=ftol, xtol=xtol, gtol=gtol,
        v_floor=v_floor, deadline=deadline,
    )
    return _candidate_row(mapping, feasible, any_pose), diagnostics


def _base_result(batch: TrackletBatch, mode: str, **kwargs) -> dict:
    method = "g0-exhaustive" if mode == "exhaustive" else "g0-beam"
    n = int(getattr(batch, "n_a", 0))
    return {
        "scene_id": str(getattr(batch, "scene_id", "")),
        "state": "undetermined",
        "confirmation_policy": "candidate_only",
        "predicted_mapping": [],
        "method": method,
        "objective_version": "objective_v1",
        "J": None,
        "q": None,
        "top2_gap": None,
        "elapsed_s": 0.0,
        "mappings_total": math.factorial(n) if n > 0 else 0,
        "mappings_refined": 0,
        "discrete_exhaustive": False,
        "reason_codes": [],
        "pose": None,
        "diagnostics": {
            "mode": mode,
            "mappings_possible": math.factorial(n) if n > 0 else 0,
            "mappings_ranked": 0,
            "mappings_started": 0,
            "mappings_completed": 0,
            "mappings_unstarted": math.factorial(n) if n > 0 else 0,
            "top2_gap_reference": "best feasible refined J per distinct mapping; no continuous-global bound",
            "completion_state": "not_started",
            **kwargs,
        },
    }


def solve_g0(
    batch: TrackletBatch,
    *,
    mode: str = "exhaustive",
    seed: int = 20261117,
    budget_s: float = 60.0,
    beam_width: int = 128,
    five_point_subsets: int = 16,
    max_nfev: int = 200,
    v_floor: float = DEFAULT_V_FLOOR,
    deadline: float | None = None,
    seed_family: str = "shared_mapping_fit_v1",
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
) -> dict:
    """Search public tracklet bearings and return a JSON-compatible candidate.

    ``deadline`` is an optional absolute ``time.monotonic()`` deadline. The
    effective stop is the earlier of it and ``budget_s``. Rankings, pose seeds,
    OpenCV calls, and least-squares work all consume this same wall-clock budget.
    ``mappings_total`` means the size of the discrete space; diagnostics report
    how many mappings were scored, started, completed, and left unstarted.
    """
    if mode not in {"exhaustive", "beam"}:
        raise ValueError("mode must be 'exhaustive' or 'beam'")
    if not np.isfinite(budget_s) or budget_s < 0:
        raise ValueError("budget_s must be finite and nonnegative")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(beam_width) is not int or beam_width <= 0:
        raise ValueError("beam_width must be a positive integer")
    if type(five_point_subsets) is not int or five_point_subsets < 0:
        raise ValueError("five_point_subsets must be a nonnegative integer")
    if type(max_nfev) is not int or max_nfev <= 0:
        raise ValueError("max_nfev must be a positive integer")
    if not np.isfinite(v_floor) or v_floor <= 0:
        raise ValueError("v_floor must be finite and positive")
    if deadline is not None and not np.isfinite(deadline):
        raise ValueError("deadline must be finite")
    if not isinstance(seed_family, str) or not seed_family:
        raise ValueError("seed_family must be a nonempty string")
    for name, value in (("ftol", ftol), ("xtol", xtol), ("gtol", gtol)):
        if not np.isfinite(value) or value <= np.finfo(float).eps:
            raise ValueError(f"{name} must be finite and exceed machine epsilon")

    started = time.monotonic()
    budget_deadline = started + budget_s
    stop_at = min(budget_deadline, deadline) if deadline is not None else budget_deadline
    result = _base_result(batch, mode, seed=seed, budget_s=float(budget_s), beam_width=beam_width)
    result["diagnostics"].update({
        "five_point_subsets_requested": five_point_subsets,
        "max_nfev": max_nfev,
        "seed_family": seed_family,
        "ftol": ftol,
        "xtol": xtol,
        "gtol": gtol,
        "v_floor": float(v_floor),
        "deadline_kind": "absolute_monotonic_and_budget" if deadline is not None else "budget_s",
    })
    n = batch.n_a
    if mode == "exhaustive" and n > 6:
        result["reason_codes"] = ["N_UNSUPPORTED"]
        result["diagnostics"]["completion_state"] = "unsupported"
        result["elapsed_s"] = time.monotonic() - started
        return result
    if n not in (5, 6, 7, 8):
        result["reason_codes"] = ["N_UNSUPPORTED"]
        result["diagnostics"]["completion_state"] = "unsupported"
        result["elapsed_s"] = time.monotonic() - started
        return result
    try:
        batch.require_core()
        ranking_observations = observations_for_mapping(batch, range(n))
    except InputError as exc:
        result["reason_codes"] = list(dict.fromkeys([item.strip() for item in str(exc).split(",") if item.strip()])) or [exc.reason]
        result["diagnostics"]["completion_state"] = "invalid_input"
        result["elapsed_s"] = time.monotonic() - started
        return result
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        result["reason_codes"] = ["SIGMA_POLICY_MISMATCH" if "SIGMA_POLICY_MISMATCH" in str(exc) else "INPUT_INVALID"]
        result["diagnostics"]["input_error"] = str(exc)
        result["diagnostics"]["completion_state"] = "invalid_input"
        result["elapsed_s"] = time.monotonic() - started
        return result

    total_possible = math.factorial(n)
    result["mappings_total"] = total_possible
    result["diagnostics"]["mappings_possible"] = total_possible
    fitted_rows: dict[tuple[int, ...], dict] = {}
    mapping_fit_diagnostics: dict[tuple[int, ...], dict] = {}
    timed_out = False
    # Both modes first compute the same deterministic linear ranking. This is
    # part of the timed method cost; exhaustive only differs by refining all
    # ranked mappings while beam refines the first ``beam_width``.
    ranked: list[tuple[float, tuple[int, ...], dict]] = []
    for mapping_raw in itertools.permutations(range(n)):
        if time.monotonic() >= stop_at:
            timed_out = True
            break
        mapping = tuple(mapping_raw)
        try:
            score, rank_diagnostics = _ranking_score(batch, mapping, v_floor, prepared=ranking_observations)
            ranked.append((score, mapping, rank_diagnostics))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            ranked.append((float("inf"), mapping, {"error": str(exc)}))
        result["diagnostics"]["mappings_ranked"] += 1
    ranking_complete = len(ranked) == total_possible
    ranked.sort(key=lambda item: (item[0], item[1]))
    result["diagnostics"]["ranking_complete"] = ranking_complete
    result["diagnostics"]["beam_candidates"] = len(ranked) if mode == "exhaustive" else min(beam_width, len(ranked))
    result["diagnostics"]["beam_cut"] = 0 if mode == "exhaustive" else max(0, total_possible - min(beam_width, total_possible))
    result["diagnostics"]["ranked_unselected"] = 0 if mode == "exhaustive" else max(0, len(ranked) - beam_width)
    selected = ranked if mode == "exhaustive" else ranked[:beam_width]
    for _, mapping, rank_diagnostics in selected:
        if time.monotonic() >= stop_at:
            timed_out = True
            break
        result["diagnostics"]["mappings_started"] += 1
        row, fit_diagnostics = _fit_one(
            batch, mapping, seed=seed, five_point_subsets=five_point_subsets,
            max_nfev=max_nfev, seed_family=seed_family,
            ftol=ftol, xtol=xtol, gtol=gtol,
            v_floor=v_floor, deadline=stop_at,
        )
        row["ranking"] = rank_diagnostics
        mapping_fit_diagnostics[mapping] = fit_diagnostics
        if fit_diagnostics.get("fits", 0) > 0:
            result["mappings_refined"] += 1
        if fit_diagnostics.get("timed_out"):
            timed_out = True
        elif fit_diagnostics.get("completed"):
            result["diagnostics"]["mappings_completed"] += 1
            fitted_rows[mapping] = row
        else:
            result["diagnostics"]["mapping_fit_without_complete_seed_search"] = True
        if row.get("J") is not None and row.get("feasible"):
            fitted_rows[mapping] = row
        if timed_out:
            break

    rows = [row for row in fitted_rows.values() if row.get("J") is not None and row.get("feasible")]
    rows.sort(key=lambda row: (float(row["J"]), tuple(row["mapping_columns"])))
    result["diagnostics"]["candidate_mappings"] = len(rows)
    result["diagnostics"]["mappings_unstarted"] = max(0, total_possible - result["diagnostics"]["mappings_started"])
    result["diagnostics"]["mappings_unrefined"] = max(0, total_possible - result["mappings_refined"])
    result["diagnostics"]["mapping_fit"] = [
        {"mapping_columns": list(mapping), **fit_diagnostics}
        for mapping, fit_diagnostics in mapping_fit_diagnostics.items()
    ]
    if rows:
        best = rows[0]
        result["state"] = "candidate_match"
        result["predicted_mapping"] = _mapping_ids(batch, best["mapping_columns"])
        result["J"] = float(best["J"])
        result["q"] = _json_float(best["q"])
        result["pose"] = best["pose"]
        result["diagnostics"]["best_candidate"] = best
        result["diagnostics"]["top_candidates"] = rows[:2]
        if len(rows) > 1:
            result["top2_gap"] = max(0.0, float(rows[1]["J"]) - float(rows[0]["J"]))
        result["diagnostics"]["top2_gap_reference"] = "difference between best feasible refined J values for distinct mappings; no continuous-global bound"
    else:
        result["reason_codes"].append("NO_FEASIBLE_CANDIDATE")
    all_enumerated = result["diagnostics"]["mappings_completed"] == total_possible
    all_scored = result["diagnostics"]["mappings_ranked"] == total_possible if mode == "beam" else all_enumerated
    if mode == "exhaustive" and all_enumerated and not timed_out:
        result["discrete_exhaustive"] = True
        result["diagnostics"]["completion_state"] = "complete"
    else:
        result["diagnostics"]["completion_state"] = "incomplete"
        result["reason_codes"].append("REFERENCE_INCOMPLETE")
        if timed_out or time.monotonic() >= stop_at:
            result["reason_codes"].append("TIMEOUT")
        if mode == "beam" and all_scored and not timed_out and result["diagnostics"]["mappings_started"] == min(beam_width, total_possible) and result["diagnostics"]["mappings_completed"] == result["diagnostics"]["mappings_started"]:
            result["diagnostics"]["completion_state"] = "beam_complete"
            result["reason_codes"] = [code for code in result["reason_codes"] if code != "REFERENCE_INCOMPLETE"]
    if not result["reason_codes"] and result["state"] == "undetermined":
        result["reason_codes"] = ["NO_FEASIBLE_CANDIDATE"]
    result["reason_codes"] = list(dict.fromkeys(result["reason_codes"]))
    result["elapsed_s"] = float(time.monotonic() - started)
    result["diagnostics"]["elapsed_s"] = result["elapsed_s"]
    result["diagnostics"]["timed_out"] = bool(timed_out or time.monotonic() >= stop_at)
    result["diagnostics"]["all_mappings_scored"] = bool(all_scored)
    result["diagnostics"]["mappings_completed"] = int(result["diagnostics"]["mappings_completed"])
    return _json_safe(result)
