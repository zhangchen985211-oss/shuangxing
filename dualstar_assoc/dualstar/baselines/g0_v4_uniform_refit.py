"""Candidate-only v4 development arm: uniform extra fitting of the C beam."""

import math
import time

import numpy as np

from dualstar.baselines import g0_v4 as g0, g0_v4_rank as rank
from dualstar.geometry.essential import tangent_basis

METHOD = "g0-v4-uniform-local-refit-v1"
DELTAS = (0.01, 0.01, 0.01, 0.1, 0.1)
STARTS_PER_MAPPING = 2 * (1 + 2 * len(DELTAS))


def configuration():
    baseline = rank.configuration("norm_r2", 1)
    return {**baseline, "method": METHOD, "baseline_method": baseline["method"],
            "local_offsets_so3_s2": list(DELTAS), "additional_starts_per_mapping": STARTS_PER_MAPPING,
            "centers": "own_baseline_or_incumbent_then_incumbent", "tie_break": "J_then_mapping_columns",
            "partial_refit_policy": "no_candidate_on_deadline_no_fallback"}


def _offset_starts(center, prefix):
    rotation = np.asarray(center["pose"]["R"], dtype=float)
    translation = np.asarray(center["pose"]["t"], dtype=float)
    basis = tangent_basis(translation)
    yield f"{prefix}:base", rotation, translation
    for axis, delta in enumerate(DELTAS):
        for sign in (-1, 1):
            offset = np.zeros(5)
            offset[axis] = sign * delta
            r, t = g0._pose(offset, rotation, translation, basis)
            yield f"{prefix}:{axis}:{sign:+}", r, t


def _expand(batch, beam, baseline, stop, summary):
    fit_by_mapping = {tuple(row["mapping_columns"]): row for row in baseline}
    fits = []
    incumbent = baseline[0]
    for candidate in beam:
        g0._check(stop)
        mapping = tuple(candidate["mapping_columns"])
        own = fit_by_mapping.get(mapping)
        counts = {"mapping_columns": list(mapping), "starts": 0, "errors": 0}
        summary["per_mapping"].append(counts)
        best = own
        obs = batch.observations(mapping)
        for name, center in (("own", own) if own is not None else ("own_missing_use_incumbent", incumbent),
                             ("frozen_incumbent", incumbent)):
            for source, rotation, translation in _offset_starts(center, name):
                g0._check(stop)
                counts["starts"] += 1
                value, feasible, depth = g0._evaluate(rotation, translation, obs)
                if feasible and math.isfinite(value.J) and (best is None or value.J < best["J"]):
                    best = g0._pose_row(rotation, translation, value, depth, source)
                try:
                    fit = g0._refine(rotation, translation, obs, source, stop)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
                    counts["errors"] += 1
                    continue
                if fit is not None and (best is None or fit["J"] < best["J"]):
                    best = fit
        if best is not None:
            fits.append({**best, "mapping_columns": list(mapping)})
    g0._check(stop)
    return sorted(fits, key=lambda row: (row["J"], row["mapping_columns"]))


def solve(batch, *, deadline=None):
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    start = time.monotonic()
    stop = min(start + g0.BUDGET_S, deadline) if deadline is not None else start + g0.BUDGET_S
    baseline = rank.solve(batch, "norm_r2", subsets=1, deadline=stop)
    refit_start = time.monotonic()
    diag = baseline["diagnostics"]
    original, beam = diag["candidates"], diag["ranked_beam"]
    extra = {"state": "baseline_timeout" if diag["timed_out"] else "no_baseline_pose",
             "baseline_candidates": original, "baseline_solver_s": refit_start - start,
             "per_mapping": [], "expected_starts": len(beam) * STARTS_PER_MAPPING}
    expanded = []
    if not diag["timed_out"] and original:
        try:
            expanded = _expand(batch, beam, original, stop, extra)
            extra["state"] = "complete"
        except g0.DeadlineExceeded:
            extra["state"] = "deadline_exceeded"
    extra.update(extra_refinement_attempts=sum(row["starts"] for row in extra["per_mapping"]),
                 extra_refinement_errors=sum(row["errors"] for row in extra["per_mapping"]),
                 refit_s=time.monotonic() - refit_start)
    timed_out = extra["state"] in ("baseline_timeout", "deadline_exceeded")
    best = expanded[0] if expanded else {}
    phase = (diag["last_phase"] if extra["state"] == "baseline_timeout" else "uniform_refit"
             if extra["state"] == "deadline_exceeded" else "complete")
    return {**baseline, "method": METHOD,
            "state": "candidate_only" if best else "undetermined",
            "reason_codes": (["SOLVER_TIMEOUT"] if timed_out else []) + ([] if best else ["NO_FEASIBLE_CANDIDATE"]),
            "predicted_mapping": [[left, batch.ids_b[j]] for left, j in zip(batch.ids_a, best.get("mapping_columns", ()))],
            "J": best.get("J"), "q": best.get("q"), "pose": best.get("pose"),
            "top2_gap": expanded[1]["J"] - best["J"] if len(expanded) > 1 else None,
            "elapsed_s": time.monotonic() - start,
            "diagnostics": {**diag, "timed_out": timed_out, "last_phase": phase,
                            "candidates": expanded, "feasible_mappings": len(expanded), "uniform_refit": extra}}
