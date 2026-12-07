"""Development-only adaptive continuation of non-converged v4 local fits.

The control ranking, beam, seed generation and 22-start baseline are inherited
from ``g0_v4_uniform_refit``. A baseline mapping winner whose local fit stops at
``max_nfev`` is continued in stages. An extension replaces its baseline row
only when it converges, passes the existing positive-depth and finite-objective
checks, and does not worsen ``J``.

This module is deliberately separate from the frozen C/UA workers.  It is a
mechanism-validation arm, not a replacement for either frozen result.
"""

from __future__ import annotations

import math
import time

import numpy as np

from dualstar.baselines import g0_v4 as g0
from dualstar.baselines import g0_v4_uniform_refit as uniform
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N


METHOD = "g0-v4-adaptive-continuation-v4"
ARM = "norm_r2"
BASELINE_BUDGET_S = 43.0
# The frozen 80-evaluation result is already available in each candidate row.
# Extended caps are rerun independently from the original local start.
BASELINE_MAX_NFEV = g0.MAX_NFEV
EXTENDED_MAX_NFEV = (200, 600)
STAGE_MAX_NFEV = (BASELINE_MAX_NFEV, *EXTENDED_MAX_NFEV)
CONTINUATION_BUDGET_S = 7.0
OUTER_DEADLINE_RESERVE_S = 3.0
NUMERIC_ERRORS = (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError)


def configuration():
    cfg = uniform.configuration()
    cfg.update(
        method=METHOD,
        baseline_method=cfg["method"],
        local_budget_schedule=list(STAGE_MAX_NFEV),
        replay_policy="each_extended_cap_restarts_from_resolved_original_pose_with_zero_increment",
        start_provenance="explicit_original_local_start_pose_v1",
        extension_acceptance="converged_and_positive_depth_only",
        continuation_trigger="local_stop_success_false_or_nfev_zero",
        partial_continuation_policy=(
            "keep_accepted_extensions_and_retain_baseline_rows_for_failed_or_unattempted_mappings_"
            "except_converged_infeasible_replays"
        ),
        extension_regression_policy="retain_baseline_row_if_extended_objective_is_worse",
        continuation_budget_s=CONTINUATION_BUDGET_S,
        baseline_budget_s=BASELINE_BUDGET_S,
        outer_deadline_reserve_s=OUTER_DEADLINE_RESERVE_S,
        candidate_pool="best_row_per_mapping_from_uniform_refit_v1",
    )
    return cfg


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _row_sample(row):
    return {
        "J": _finite(row["J"]),
        "q": _finite(row["q"]),
        "nfev": int(row.get("nfev", 0)),
        "local_stop_success": row.get("local_stop_success") is True,
        "depth_positive": bool(row.get("depth", {}).get("positive_depth", False)),
    }


def _positive_depth_diagnostic(depth):
    """Require the complete positive-depth witness produced by the fitter."""
    if not isinstance(depth, dict) or depth.get("positive_depth") is not True:
        return False
    depth_min = depth.get("depth_min")
    return isinstance(depth_min, (int, float)) and math.isfinite(float(depth_min)) and float(depth_min) > 0.0


def _valid_completed(row):
    """Return whether a row may enter mapping competition."""
    if not row or row.get("local_stop_success") is not True:
        return False
    try:
        nfev = int(row.get("nfev", 0))
        objective = float(row.get("J", math.inf))
    except (TypeError, ValueError, OverflowError):
        return False
    return nfev > 0 and math.isfinite(objective) and _positive_depth_diagnostic(row.get("depth"))


def _refine_stage(rotation, translation, observations, source, stop, x0, max_nfev):
    basis = g0.tangent_basis(translation)

    def residual(z):
        g0._check(stop)
        r, t = g0._pose(z, rotation, translation, basis)
        return g0.residual_components(g0.essential_from_pose(r, t), observations)[2]

    fit = g0.least_squares(
        residual,
        np.asarray(x0, dtype=float),
        method="trf",
        jac="2-point",
        max_nfev=int(max_nfev),
        ftol=g0.TOL,
        xtol=g0.TOL,
        gtol=g0.TOL,
    )
    g0._check(stop)
    r, t = g0._pose(fit.x, rotation, translation, basis)
    value, feasible, depth = g0._evaluate(r, t, observations)
    return fit, r, t, value, feasible, depth


def continue_row(row, observations, stop, *, trace=None, start_pose=None):
    """Rerun an incomplete local fit at higher caps from its original start.

    ``start_pose`` must be reconstructed from recorded seed provenance.  The
    saved endpoint is never treated as an equivalent optimizer state.  Each
    extended cap gets a fresh local fit with a zero increment, and only a
    converged, finite, positive-depth result may enter mapping competition.
    """
    if _valid_completed(row):
        return row
    if not row or not row.get("pose"):
        if trace is not None:
            trace["outcome"] = "missing_candidate_pose"
        return None
    if start_pose is None:
        if trace is not None:
            trace.update(initial=_row_sample(row), replayed_start=False,
                         outcome="original_start_unresolved", stages=[])
        return None
    rotation = np.asarray(start_pose[0], dtype=float)
    translation = np.asarray(start_pose[1], dtype=float)
    if rotation.shape != (3, 3) or translation.shape != (3,) or not (
        np.all(np.isfinite(rotation)) and np.all(np.isfinite(translation))
    ):
        if trace is not None:
            trace.update(initial=_row_sample(row), replayed_start=False,
                         outcome="invalid_reconstructed_start", stages=[])
        return None
    history = []
    if trace is not None:
        trace.update(initial=_row_sample(row), replayed_start=True, stages=history)

    total_work_nfev = 0
    for cap in EXTENDED_MAX_NFEV:
        try:
            fit, r, t, value, feasible, depth = _refine_stage(
                rotation, translation, observations, row.get("source", "baseline"), stop,
                np.zeros(5, dtype=float), cap,
            )
        except g0.DeadlineExceeded:
            if trace is not None:
                trace["outcome"] = "deadline"
            raise
        except NUMERIC_ERRORS as exc:
            history.append({"cap": cap, "error": type(exc).__name__})
            if trace is not None:
                trace["outcome"] = "numeric_error"
            return None

        total_work_nfev += int(fit.nfev)
        stage = {
            "cap": cap,
            "requested_nfev": cap,
            "nfev": int(fit.nfev),
            "cumulative_replay_nfev": total_work_nfev,
            "success": bool(fit.success),
            "J": _finite(value.J),
            "positive_depth": bool(feasible),
            "depth_min": _finite(depth.get("depth_min")) if isinstance(depth, dict) else None,
        }
        history.append(stage)

        if fit.success:
            if feasible is True and math.isfinite(value.J) and _positive_depth_diagnostic(depth):
                result = g0._pose_row(
                    r, t, value, depth, f"adaptive:{row.get('source', 'baseline')}",
                    nfev=int(fit.nfev), success=True,
                )
                result["adaptive_work_nfev"] = total_work_nfev
                result["adaptive_completed_cap"] = cap
                if trace is not None:
                    trace["outcome"] = "accepted"
                return result
            if trace is not None:
                trace["outcome"] = "converged_infeasible"
            return None

        # The next cap is an independent replay from the same original pose.
        # Passing fit.x forward would change the local chart and numerical path.

    if trace is not None:
        trace["outcome"] = "nonconverged"
    return None


def continue_candidates(candidates, batch, stop, diag, *, start_resolver=None):
    """Continue incomplete mapping winners under a bounded shared deadline."""
    output = []
    traces = []
    budget_exhausted = False
    eliminated = []
    mapping_keys = [tuple(row["mapping_columns"]) for row in candidates]
    if len(set(mapping_keys)) != len(mapping_keys):
        raise ValueError("Expected one baseline candidate per mapping")

    def retain_baseline(candidate, mapping, trace, status):
        row = dict(candidate)
        row["adaptive_continuation_status"] = status
        trace["baseline_retained"] = True
        output.append((row["J"], mapping, row))

    ordered = sorted(candidates, key=lambda row: (row["J"], row["mapping_columns"]))
    for index, candidate in enumerate(ordered):
        mapping = tuple(candidate["mapping_columns"])
        trace = {"mapping_columns": list(mapping), "attempted": False}
        if _valid_completed(candidate):
            row = dict(candidate)
            row["adaptive_continuation_status"] = "already_converged"
            output.append((row["J"], mapping, row))
            trace["outcome"] = "already_converged"
            trace["baseline_retained"] = False
            traces.append(trace)
            continue
        if time.monotonic() >= stop:
            budget_exhausted = True
            trace["outcome"] = "not_attempted_budget"
            retain_baseline(candidate, mapping, trace, trace["outcome"])
            traces.append(trace)
            for remaining in ordered[index + 1:]:
                remaining_mapping = tuple(remaining["mapping_columns"])
                remaining_trace = {"mapping_columns": list(remaining_mapping), "attempted": False,
                                   "outcome": "not_attempted_budget"}
                retain_baseline(remaining, remaining_mapping, remaining_trace,
                                remaining_trace["outcome"])
                traces.append(remaining_trace)
            break

        trace["attempted"] = True
        try:
            start_pose = None if start_resolver is None else start_resolver(candidate)
            row = continue_row(
                candidate,
                batch.observations(mapping),
                stop,
                trace=trace,
                start_pose=start_pose,
            )
        except g0.DeadlineExceeded:
            trace["outcome"] = "deadline"
            retain_baseline(candidate, mapping, trace, trace["outcome"])
            traces.append(trace)
            budget_exhausted = True
            for remaining in ordered[index + 1:]:
                remaining_mapping = tuple(remaining["mapping_columns"])
                remaining_trace = {"mapping_columns": list(remaining_mapping), "attempted": False,
                                   "outcome": "not_attempted_budget"}
                retain_baseline(remaining, remaining_mapping, remaining_trace,
                                remaining_trace["outcome"])
                traces.append(remaining_trace)
            break
        except NUMERIC_ERRORS as exc:
            trace.update(outcome="start_reconstruction_error", error=type(exc).__name__)
            row = None

        traces.append(trace)
        if trace.get("outcome") == "converged_infeasible":
            # The saved row was only a positive-depth intermediate point from
            # a fit that did not converge. Once its replay converges outside
            # the positive-depth domain, that incomplete row must not remain
            # eligible to win the mapping competition.
            trace["mapping_eliminated"] = True
            eliminated.append(mapping)
            continue
        if row is not None:
            if float(row["J"]) <= float(candidate["J"]):
                row = dict(row)
                row["adaptive_continuation_status"] = "accepted"
                trace["baseline_retained"] = False
                output.append((row["J"], mapping, row))
                continue
            trace["outcome"] = "completed_without_improvement"
        retain_baseline(candidate, mapping, trace, trace["outcome"])

    diag["continuation_traces"] = traces
    diag["continuations_started"] = sum(bool(t.get("attempted")) for t in traces)
    diag["continuations_accepted"] = sum(t.get("outcome") == "accepted" for t in traces)
    diag["continuations_eliminated_infeasible"] = len(eliminated)
    diag["continuations_rejected"] = sum(
        bool(t.get("attempted")) and t.get("outcome") != "accepted" for t in traces
    )
    diag["continuations_unattempted"] = sum(
        not t.get("attempted") and t.get("outcome") != "already_converged" for t in traces
    )
    diag["continuations_unattempted_budget"] = sum(
        t.get("outcome") == "not_attempted_budget" for t in traces
    )
    diag["continuations_already_converged"] = sum(
        t.get("outcome") == "already_converged" for t in traces
    )
    diag["continuations_numeric_errors"] = sum(
        t.get("outcome") in {"numeric_error", "start_reconstruction_error"} for t in traces
    )
    diag["continuations_deadline"] = sum(t.get("outcome") == "deadline" for t in traces)
    diag["continuations_converged_infeasible"] = sum(
        t.get("outcome") == "converged_infeasible" for t in traces
    )
    diag["continuation_budget_exhausted"] = budget_exhausted
    diag["continuation_candidate_pool_size"] = len(candidates)
    diag["continuation_output_pool_size"] = len(output)
    output_mappings = [tuple(mapping) for _, mapping, _ in output]
    eliminated_keys = [tuple(mapping) for mapping in eliminated]
    accounted = set(output_mappings) | set(eliminated_keys)
    diag["continuation_candidate_coverage_complete"] = (
        len(output_mappings) == len(set(output_mappings))
        and len(eliminated_keys) == len(set(eliminated_keys))
        and not (set(output_mappings) & set(eliminated_keys))
        and accounted == set(mapping_keys)
    )
    diag["continuation_pool_preserved"] = (
        diag["continuation_candidate_coverage_complete"] and not eliminated_keys
    )
    diag["continuation_eliminated_mappings"] = [list(mapping) for mapping in eliminated]
    diag["continuation_fallback_mappings"] = [
        t["mapping_columns"] for t in traces if t.get("baseline_retained")
        and t.get("outcome") != "already_converged"
    ]
    return output


def _uniform_start_resolver(baseline_candidates, batch, stop, *, seed_input_hash=None):
    """Resolve only explicitly recorded local starts; seed labels can be ambiguous."""

    def resolve(candidate):
        stored = candidate.get("continuation_start_pose")
        if not isinstance(stored, dict) or set(stored) != {"R", "t"}:
            return None
        try:
            rotation = np.asarray(stored["R"], dtype=float)
            translation = np.asarray(stored["t"], dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if rotation.shape != (3, 3) or translation.shape != (3,) or not (
            np.all(np.isfinite(rotation)) and np.all(np.isfinite(translation))
        ):
            return None
        # Reject matrices that no longer encode a proper rotation. The
        # translation is a unit-direction parameter in this solver.
        if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=1e-7, atol=1e-7)
                or not np.isclose(np.linalg.det(rotation), 1.0, rtol=1e-7, atol=1e-7)
                or not np.isclose(np.linalg.norm(translation), 1.0, rtol=1e-7, atol=1e-7)):
            return None
        return rotation, translation

    return resolve


def _validate_batch(batch):
    if (
        not isinstance(batch, CandidateBatch)
        or (n := len(batch.ids_a)) not in SUPPORTED_N
        or n != len(batch.ids_b)
        or any(len(r.bearing) != 2 * n for r in (batch.rays_a, batch.rays_b))
    ):
        raise ValueError("Expected an admitted K=2 v4 CandidateBatch")


def continue_result(baseline, batch: CandidateBatch, *, deadline=None,
                    run_start=None, seed_input_hash=None):
    """Apply bounded continuation to a completed baseline result.

    The baseline may come from ``uniform.solve`` or from another candidate
    pool such as the current affine UA shortlist. Its candidate list must be
    complete before this function is called. Failed or unattempted extensions
    retain their own baseline row while successful extensions remain in play.
    """
    _validate_batch(batch)
    if not isinstance(baseline, dict) or not isinstance(baseline.get("diagnostics"), dict):
        raise ValueError("Expected a completed baseline result with diagnostics")
    if baseline.get("input_hash") != batch.input_hash:
        raise ValueError("Baseline and continuation input hashes differ")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")

    start = time.monotonic() if run_start is None else float(run_start)
    if not math.isfinite(start):
        raise ValueError("Expected a finite monotonic run start")
    stop = start + g0.BUDGET_S if deadline is None else min(start + g0.BUDGET_S, deadline)
    baseline_diag = baseline["diagnostics"]
    diag = {
        **baseline_diag,
        "baseline_method": baseline["method"],
        "baseline_elapsed_s": baseline["elapsed_s"],
        "adaptive_schedule": list(STAGE_MAX_NFEV),
        "continuation_traces": [],
        "continuations_started": 0,
        "continuations_accepted": 0,
        "continuations_rejected": 0,
        "continuations_unattempted_budget": 0,
        "continuations_already_converged": 0,
        "continuation_budget_exhausted": False,
        "continuations_eliminated_infeasible": 0,
    }

    baseline_candidates = baseline_diag.get("candidates") or []
    mapping_keys = [tuple(row.get("mapping_columns", ())) for row in baseline_candidates]
    pool_complete = (
        all(mapping_keys)
        and len(set(mapping_keys)) == len(mapping_keys)
        and int(baseline_diag.get("feasible_mappings", -1)) == len(baseline_candidates)
        and int(baseline_diag.get("mappings_started", -1)) == int(g0.BEAM_WIDTH)
        and int(baseline_diag.get("mappings_completed", -1)) == int(g0.BEAM_WIDTH)
        and int(baseline_diag.get("mappings_ranked", -1)) == int(baseline_diag.get("mappings_possible", -2))
        and int(baseline_diag.get("mappings_possible", -1)) > int(g0.BEAM_WIDTH)
    )
    if baseline_diag.get("timed_out") or not pool_complete:
        # A timed-out baseline may contain only a partial mapping pool. Never
        # expose its provisional winner as if it had completed competition.
        diag.update(
            timed_out=bool(baseline_diag.get("timed_out")),
            last_phase="baseline_incomplete",
            feasible_mappings=0,
            candidates=[],
        )
        if not pool_complete:
            diag["baseline_candidate_pool_complete"] = False
        return {
            "scene_id": batch.scene_id,
            "input_hash": batch.input_hash,
            "method": METHOD,
            "objective_version": g0.VERSION,
            "confirmation_policy": "candidate_only",
            "state": "undetermined",
            "reason_codes": (["SOLVER_TIMEOUT"] if baseline_diag.get("timed_out") else [])
            + (["BASELINE_CANDIDATE_POOL_INCOMPLETE"] if not pool_complete else [])
            + ["NO_FEASIBLE_CANDIDATE"],
            "predicted_mapping": [],
            "J": None,
            "q": None,
            "pose": None,
            "top2_gap": None,
            "elapsed_s": time.monotonic() - start,
            "diagnostics": diag,
        }

    continuation_start = time.monotonic()
    continuation_stop = min(
        stop - OUTER_DEADLINE_RESERVE_S,
        continuation_start + CONTINUATION_BUDGET_S,
    )
    diag["continuation_wall_start_s"] = continuation_start - start
    diag["continuation_deadline_s"] = max(0.0, continuation_stop - continuation_start)
    diag["baseline_budget_s"] = BASELINE_BUDGET_S
    baseline_candidates = baseline_diag.get("uniform_refit", {}).get("baseline_candidates", [])
    start_resolver = _uniform_start_resolver(
        baseline_candidates, batch, continuation_stop, seed_input_hash=seed_input_hash
    )
    fits = continue_candidates(
        baseline_diag["candidates"], batch, max(continuation_start, continuation_stop), diag,
        start_resolver=start_resolver,
    )
    diag["continuation_wall_s"] = time.monotonic() - continuation_start
    timed_out = bool(diag["continuation_budget_exhausted"])
    unresolved_start = any(
        trace.get("outcome") in {
            "original_start_unresolved", "invalid_reconstructed_start", "start_reconstruction_error"
        }
        for trace in diag["continuation_traces"]
    )
    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    diag.update(
        timed_out=timed_out,
        continuation_unresolved_start=unresolved_start,
        last_phase=("adaptive_continuation_partial"
                    if diag.get("continuation_fallback_mappings") else "adaptive_continuation"),
        continuation_fallback_to_baseline=bool(diag.get("continuation_fallback_mappings")),
        continuation_fallback_scope="affected_mappings_only",
        feasible_mappings=len(fits),
        candidates=[{"mapping_columns": list(m), **row} for _, m, row in fits],
    )
    return {
        "scene_id": baseline.get("scene_id", batch.scene_id),
        "input_hash": baseline.get("input_hash", batch.input_hash),
        "method": METHOD,
        "objective_version": g0.VERSION,
        "confirmation_policy": "candidate_only",
        "state": "candidate_only" if best else "undetermined",
        "reason_codes": (["CONTINUATION_BUDGET_EXHAUSTED"] if timed_out else [])
        + (["CONTINUATION_START_UNRESOLVED"] if unresolved_start else [])
        + ([] if best else ["NO_FEASIBLE_CANDIDATE"]),
        "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
        "J": best.get("J"),
        "q": best.get("q"),
        "pose": best.get("pose"),
        "top2_gap": fits[1][0] - fits[0][0] if len(fits) > 1 else None,
        "elapsed_s": time.monotonic() - start,
        "diagnostics": diag,
    }


def solve(batch: CandidateBatch, *, deadline=None):
    """Run the uniform baseline, then adaptively continue its mapping winners."""
    _validate_batch(batch)
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")

    start = time.monotonic()
    stop = start + g0.BUDGET_S if deadline is None else min(start + g0.BUDGET_S, deadline)
    baseline_deadline = min(stop, start + BASELINE_BUDGET_S)
    baseline = uniform.solve(batch, deadline=baseline_deadline)
    return continue_result(baseline, batch, deadline=stop, run_start=start)
