"""Isolated fallback policy for adaptive continuation on v4 candidate pools.

This module keeps the original adaptive-continuation implementation intact.
After it returns, a converged but positive-depth-infeasible replay can restore
the feasible row that entered that replay. Feasible extensions and all other
continuation outcomes keep the original policy.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from dualstar.baselines import g0_v4_adaptive_continuation as adaptive


VERSION = "v4-g0-adaptive-baseline-fallback-v1"
METHOD = "g0-v4-adaptive-continuation-baseline-fallback-v1"


def configuration():
    cfg = adaptive.configuration()
    cfg.update(
        method=METHOD,
        local_selection=VERSION,
        partial_continuation_policy=(
            "retain_precontinuation_positive_depth_row_when_replay_converges_infeasible"
        ),
    )
    return cfg


def _positive_depth_baseline_row(row):
    if not isinstance(row, dict):
        return False
    try:
        objective = float(row["J"])
        score = float(row["q"])
        columns = row["mapping_columns"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(objective) or not math.isfinite(score):
        return False
    if not isinstance(columns, list) or not columns or any(type(c) is not int for c in columns):
        return False
    pose = row.get("pose")
    depth = row.get("depth")
    if not isinstance(pose, dict) or not isinstance(depth, dict):
        return False
    if depth.get("positive_depth") is not True:
        return False
    try:
        depth_min = float(depth["depth_min"])
        rotation = np.asarray(pose["R"], dtype=float)
        translation = np.asarray(pose["t"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return (
        math.isfinite(depth_min)
        and depth_min > 0.0
        and rotation.shape == (3, 3)
        and translation.shape == (3,)
        and np.all(np.isfinite(rotation))
        and np.all(np.isfinite(translation))
    )


def retain_infeasible_replay_baselines(result, baseline, batch):
    """Restore only feasible pre-replay rows whose extensions ended infeasible.

    The input baseline must be the complete candidate pool passed into
    ``adaptive.continue_result``. All mutations are applied to a deep copy.
    A timeout remains a timeout; this policy addresses candidate elimination
    only.
    """
    if not isinstance(result, dict) or not isinstance(baseline, dict):
        raise ValueError("Expected adaptive result and its complete baseline result")
    if result.get("input_hash") != baseline.get("input_hash"):
        raise ValueError("Adaptive result and baseline input hashes differ")
    result_diag = result.get("diagnostics")
    baseline_diag = baseline.get("diagnostics")
    if not isinstance(result_diag, dict) or not isinstance(baseline_diag, dict):
        raise ValueError("Expected diagnostics on adaptive and baseline results")

    traces = result_diag.get("continuation_traces")
    baseline_rows = baseline_diag.get("candidates")
    output_rows = result_diag.get("candidates")
    if not isinstance(traces, list) or not isinstance(baseline_rows, list) or not isinstance(output_rows, list):
        raise ValueError("Expected complete mapping rows and continuation traces")

    baseline_by_mapping = {}
    for row in baseline_rows:
        if not isinstance(row, dict) or not isinstance(row.get("mapping_columns"), list):
            raise ValueError("Malformed baseline candidate row")
        key = tuple(row["mapping_columns"])
        if not key or any(type(column) is not int for column in key) or key in baseline_by_mapping:
            raise ValueError("Baseline candidate mappings must be nonempty and unique")
        baseline_by_mapping[key] = row

    trace_by_mapping = {}
    for trace in traces:
        if not isinstance(trace, dict) or not isinstance(trace.get("mapping_columns"), list):
            raise ValueError("Malformed continuation trace")
        key = tuple(trace["mapping_columns"])
        if not key or any(type(column) is not int for column in key) or key in trace_by_mapping:
            raise ValueError("Continuation mappings must be nonempty and unique")
        trace_by_mapping[key] = trace

    if set(baseline_by_mapping) != set(trace_by_mapping):
        raise ValueError("Continuation traces do not cover the complete baseline pool")
    if result_diag.get("continuation_candidate_pool_size") != len(baseline_rows):
        raise ValueError("Reported continuation pool size differs from baseline rows")
    if result_diag.get("continuation_candidate_coverage_complete") is not True:
        raise ValueError("Adaptive continuation did not account for the full baseline pool")

    output = copy.deepcopy(result)
    diag = output["diagnostics"]
    current_rows = diag["candidates"]
    trace_by_mapping = {
        tuple(trace["mapping_columns"]): trace for trace in diag["continuation_traces"]
    }
    current_by_mapping = {}
    for row in current_rows:
        if not isinstance(row, dict) or not isinstance(row.get("mapping_columns"), list):
            raise ValueError("Malformed adaptive output candidate")
        key = tuple(row["mapping_columns"])
        if not key or key in current_by_mapping:
            raise ValueError("Adaptive output mappings must be nonempty and unique")
        current_by_mapping[key] = row

    infeasible = {
        key for key, trace in trace_by_mapping.items()
        if trace.get("outcome") == "converged_infeasible"
    }
    reported_eliminated = {tuple(row) for row in diag.get("continuation_eliminated_mappings", [])}
    traced_eliminated = {
        key for key, trace in trace_by_mapping.items() if trace.get("mapping_eliminated") is True
    }
    if reported_eliminated != infeasible or traced_eliminated != infeasible:
        raise ValueError("Infeasible continuation traces and eliminated mappings differ")
    if infeasible & set(current_by_mapping):
        raise ValueError("An infeasible replay mapping unexpectedly remains in adaptive output")

    for key in infeasible:
        row = baseline_by_mapping[key]
        if not _positive_depth_baseline_row(row):
            raise ValueError("Cannot restore a baseline row without a finite positive-depth witness")
        trace = trace_by_mapping[key]
        initial = trace.get("initial")
        if not isinstance(initial, dict) or any(
            initial.get(field) != expected
            for field, expected in (
                ("J", row.get("J")),
                ("q", row.get("q")),
                ("nfev", row.get("nfev", 0)),
                ("local_stop_success", row.get("local_stop_success") is True),
                ("depth_positive", True),
            )
        ):
            raise ValueError("Continuation trace does not identify the baseline row being restored")
        restored = copy.deepcopy(row)
        restored["adaptive_continuation_status"] = "infeasible_replay_fallback"
        current_by_mapping[key] = restored
        trace.update(
            mapping_eliminated=False,
            baseline_retained=True,
            baseline_retention_reason="converged_infeasible_replay",
            replay_converged_infeasible=True,
        )

    expected = set(baseline_by_mapping)
    if set(current_by_mapping) != expected:
        raise ValueError("Restored adaptive output does not cover every baseline mapping exactly once")

    ordered = sorted(current_by_mapping.items(), key=lambda item: (float(item[1]["J"]), item[0]))
    fallback = [list(key) for key in sorted(infeasible)]
    existing_fallback = diag.get("continuation_fallback_mappings", [])
    diag["continuation_fallback_mappings"] = list(existing_fallback) + fallback
    diag["continuation_eliminated_mappings"] = []
    diag["continuations_eliminated_infeasible"] = 0
    diag["continuation_infeasible_baseline_fallbacks"] = len(infeasible)
    diag["continuation_output_pool_size"] = len(ordered)
    diag["continuation_candidate_coverage_complete"] = True
    diag["continuation_pool_preserved"] = True
    diag["continuation_infeasible_replay_mappings"] = [list(key) for key in sorted(infeasible)]
    diag["feasible_mappings"] = len(ordered)
    diag["candidates"] = [
        {"mapping_columns": list(key), **row} for key, row in ordered
    ]
    diag["last_phase"] = "adaptive_continuation_with_infeasible_baseline_fallback"
    diag["adaptive_method"] = VERSION
    output["method"] = METHOD

    if ordered:
        mapping, best = ordered[0]
        if len(batch.ids_a) != len(mapping) or len(batch.ids_b) != len(mapping):
            raise ValueError("Selected mapping dimensions differ from admitted batch")
        if any(column < 0 or column >= len(batch.ids_b) for column in mapping):
            raise ValueError("Selected mapping contains an out-of-range B column")
        output["state"] = "candidate_only"
        output["predicted_mapping"] = [
            [left, batch.ids_b[column]] for left, column in zip(batch.ids_a, mapping, strict=True)
        ]
        output["J"] = best["J"]
        output["q"] = best["q"]
        output["pose"] = best.get("pose")
        output["top2_gap"] = float(ordered[1][1]["J"]) - float(best["J"]) if len(ordered) > 1 else None
        output["reason_codes"] = [code for code in output.get("reason_codes", [])
                                   if code != "NO_FEASIBLE_CANDIDATE"]
    else:
        output["state"] = "undetermined"
        output["predicted_mapping"] = []
        output["J"] = output["q"] = output["pose"] = output["top2_gap"] = None
        codes = output.setdefault("reason_codes", [])
        if "NO_FEASIBLE_CANDIDATE" not in codes:
            codes.append("NO_FEASIBLE_CANDIDATE")
    return output
