"""Pure scoring helpers for the frozen C versus uniform-refit pilot."""

from copy import deepcopy

from dualstar.evaluation.v4_candidate_metrics import _edges, _evaluable_prediction, _ratio


_TIMEOUT_TERMINALS = ("solver_timeout", "wall_timeout")
_REFIT_BUDGET_FAILURES = ("baseline_timeout", "deadline_exceeded")


def _stable_tracks(tracks):
    stable, frozen_ids = {}, {}
    for side in ("A", "B"):
        rows = tracks[side] if tracks is not None else ()
        # A truth label can be stable even if the public track is not.
        stable[side] = {row["track_id"]: row["stable_id"] for row in rows
                        if row["stable_id"] is not None and row.get("front_end_stable", True)}
        frozen_ids[side] = {row["track_id"] for row in rows}
    return stable, frozen_ids


def score_from_frozen(frozen_score: dict, terminal_status: str, result: dict | None) -> dict:
    """Rescore a verified result with its C labels, or score a missing receipt."""
    score = deepcopy(frozen_score)
    common_ids = score["common_ids"]
    frontend_known = result is not None and result["tracking"] is not None
    admitted = bool(frontend_known and result["admission"]["admitted"])
    prediction = result["prediction"] if result is not None and terminal_status == "candidate" else None
    edges, present = _evaluable_prediction(prediction, admitted)

    score.update(
        scene_exact=False,
        prediction_present=present,
        admitted=admitted,
        declared_edges=len(edges),
    )
    if not frontend_known:
        # Match score_terminal: target denominators are known, frontend losses are not.
        score.update(detections=None, tracks=None, detection_reference_conflicts=None, losses=None)

    if common_ids is None:
        score["edges"] = None
        score["losses"] = None
        return score

    common = set(common_ids)
    historical = set(score["historical_common_ids"])
    stable, frozen_ids = _stable_tracks(score["tracks"])
    tp_ids, invalid, details = _edges(deepcopy(edges), stable, common, frozen_ids)
    true_positives = len(tp_ids)
    false_positives = len(edges) - true_positives
    false_negatives = len(common) - true_positives
    historical_true_positives = len(historical & tp_ids)

    score["scene_exact"] = bool(
        common and present and not invalid and false_negatives == false_positives == 0
    )
    score["edges"] = {
        "TP": true_positives,
        "FP": false_positives,
        "FN": false_negatives,
        "precision": _ratio(true_positives, true_positives + false_positives),
        "recall": _ratio(true_positives, true_positives + false_negatives),
        "TP_hist": historical_true_positives,
        "recall_hist": _ratio(historical_true_positives, len(historical)),
        "mapping_invalid": invalid,
        "details": details,
    }

    if frontend_known:
        shared_tracks = common & set(stable["A"].values()) & set(stable["B"].values())
        passed_tracks = shared_tracks if admitted else set()
        score["losses"] = {
            "front_end": len(common) - len(shared_tracks),
            "admission": len(shared_tracks - passed_tracks),
            "association_misses": len(passed_tracks) - true_positives,
            "extra_edges": false_positives,
        }
    return score


def _rows_by_id(rows, arm):
    arm_rows = rows[arm]
    indexed = {row["opaque_id"]: row for row in arm_rows}
    if len(indexed) != len(arm_rows):
        raise ValueError(f"Duplicate opaque_id in {arm} roster")
    return indexed


def _increased_count(old, new, key):
    return (new.get(key) or 0) > (old.get(key) or 0)


def screening(rows: dict) -> dict:
    """Compare pilot U against frozen C and apply the family-level screen."""
    if set(rows) != {"C", "U"}:
        raise ValueError("Expected exactly C and U rows")

    baseline = _rows_by_id(rows, "C")
    current = _rows_by_id(rows, "U")
    if set(baseline) != set(current):
        raise ValueError("C/U rosters differ")

    opaque_ids = list(baseline)
    gained = [opaque_id for opaque_id in opaque_ids
              if current[opaque_id]["score"]["scene_exact"]
              and not baseline[opaque_id]["score"]["scene_exact"]]
    lost = [opaque_id for opaque_id in opaque_ids
            if baseline[opaque_id]["score"]["scene_exact"]
            and not current[opaque_id]["score"]["scene_exact"]]
    scene_exact_difference = len(gained) - len(lost)
    fp_difference = sum(
        current[opaque_id]["score"]["edges"]["FP"]
        - baseline[opaque_id]["score"]["edges"]["FP"]
        for opaque_id in opaque_ids
    )

    new_timeouts = []
    new_process_failures = []
    new_refinement_failures = []
    new_budget_failures = []

    for opaque_id in opaque_ids:
        old_row = baseline[opaque_id]
        new_row = current[opaque_id]
        old_terminal = old_row["terminal"]
        new_terminal = new_row["terminal"]
        if new_terminal != old_terminal:
            if new_terminal in _TIMEOUT_TERMINALS:
                new_timeouts.append(opaque_id)
            elif new_terminal == "worker_error":
                new_process_failures.append(opaque_id)

        old_diagnostics = old_row.get("diagnostics") or {}
        new_diagnostics = new_row.get("diagnostics") or {}
        old_refit = old_diagnostics.get("uniform_refit") or {}
        new_refit = new_diagnostics.get("uniform_refit") or {}
        if (_increased_count(old_diagnostics, new_diagnostics, "refinement_errors")
                or _increased_count(old_refit, new_refit, "extra_refinement_errors")):
            new_refinement_failures.append(opaque_id)
        if (new_refit.get("state") in _REFIT_BUDGET_FAILURES
                and old_refit.get("state") not in _REFIT_BUDGET_FAILURES):
            new_budget_failures.append(opaque_id)

    failure_groups = {
        "timeouts": new_timeouts,
        "process": new_process_failures,
        "refinement": new_refinement_failures,
        "budget": new_budget_failures,
    }
    new_failures = [
        opaque_id for opaque_id in opaque_ids
        if any(opaque_id in group for group in failure_groups.values())
    ]
    return {
        "passed": scene_exact_difference >= 1 and not lost and fp_difference <= 0 and not new_failures,
        "gained": gained,
        "lost": lost,
        "scene_exact_difference": scene_exact_difference,
        "fp_difference": fp_difference,
        "new_failures": new_failures,
        "new_failure_details": failure_groups,
    }
