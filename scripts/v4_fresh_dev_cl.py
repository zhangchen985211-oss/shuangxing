"""Versioned C/L-only contract for the expanded fresh-development screen.

The existing 12-family artifact is frozen around four arms (C/L/J/R).  The
expanded screen deliberately owns a separate contract so that its public
eligibility, execution order, and prediction lock cannot silently inherit a
four-arm assumption.
"""

from hashlib import sha256

from dualstar.evaluation.v4_candidate_metrics import evaluation_configuration
from dualstar.io.v4_candidate import canonical_json
from v4_candidate_artifacts import require
import v4_fresh_dev_arm_scoring as four_arm_scoring
import v4_fresh_dev_arms as four_arm


ARMS = ("C", "L")
VALID_TERMINAL_STATES = (
    "candidate",
    "refused",
    "undetermined",
    "solver_timeout",
    "worker_error",
)
LOCK_TERMINAL_STATES = VALID_TERMINAL_STATES + ("wall_timeout",)


def configuration():
    """Return the registered scoring contract for exactly the C/L arms."""
    return {
        "protocol": evaluation_configuration(),
        "version": "v4-fresh-development-cl-v1",
        "truth_access": "after_complete_prediction_lock_and_public_eligibility_lock",
        "screening_gate": {
            "minimum_exact_scene_gain": 1,
            "maximum_exact_scene_losses": 0,
            "maximum_fp_difference": 0,
            "maximum_new_timeout_numeric_or_process_failures": 0,
            "loo_rank_budget_fallback_is_new_failure": True,
            "new_terminal_failure": "per_family_new_solver_timeout_wall_timeout_or_worker_error",
            "new_numeric_failure": "per_family_new_loo_numeric_fallback_or_increased_refinement_exceptions",
            "required_tables": ["primary_k2", "conditional_k3"],
            "empty_conditional_fails": True,
        },
        "primary_k2": {
            "arms": list(ARMS),
            "selected_exposures": [dict(row) for row in four_arm_scoring.PRIMARY_EXPOSURES],
            "expected_exposure_count": 2,
            "scene_denominator": "all_registered_families",
            "candidate_contributes_edges_only_when_terminal_is_candidate": True,
            "noncandidate_predictions": "no_edges",
            "screening_comparisons": ["L_vs_C"],
        },
        "conditional_k3": {
            "arms": list(ARMS),
            "selected_exposures": [dict(row) for row in four_arm_scoring.THREE_EPOCH_EXPOSURES],
            "expected_exposure_count": 3,
            "scene_denominator": "common_public_frontend_complete_three_epoch_roster",
            "eligibility": [
                "both_arms_have_a_validated_public_tracking_receipt",
                "both_arm_tracking_receipts_are_identical",
                "K2_admission_succeeds_for_the_shared_tracking_receipt",
                "every_admitted_track_has_a_valid_unique_60s_observation_in_both_cameras",
            ],
            "eligibility_is_independent_of_predictions_truth_and_scores": True,
            "report_full_roster_eligibility_and_exclusion_counts": True,
            "score_both_arms_on_the_same_conditional_roster": True,
        },
        "inference_scope": "descriptive_screening_only_no_population_accuracy_or_significance_claim_from_development_batch",
    }


def arm_configurations():
    return {arm: four_arm.configuration(arm) for arm in ARMS}


def planned_execution_order(scenes):
    """Alternate C/L first position within each cell to balance order effects."""
    order = []
    for scene in scenes:
        require(isinstance(scene, dict), "Scene registration must be an object")
        index = scene.get("index")
        require(type(index) is int and index >= 0, "Scene registration index must be a non-negative integer")
        first = ("C", "L") if index % 2 == 0 else ("L", "C")
        order.append({"opaque_id": scene["opaque_id"], "arm_order": list(first)})
    return order


def _result_has_tracking(result):
    return isinstance(result, dict) and isinstance(result.get("tracking"), dict)


def public_receipts_ready(terminals, results):
    """Check that both arms have replayable public receipts before eligibility."""
    if set(terminals) != set(ARMS) or set(results) != set(ARMS):
        return False
    for arm in ARMS:
        terminal = terminals[arm]
        if not isinstance(terminal, dict) or terminal.get("arm") != arm:
            return False
        if terminal.get("status") not in LOCK_TERMINAL_STATES:
            return False
        if terminal.get("status") == "wall_timeout" or not _result_has_tracking(results[arm]):
            return False
    return True


def three_epoch_eligibility(results, camera, config, *, admitted, middle_document, terminals=None):
    """Build the prediction-independent common three-epoch eligibility result."""
    if terminals is not None and not public_receipts_ready(terminals, results):
        return False, "missing_validated_tracking"
    if set(results) != set(ARMS) or any(not _result_has_tracking(results[arm]) for arm in ARMS):
        return False, "missing_validated_tracking"

    track = results[ARMS[0]]["tracking"]
    if any(results[arm]["tracking"] != track for arm in ARMS[1:]):
        return False, "tracking_differs_between_arms"

    batch, decision = admitted(track, camera, config)
    if batch is None:
        return False, "two_epoch_admission_failed"
    document, missing = middle_document(batch, track, camera)
    if document is None:
        return False, "missing_middle_observations"
    require(decision.get("admitted") is True and not any(missing.values()),
            "Inconsistent C/L three-epoch eligibility")
    return True, "complete"


def prediction_lock(*, registration_sha256, roster, scene_artifacts, shared_tracking_sha256):
    """Create a C/L-only prediction lock document."""
    require(len(roster) == len(set(roster)), "Prediction roster contains duplicate IDs")
    require(set(scene_artifacts) == set(ARMS), "Prediction lock arm set differs from C/L")
    require(all(set(scene_artifacts[arm]) == set(roster) for arm in ARMS),
            "Prediction lock scene roster differs between C/L arms")
    require(all({"worker.log", "terminal.json"} <= scene_artifacts[arm][sid].keys()
                for arm in ARMS for sid in roster),
            "Prediction lock requires every C/L terminal and worker log")
    require(set(shared_tracking_sha256) == set(roster), "Shared tracking lock roster differs")
    return {
        "protocol": "v4-fresh-development-cl-v1",
        "registration_sha256": registration_sha256,
        "roster": list(roster),
        "arms": list(ARMS),
        "shared_tracking_sha256": shared_tracking_sha256,
        "scene_artifacts": scene_artifacts,
    }


def verify_prediction_lock(lock, *, registration_sha256, roster):
    require(lock["protocol"] == "v4-fresh-development-cl-v1", "Prediction lock protocol differs")
    require(lock["registration_sha256"] == registration_sha256
            and lock["roster"] == list(roster)
            and lock["arms"] == list(ARMS), "Prediction lock differs from C/L registration")
    require(set(lock["scene_artifacts"]) == set(ARMS)
            and all(set(lock["scene_artifacts"][arm]) == set(roster) for arm in ARMS),
            "Prediction lock scene artifacts are not C/L-complete")
    require(all({"worker.log", "terminal.json"} <= lock["scene_artifacts"][arm][sid].keys()
                for arm in ARMS for sid in roster),
            "Prediction lock has missing C/L terminal artifacts")
    require(set(lock["shared_tracking_sha256"]) == set(roster),
            "Prediction lock shared tracking roster differs")
    return True


def tracking_digest(tracking):
    return sha256(canonical_json(tracking)).hexdigest()
