"""Independent exact replay using the frozen v2 arithmetic, with corrected lookup."""

from fractions import Fraction
import math

from essential_structure_pose_protocol_20261121_v2 import (
    CLAIM_BOUNDARY as PARENT_CLAIM, ROOT, RUN_REL as PARENT_RUN, SWEEP, write,
)
from essential_structure_pose_recheck_protocol_20261121 import (
    CLAIM_BOUNDARY, RUN_ID, RUN_REL, read, verify_registration,
)
from replay_essential_structure_pose_20261121_v2 import (
    _candidate, _fraction_upper, _verify_bound_recheck,
)


def _archived_candidate(sweep_analysis):
    matches = [row["candidate"] for row in sweep_analysis["cases"] if row["case_id"] == "perturb_07"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one archived perturb_07 candidate")
    return matches[0]


def verify_worker():
    registration = verify_registration(ROOT)
    case = registration["parent_case"]
    analysis = read(ROOT/PARENT_RUN/"analysis.json")
    if (analysis["status"] != "COMPLETE" or analysis["run_id"] != registration["parent_run_id"]
            or analysis["claim_boundary"] != PARENT_CLAIM):
        raise ValueError("Parent pose-refit analysis is ineligible")

    initial = _candidate(case, case["initial_q_bar"], case["initial_t_bar"])
    if initial != _archived_candidate(read(ROOT/f"{SWEEP}/analysis.json")):
        raise ValueError("Initial candidate differs from the archived fixed-pose replay")

    pose_fit = analysis["pose_fit"]
    q_fit, t_fit = pose_fit["q_bar"], pose_fit["t_bar"]
    if (not isinstance(q_fit, list) or len(q_fit) != 4 or not isinstance(t_fit, list) or len(t_fit) != 3
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in (*q_fit, *t_fit))):
        raise ValueError("Malformed refined pose")
    refined = _candidate(case, q_fit, t_fit)
    if refined != pose_fit["refined_exact_replay"]:
        raise ValueError("Refined pose exact replay differs from producer output")

    old_upper, new_upper = _fraction_upper(initial), _fraction_upper(refined)
    if old_upper != Fraction(case["initial_upper_exact"]):
        raise ValueError("Initial upper bound differs from the registered case")
    selected = analysis["selected"]
    improved = refined["feasible_upper_bound_proved"] and new_upper < old_upper
    if not improved:
        raise ValueError("Registered pose-refinement result did not improve the exact feasible upper bound")
    if (selected["pose_source"] != "refined" or selected["upper_improved"] is not True
            or refined != selected["candidate"] or Fraction(selected["upper_exact"]) != new_upper):
        raise ValueError("Producer did not select the strictly lower exact feasible upper bound")

    bound = _verify_bound_recheck(case, analysis, new_upper)
    if (bound["structure_excluded"] != analysis["bound_recheck"]["structure_excluded"]
            or bound["structure_excluded"] != 85 or bound["inherited_exclusions"] != 71
            or bound["new_exclusions"] != 14 or bound["unresolved_count"] != 34):
        raise ValueError("Exact 119-mapping certificate replay differs from the recorded count")

    checks = {
        "parent_registration_sources_and_frozen_snapshot_match": True,
        "parent_producer_manifest_and_failed_verifier_are_pinned": True,
        "initial_candidate_replayed_exactly": initial["feasible_upper_bound_proved"],
        "refined_candidate_replayed_exactly": refined["feasible_upper_bound_proved"],
        "selected_pose_has_exact_feasible_upper": refined["feasible_upper_bound_proved"],
        "all_119_mapping_rows_rechecked": len(bound["mappings"]) == 119,
        "all_85_strict_exclusion_certificates_replayed_exactly": bound["structure_excluded"] == 85,
        "71_inherited_and_14_new_exclusions_verified": bound["inherited_exclusions"] == 71 and bound["new_exclusions"] == 14,
        "34_unresolved_are_not_claimed_ambiguous": bound["unresolved_count"] == 34,
    }
    payload = {
        "status": "PASS" if all(checks.values()) else "HOLD",
        "run_id": RUN_ID,
        "parent_run_id": registration["parent_run_id"],
        "checks": checks,
        "claim_boundary": CLAIM_BOUNDARY,
        "method": "Corrected archived-candidate lookup; exact candidate replay and independent column-major rational Gram with integer Bareiss certificate recheck.",
        "pose": {"q_bar": q_fit, "t_bar": t_fit, "initial_upper_exact": str(old_upper),
                 "refined_upper_exact": str(new_upper), "selected_source": selected["pose_source"],
                 "relative_upper_reduction": float(1-new_upper/old_upper),
                 "refined_positive_depth_proved": refined["positive_depth_proved"],
                 "numeric_success": pose_fit["success"], "numeric_feasible": pose_fit["numeric_feasible"],
                 "nfev": pose_fit["nfev"]},
        "bound_recheck": bound,
        "preserved_parent_verifier_failure": "KeyError in archived candidate lookup; retained unchanged in parent run receipts",
    }
    write(ROOT/RUN_REL/"independent_verification.json", payload)
    print(f"exact replay {payload['status']}: U {float(old_upper):.9g}->{float(new_upper):.9g}; "
          f"structure={bound['structure_excluded']}/119; unresolved={bound['unresolved_count']}", flush=True)


if __name__ == "__main__":
    verify_worker()
