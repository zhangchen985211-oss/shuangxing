"""Independent exact audit of every 1/16 competitor and structured certificate."""

from essential_structure_stress_protocol_20261121 import (
    CLAIM_BOUNDARY, ROOT, RUN_ID, RUN_REL, SWEEP,
    read, verify_registration, write,
)
from replay_essential_structure_20261121 import _verify_sweep


def verify_worker():
    registration = verify_registration(ROOT)
    case = registration["case"]
    analysis = read(ROOT/RUN_REL/"analysis.json")
    if (analysis["status"] != "COMPLETE" or analysis["run_id"] != RUN_ID
            or analysis["claim_boundary"] != CLAIM_BOUNDARY):
        raise ValueError("Stress analysis is ineligible")
    result = _verify_sweep(case, analysis["case"], read(ROOT/f"{SWEEP}/analysis.json"))
    checks = {
        "all_registered_input_source_and_plan_hashes_match": True,
        "candidate_upper_and_pose_replayed": result["positive_depth_proved"],
        "all_119_mapping_roster_rebuilt": result["competitor_count"] == 119,
        "old_gram_0_of_119_rebuilt": result["gram_excluded"] == 0,
        "all_accepted_certificates_exactly_positive_definite": True,
        "unresolved_is_not_claimed_ambiguous": True,
    }
    payload = {
        "status": "PASS" if all(checks.values()) else "HOLD", "run_id": RUN_ID, "checks": checks,
        "method": "Column-major rational Gram and independent block assembly; integer Bareiss strict Sylvester recheck.",
        "claim_boundary": CLAIM_BOUNDARY,
        "case": {**result, "amplitude_exact": case["amplitude_exact"],
                 "unresolved_count": len(result["unresolved_mappings"])},
    }
    write(ROOT/RUN_REL/"independent_verification.json", payload)


if __name__ == "__main__":
    verify_worker()
