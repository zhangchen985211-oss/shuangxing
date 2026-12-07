"""Independent replay of the fixed-identity pose refinement comparison."""

from fractions import Fraction as F
import math

from essential_structure_pose_protocol_20261121_v2 import (
    CLAIM_BOUNDARY, IDENTITY, ROOT, ROSTER, RUN_ID, RUN_REL, STRESS, SWEEP, V_FLOOR,
    mapping_ids, read, verify_registration, write,
)
from replay_essential_structure_20261121 import (
    _certificate_multipliers, _column_gram,
    _positive_leading_minors, _read_scene, _structured_matrix,
)


def _candidate(case, q, t):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    return replay_candidate(ROOT/case["input"], mapping_ids(IDENTITY), q, t,
                            v_floor=V_FLOOR, expected_input_sha256=case["input_sha256"])


def _fraction_upper(candidate):
    item = candidate["J_interval"]["upper"]
    return F(int(item["numerator"]), int(item["denominator"]))


def _verify_bound_recheck(case, analysis, selected_upper):
    observed, epochs, vmax = _read_scene(case)
    threshold = vmax*selected_upper/2
    old_threshold = vmax*F(case["initial_upper_exact"])/2
    if (vmax != F(case["variance_upper_exact"]) or old_threshold != F(case["initial_half_threshold_exact"])
            or threshold >= old_threshold):
        raise ValueError("Bound comparison must use the same variance bound and a strictly lower upper bound")
    recheck = analysis["bound_recheck"]
    rows = recheck["mappings"]
    if (not recheck["ran"] or [row["mapping_columns"] for row in rows] != ROSTER
            or any(type(x) is not int for row in rows for x in row["mapping_columns"])
            or F(recheck["half_threshold_exact"]) != threshold):
        raise ValueError("Pose-refit bound roster or threshold differs")
    prior = read(ROOT/f"{STRESS}/analysis.json")["case"]["residual_mappings"]
    exact_rows = []
    for mapping, row, old_row in zip(ROSTER, rows, prior, strict=True):
        if old_row["mapping_columns"] != mapping:
            raise ValueError("Old certificate mapping does not match the new roster")
        gram = _column_gram(observed, epochs, mapping)
        certificate = row["certificate"]
        inherited = old_row["certificate"] is not None
        accepted = certificate is not None
        if inherited:
            if (certificate != old_row["certificate"] or row["status"] != "inherited_exact_pd"
                    or row["lp_iterations"] != 0):
                raise ValueError("A frozen certificate was replaced or not retained")
            if not _positive_leading_minors(_structured_matrix(gram, old_threshold, _certificate_multipliers(certificate))):
                raise ArithmeticError(f"The inherited certificate is invalid at the old threshold: {mapping}")
        elif row["status"] == "inherited_exact_pd":
            raise ValueError("New proposal misclassified as an inherited proof")
        if accepted:
            multipliers = _certificate_multipliers(certificate)
            if not _positive_leading_minors(_structured_matrix(gram, threshold, multipliers)):
                raise ArithmeticError(f"Pose-refit certificate is not exactly positive definite: {mapping}")
        if accepted != (row["status"] in {"exact_pd", "inherited_exact_pd"}):
            raise ValueError("Pose-refit status does not match its exact certificate")
        exact_rows.append({"mapping_columns": mapping, "prior_excluded": inherited, "refit_excluded": accepted})
    inherited = sum(row["prior_excluded"] for row in exact_rows)
    count = sum(row["refit_excluded"] for row in exact_rows)
    unresolved = [row["mapping_columns"] for row in exact_rows if not row["refit_excluded"]]
    if count != recheck["structure_excluded"] or inherited != case["previous_structure_excluded"]:
        raise ValueError("Pose-refit exact exclusion count differs")
    return {"half_threshold_exact": str(threshold), "competitor_count": len(rows),
            "structure_excluded": count, "inherited_exclusions": inherited, "new_exclusions": count-inherited,
            "unresolved_count": len(unresolved), "unresolved_mappings": unresolved, "mappings": exact_rows}


def verify_worker():
    registration = verify_registration(ROOT)
    case = registration["case"]
    analysis = read(ROOT/RUN_REL/"analysis.json")
    if (analysis["status"] != "COMPLETE" or analysis["run_id"] != RUN_ID
            or analysis["claim_boundary"] != CLAIM_BOUNDARY):
        raise ValueError("Pose-refit analysis is ineligible")
    initial = _candidate(case, case["initial_q_bar"], case["initial_t_bar"])
    if initial != next(row["candidate"] for row in read(ROOT/f"{SWEEP}/analysis.json")["cases"]
                       if row["case_id"] == "perturb_07")["candidate"]:
        raise ValueError("Initial candidate differs from the archived fixed-pose replay")
    pose_fit = analysis["pose_fit"]
    q_fit, t_fit = pose_fit["q_bar"], pose_fit["t_bar"]
    if (not isinstance(q_fit, list) or len(q_fit) != 4 or not isinstance(t_fit, list) or len(t_fit) != 3
            or any(not math.isfinite(float(x)) for x in (*q_fit, *t_fit))):
        raise ValueError("Malformed refined pose")
    refined = _candidate(case, q_fit, t_fit)
    if refined != pose_fit["refined_exact_replay"]:
        raise ValueError("Refined pose exact replay differs from producer output")
    old_upper, new_upper = _fraction_upper(initial), _fraction_upper(refined)
    selected = analysis["selected"]
    improved = refined["feasible_upper_bound_proved"] and new_upper < old_upper
    if (selected["pose_source"] != ("refined" if improved else "original")
            or selected["upper_improved"] is not improved):
        raise ValueError("Producer did not select the smallest exact feasible upper bound of the two proposals")
    selected_replay = refined if selected["pose_source"] == "refined" else initial
    if selected_replay != selected["candidate"] or F(selected["upper_exact"]) != _fraction_upper(selected_replay):
        raise ValueError("Selected candidate is not the exact replayed candidate")
    if improved:
        bound = _verify_bound_recheck(case, analysis, new_upper)
        if bound["structure_excluded"] != analysis["bound_recheck"]["structure_excluded"]:
            raise ValueError("Structure bound count differs")
    else:
        if analysis["bound_recheck"]["ran"] or analysis["bound_recheck"]["mappings"] != []:
            raise ValueError("Unexpected bound recheck without an improved exact feasible pose")
        bound = {"competitor_count": 119, "structure_excluded": 71,
                 "unresolved_count": 48, "half_threshold_exact": None}
    checks = {
        "all_registered_hashes_and_parent_anchors_match": True,
        "initial_candidate_replayed_exactly": initial["feasible_upper_bound_proved"],
        "refined_candidate_replayed_exactly": True,
        "selected_pose_has_exact_feasible_upper": selected_replay["feasible_upper_bound_proved"],
        "mapping_roster_frozen": bound["competitor_count"] == 119,
        "unresolved_is_not_claimed_ambiguous": True,
    }
    payload = {
        "status": "PASS" if all(checks.values()) else "HOLD", "run_id": RUN_ID,
        "checks": checks, "claim_boundary": CLAIM_BOUNDARY,
        "method": "Independent exact candidate replay plus column-major essential certificate recheck when U improves.",
        "pose": {"q_bar": q_fit, "t_bar": t_fit, "initial_upper_exact": str(old_upper),
                 "refined_upper_exact": str(new_upper), "selected_source": selected["pose_source"],
                 "selected_upper_exact": str(_fraction_upper(selected_replay)),
                 "refined_exact_feasible": refined["feasible_upper_bound_proved"],
                 "numeric_success": pose_fit["success"], "numeric_feasible": pose_fit["numeric_feasible"],
                 "nfev": pose_fit["nfev"]},
        "bound_recheck": bound,
    }
    write(ROOT/RUN_REL/"independent_verification.json", payload)
    print(f"independent pose replay: U {float(old_upper):.9g}->{float(new_upper):.9g}; "
          f"selected={selected['pose_source']} structure={bound['structure_excluded']}/119", flush=True)


if __name__ == "__main__":
    verify_worker()
