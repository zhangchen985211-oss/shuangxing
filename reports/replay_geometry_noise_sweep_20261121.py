"""Independent exact replay of the fixed-pose perturbation sweep."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json

from audit_geometry_noise_sweep_20261121 import ROOT, RUN
from replay_geometry_identifiability_20261121 import (
    _bareiss_positive_definite, _fraction_from_record, _gram, _raw_scene,
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_worker():
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    registration = _read(RUN/"registration.json")
    catalogue = _read(RUN/"cases.json")
    analysis = _read(RUN/"analysis.json")
    if len(catalogue["cases"]) != 8 or len(analysis["cases"]) != 8:
        raise ValueError("Registered sweep must contain exactly eight cases")
    results = []
    for case, row in zip(catalogue["cases"], analysis["cases"], strict=True):
        if (case["case_id"] != row["case_id"] or case["amplitude_exact"] != row["amplitude_exact"]
                or row["input_sha256"] != registration["input_sha256"][case["input"]]):
            raise ValueError("Case identity mismatch")
        public = ROOT/case["input"]
        digest = row["input_sha256"]
        observed, epochs, _, sigma = _raw_scene(public, digest)
        candidate = replay_candidate(public, [[10+i,100+i] for i in range(5)], catalogue["q_bar"],
                                     catalogue["t_bar"], v_floor=catalogue["v_floor"],
                                     expected_input_sha256=digest)
        if candidate != row["candidate"] or not candidate["feasible_upper_bound_proved"]:
            raise ValueError("Fresh feasible candidate replay differs")
        certificate = row["competition_certificate"]
        if (certificate["input_sha256"] != digest or certificate["incumbent_columns"] != list(range(5))
                or certificate["permutation_count"] != 119 or certificate["shift_bits"] != registration["proposal"]["shift_bits"]):
            raise ValueError("Certificate identity or roster mismatch")
        stored = {tuple(item["mapping_columns"]): item for item in certificate["competitors"]}
        expected = set(itertools.permutations(range(5))) - {tuple(range(5))}
        if (len(certificate["competitors"]) != 119 or len(stored) != 119 or set(stored) != expected
                or list(stored) != sorted(expected) or len(row["threshold_pass_by_mapping_order"]) != 119):
            raise ValueError("Competitor roster is incomplete or duplicated")
        floor = Fraction.from_float(float(catalogue["v_floor"]))
        vmax = max(2*sigma*sigma, floor)
        if vmax != Fraction(certificate["variance_upper_exact"]):
            raise ValueError("Variance upper bound differs")
        upper = _fraction_from_record(candidate["J_interval"]["upper"])
        exact_rows = []
        for mapping in sorted(expected):
            item = stored[mapping]
            if type(item["shift_numerator"]) is not int or not 0 <= item["shift_numerator"] <= 15*(1 << certificate["shift_bits"]):
                raise ValueError("Invalid shift numerator")
            shift = Fraction(item["shift_numerator"], 1 << certificate["shift_bits"])
            matrix = _gram(observed, epochs, mapping)
            positive, _ = _bareiss_positive_definite(matrix, shift) if shift > 0 else (False, [])
            lower = 2*shift/vmax if positive else Fraction(0)
            threshold_positive, _ = _bareiss_positive_definite(matrix, vmax*upper/2)
            if (positive != item["positive_shift_proved"] or lower != Fraction(item["lower_exact"])
                    or threshold_positive != row["threshold_pass_by_mapping_order"][len(exact_rows)]):
                raise ValueError(f"Independent Bareiss replay differs for {case['case_id']} {mapping}")
            exact_rows.append({"mapping_columns": list(mapping), "lower_exact": str(lower),
                               "shift_proved": positive, "threshold_excludes": threshold_positive})
        minimum = min(Fraction(item["lower_exact"]) for item in exact_rows)
        excluded = sum(Fraction(item["lower_exact"]) > upper for item in exact_rows)
        threshold_excluded = sum(item["threshold_excludes"] for item in exact_rows)
        if (minimum != Fraction(row["minimum_wrong_lower_exact"])
                or minimum != Fraction(certificate["minimum_lower_exact"])
                or upper != Fraction(row["candidate_upper_exact"])
                or minimum-upper != Fraction(row["gap_lower_exact"])
                or excluded != row["excluded_count"] or threshold_excluded != row["threshold_pass_count"]
                or not row["candidate_feasible"] or excluded > threshold_excluded):
            raise ValueError("Sweep summary differs from independent exact recomputation")
        results.append({"case_id": case["case_id"], "amplitude_exact": case["amplitude_exact"],
                        "input_sha256": digest, "candidate_upper_exact": str(upper),
                        "minimum_wrong_lower_exact": str(minimum), "gap_lower_exact": str(minimum-upper),
                        "excluded_count": excluded, "threshold_pass_count": threshold_excluded,
                        "competitor_count": 119,
                        "positive_depth_proved": True})
        print(f"independent sweep replay {case['case_id']}: quarter={excluded}/119 threshold={threshold_excluded}/119", flush=True)
    checks = {
        "registered_input_hashes": all(_sha(ROOT/name) == digest
                                        for name, digest in registration["input_sha256"].items()),
        "all_amplitudes_match_registration": [c["amplitude_exact"] for c in catalogue["cases"]]
        == registration["amplitudes_exact"],
        "zero_and_weak_inputs_reproduce_parent_anchors": [analysis["cases"][0]["input_sha256"],
                                                           analysis["cases"][1]["input_sha256"]]
        == registration["zero_and_weak_anchor_input_sha256"],
        "all_candidate_and_mapping_replays_pass": all(row["positive_depth_proved"]
                                                      and row["competitor_count"] == 119 for row in results),
        "failed_gap_is_not_called_ambiguous": analysis["claim_boundary"].endswith("never proof of ambiguity."),
    }
    payload = {"status": "PASS" if all(checks.values()) else "HOLD", "checks": checks,
               "cases": results,
               "method": "Exact normalized-binary64 candidate replay plus independent rational Gram/Bareiss replay."}
    with (RUN/"independent_verification.json").open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"independent verification {payload['status']}", flush=True)


if __name__ == "__main__":
    verify_worker()
