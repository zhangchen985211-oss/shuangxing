"""Reconcile frozen v4.1 role aggregates without opening per-family payloads."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/v4_1_stratified_results_audit_20261122.json"
CANDIDATE = "exact_f0_norm_r2_one_subset_v1"
ROLES = ("select", "check", "test")
DESIGN = {"6": 10, "8": 10}
SOURCE = {
    "g1": ("v4_1_sealed_generation_receipt_20261120.json", "1ea23b02d2aaeabe2067d419bd6fe6685ffe53c7d29e093be05c8458daf8415e"),
    "select_registration": ("20261120_v4_1_select_v1_registration.json", "f9639e34454ac03da2c0a38a8cc9c80220ff26c39db91f3d5ae767583ea17e01"),
    "tail_registration": ("20261120_v4_1_check_test_v1_registration.json", "4029c0befbc946dcc0343fbd1a318a11bac36ec56abf0d221cca76c2be2a599b"),
    "select": ("20261120_v4_1_select_v1_receipt.json", "9988d549abf0376e31831f7781e707247e87b8777a79f13a237da1b28e886573"),
    "check": ("20261120_v4_1_check_test_v1_check_receipt.json", "5ec61972dfe9a20efff48080307947c5ea570f90c83fd21019d42b6d5843435c"),
    "test": ("20261120_v4_1_check_test_v1_test_receipt.json", "0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f"),
}
EDGE_KEYS = ("TP", "FP", "FN")
LOSS_KEYS = ("front_end", "admission", "association_misses", "extra_edges")
TIME_KEYS = ("min", "median", "max")


def require(condition, what):
    if not condition:
        raise ValueError(what)


def nonnegative_count(value):
    return type(value) is int and value >= 0


def summarize_group(group, label, deadline):
    families, exact, candidate, admitted = (group[key] for key in ("families", "scene_exact", "candidate_outputs", "admitted"))
    require(all(map(nonnegative_count, (families, exact, candidate, admitted)))
            and families > 0 and exact <= candidate <= admitted <= families, f"{label}: bad family counts")
    terminal = group["terminal_counts"]
    require(set(terminal) <= {"candidate", "refused"} and all(map(nonnegative_count, terminal.values()))
            and terminal.get("candidate", 0) == candidate and terminal.get("refused", 0) == families - candidate,
            f"{label}: terminal counts disagree or include unexpected outcomes")
    require(group["common_visible"] == {"full": families}, f"{label}: not all families have the full common-visible set")

    edge, loss = group["edge_counts"], group["attributed_losses"]
    require(edge["family_denominator"] == loss["family_denominator"] == families
            and all(nonnegative_count(edge[k]) for k in EDGE_KEYS)
            and all(nonnegative_count(loss[k]) for k in LOSS_KEYS)
            and sum(loss[k] for k in LOSS_KEYS[:3]) == edge["FN"] and loss["extra_edges"] == edge["FP"],
            f"{label}: edge losses or their family denominator disagree")
    timing = group["on_time_verified_commit_wall_s"]
    require(set(timing) == set(TIME_KEYS) and all(type(value) in (float, int) and math.isfinite(value) for value in timing.values())
            and 0 < timing["min"] <= timing["median"] <= timing["max"] < deadline, f"{label}: invalid commit timing")
    return {"families": families, "scene_exact": exact, "candidate_outputs": candidate,
            "admitted": admitted, "refused": families - candidate,
            "edge_counts": {k: edge[k] for k in EDGE_KEYS}, "attributed_losses": {k: loss[k] for k in LOSS_KEYS},
            "verified_commit_wall_s": timing}


def reconcile_partition(total, parts, label):
    for key in ("families", "scene_exact", "candidate_outputs", "admitted", "refused"):
        require(sum(row[key] for row in parts.values()) == total[key], f"{label}: totals disagree for {key}")
    for field, keys in (("edge_counts", EDGE_KEYS), ("attributed_losses", LOSS_KEYS)):
        for key in keys:
            require(sum(row[field][key] for row in parts.values()) == total[field][key], f"{label}: totals disagree for {field}/{key}")
    timing = total["verified_commit_wall_s"]
    require(timing["min"] == min(row["verified_commit_wall_s"]["min"] for row in parts.values())
            and timing["max"] == max(row["verified_commit_wall_s"]["max"] for row in parts.values()),
            f"{label}: timing extrema do not reconcile")


def summarize_role(aggregate, role, deadline):
    require(aggregate["assigned_role"] == role and aggregate["confirmed"] == 0
            and aggregate["wrong_confirmation_risk"] is None and aggregate["public_release"] is False,
            f"{role}: candidate-only scope changed")
    total = summarize_group(aggregate["all"], role, deadline)
    by_design = {key: summarize_group(group, f"{role}:N={key}", deadline) for key, group in aggregate["design_strata"].items()}
    require({key: group["families"] for key, group in by_design.items()} == DESIGN, f"{role}: design denominator changed")
    for key, group in by_design.items():
        require(group["edge_counts"]["TP"] + group["edge_counts"]["FN"] == int(key) * group["families"],
                f"{role}: full common-visible target count does not match N={key}")
    by_baseline = {key: summarize_group(group, f"{role}:baseline={key}", deadline)
                   for key, group in aggregate["baseline_subgroups_descriptive_only"].items()}
    require(set(by_baseline) == {"0.3", "3.0"}, f"{role}: descriptive baseline groups changed")
    reconcile_partition(total, by_design, f"{role}:design")
    reconcile_partition(total, by_baseline, f"{role}:baseline")
    exact_rate = sum(Fraction(row["scene_exact"], row["families"]) for row in by_design.values()) / len(by_design)
    require(aggregate["equal_stratum_scene_exact_rate"] == float(exact_rate), f"{role}: equal-weight scene rate changed")
    return {"overall": total, "by_design_n": by_design, "by_baseline_km_descriptive_only": by_baseline,
            "equal_stratum_scene_exact_rate": float(exact_rate), "confirmed": 0, "wrong_confirmation_risk": None}


def _binomial_cdf(failures, trials, p):
    return sum(math.comb(trials, k) * p**k * (1 - p)**(trials - k) for k in range(failures + 1))


def validate_test_interval(by_design, interval):
    upper = interval["upper_by_stratum"]
    require(interval["status"] == "CONDITIONAL_STRATIFIED_BINOMIAL_UPPER"
            and interval["estimand"] == "scene_exact_failure_not_confirmation_risk"
            and interval["assumptions"] == "within_each_design_stratum_independent_identically_distributed_families_under_frozen_synthetic_generator"
            and interval["per_stratum_tail"] == .025 and interval["simultaneous_coverage"] == .95
            and set(upper) == set(by_design), "test: conditional interval scope changed")
    tail, tolerance = Fraction(1, 40), Fraction(1, 10**12)
    for key, group in by_design.items():
        trials = group["families"]
        failures = trials - group["scene_exact"]
        bound = Fraction(upper[key])
        if failures == trials:
            require(bound == 1, f"test:N={key}: all failures require upper one")
        else:
            require(0 <= bound <= 1 and _binomial_cdf(failures, trials, max(0, bound - tolerance)) >= tail
                    >= _binomial_cdf(failures, trials, min(1, bound + tolerance)), f"test:N={key}: tail inversion disagrees")
    require(math.isclose(interval["equal_weight_upper"], sum(upper.values()) / len(upper), rel_tol=0, abs_tol=1e-15),
            "test: conditional equal-weight upper mismatch")
    return interval


def audit(root=ROOT):
    sources, receipt = {}, {}
    for key, (name, expected) in SOURCE.items():
        relative = Path("reports") / name
        blob = (root / relative).read_bytes()
        require(hashlib.sha256(blob).hexdigest() == expected, f"Frozen receipt changed: {relative}")
        sources[relative.as_posix()] = expected
        receipt[key] = json.loads(blob)
    g1, first, tail = (receipt[k] for k in ("g1", "select_registration", "tail_registration"))
    require(g1["status"] == "G1_SEALED_GENERATION_PASSED_NO_RELEASE_OR_SCORING" and g1["families"] == 60
            and g1["frames"] == 7320 and g1["batch_id"] == first["batch_id"] == tail["batch_id"]
            and g1["role_counts_per_n"] == {n: dict.fromkeys(ROLES, count) for n, count in DESIGN.items()}
            and tail["g1_sha256"] == SOURCE["g1"][1], "Formal batch custody and design do not match")
    job, deadline = first["frozen_worker_job"], first["case_wall_s_strict"]
    require(first["counts_by_design_n"] == tail["counts_by_design_n"] == DESIGN
            and first["candidate_ids_in_order"] == [CANDIDATE] and tail["candidate_id"] == CANDIDATE
            and first["assigned_formal_role"] == "select" and tail["roles_in_order"] == ["check", "test"]
            and tail["select_receipt_sha256"] == SOURCE["select"][1]
            and tail["select_registration_sha256"] == SOURCE["select_registration"][1]
            and job == tail["worker_config_exact_from_select"] and deadline == tail["strict_wall_s"] == 60
            and first["runtime"] == tail["runtime"] and first["runtime_binary_sha256"] == tail["runtime_binary_sha256"]
            and first["cold_process_no_feature_cache"] is True and first["kernel_page_cache_not_evicted"] is True
            and job["address_space_bytes"] == 2**31 and job["solver"]["confirmation_policy"] == "candidate_only"
            and first["formal_scores_used_for_tuning"] is False and tail["no_fit_or_tuning"] is True,
            "Frozen candidate, resource or reporting contract changed")

    roles = {}
    for role in ROLES:
        source = receipt[role]
        is_select = role == "select"
        registration = "select_registration" if is_select else "tail_registration"
        require(source["candidate_id"] == CANDIDATE and source["registration_sha256"] == SOURCE[registration][1],
                f"{role}: receipt does not belong to the frozen candidate")
        if is_select:
            require(source["status"] == "SELECT_COMPLETE_REPLAY_MATCHED" and source["candidate_only"] is True
                    and source["training"] is False and source["method_comparison"] is False, "select: unexpected formal scope")
        else:
            require(source["assigned_role"] == role and source["status"] == "ROLE_COMPLETE_REPLAY_AND_CONTACT_AUDIT_MATCHED"
                    and source["independent_process_replay_matched"] is True and source["public_release"] is False
                    and source["contact_counts"] == dict.fromkeys(("public_mount", "locked_scoring_labels", "locked_replay_labels"), 20),
                    f"{role}: frozen replay or access totals changed")
        roles[role] = summarize_role(source["aggregate"], role, deadline)

    return {
        "status": "passed_frozen_role_strata_reconciliation", "candidate_id": CANDIDATE,
        "sources_sha256": sources, "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "design_unit": "one sequence per base orbital family; whole-scene primary endpoint",
        "roles_pooled": False, "observations_opened_by_audit": False, "labels_opened_by_audit": False,
        "median_source": "from each frozen group receipt; no reconstruction from partition medians",
        "timing_contract": {"clock": "start_of_scene_to_host_verified_commit_excludes_role_lock_and_label_scoring",
                            "strict_case_deadline_s": deadline, "address_space_limit_bytes": job["address_space_bytes"],
                            "fresh_process_per_scene": True, "os_page_cache_evicted": False,
                            "runtime": first["runtime"], "runtime_binary_sha256": first["runtime_binary_sha256"],
                            "gpu_comparison": "not_run"},
        "roles": roles, "test_failure_interval": validate_test_interval(roles["test"]["by_design_n"], receipt["test"]["test_uncertainty"]),
        "scope": "Descriptive synchronous synthetic control results; confirmation risk remains unavailable. Baseline groups are descriptive only.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare with the frozen audit file without writing")
    args = parser.parse_args()
    result = audit()
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.verify:
        require(OUTPUT.read_text(encoding="utf-8") == encoded, "Rebuilt stratified audit changed")
    else:
        with OUTPUT.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    print(json.dumps({"status": result["status"], "roles": list(ROLES), "sources": len(SOURCE),
                      "output": OUTPUT.relative_to(ROOT).as_posix(), "verify_only": args.verify}))


if __name__ == "__main__":
    main()
