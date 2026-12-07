"""Derive mutually exclusive original C/U failure stages from locked receipts."""

from collections import Counter
import json

from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require

RANK = "runs/20261124_v4_cu_shortlist_rank_diagnostics_v1"
REFIT = "runs/20261124_v4_cu_outside_mapping_refit_v1"
HANDOFF = "runs/20261124_v4_cu_f0_doublefit_full_u_v1"
S7063 = "runs/20261124_v4_cu_s7063_refit_v1"
PINNED = {
    f"{RANK}/analysis.json": "9e780dffa6a2ee276fb26a9e5d9975160bc426b4a35ec2d9fa3a5591617eee6f",
    f"{RANK}/verification.json": "30512d9ed4b67489b09f7d4633f5ec404c10307fc95f384f35e0b8ebecbfc073",
    f"{REFIT}/analysis.json": "ff0d5e5d75d1c7ec37ce4ab80075d01f2ab41304af95fdb7096b8f8698983068",
    f"{REFIT}/verification.json": "a73cc70bdcf3d09a034a826a8766fde0d5044152cdc6da6d42ffa18c5d49cfdc",
    f"{HANDOFF}/analysis.json": "a798f1220300f8273927f3982bb5eb386556ba32a81af13a93f608bedd70dc7d",
    f"{HANDOFF}/verification.json": "086ccd9230a4de138986f7ef70e67a3baaee81f7b884c0b47f9a1c7788935caa",
    f"{S7063}/analysis.json": "609ed58eaa64aaeb195e5c9619d3af2f6b5f4236b3e4ee785d49c12338b941a3",
    f"{S7063}/verification.json": "a04b749fd5ffd4b2b10376ed96d2401f2e755cab0b853e4c694efb3c7f295ef0",
}
STAGES = ("not_admitted", "admitted_subset_only", "outside_top32", "in_top32_wrong", "scene_exact")
WIDTH = 32


def _inputs(run, replay_flag):
    analysis = load(ROOT / run / "analysis.json")
    verified = load(ROOT / run / "verification.json")
    require(verified[replay_flag] is True and verified["analysis_sha256"] == PINNED[f"{run}/analysis.json"],
            f"Missing locked verification: {run}")
    return analysis, verified


def _stage(row):
    scope, exact = row["mapping_scope"], row["scene_exact"]["U"]
    if scope in ("not_admitted", "admitted_subset_only"):
        require(not exact, "Whole-scene match without complete common tracks")
        return scope, None
    require(scope == "full_common_set", "Unknown common-track scope")
    rank = row["rank"]["true_mapping_rank"]
    require(type(rank) is int and rank > 0 and (not exact or rank <= WIDTH), "Inconsistent truth coverage")
    return ("scene_exact" if exact else "outside_top32" if rank > WIDTH else "in_top32_wrong"), rank


def _counts(rows):
    counts = Counter(r["first_stage"] for r in rows)
    return {"families": len(rows), **{stage: counts[stage] for stage in STAGES}}


def derive():
    check_hashes(ROOT, PINNED)
    ranked, rank_verify = _inputs(RANK, "all_frozen_top32_replayed")
    refits, _ = _inputs(REFIT, "numerical_replay")
    handed, _ = _inputs(HANDOFF, "exact_replay")
    s7063, _ = _inputs(S7063, "exact_replay")
    rows = []
    for old in ranked["cases"]:
        key = f"{old['batch']}/{old['opaque_id']}"
        stage, position = _stage(old)
        case = refits["cases"].get(key)
        require((stage == "outside_top32") == (case is not None), f"Out-of-list witness coverage differs: {key}")
        row = {"case": key, "batch": old["batch"], "design_n": old["design_n"], "baseline_km": old["baseline_km"],
               "first_stage": stage, "true_mapping_rank": position, "admission_reasons": old["admission_reasons"]}
        if case is not None:
            d = case["result"]
            require(case["reference_proxy_rank"] == position, f"Witness rank differs: {key}")
            row["chosen_mapping_diagnostic"] = {"comparison": d["comparison"],
                                                   "delta_J": d["J_reference_minus_frozen_winner"]}
        rows.append(row)
    rows.sort(key=lambda r: r["case"])
    keys = {r["case"]: r for r in rows}
    require(len(keys) == len(rows) == 64 and set(keys) == set(rank_verify["case_sha256"]), "Original roster differs")
    by_batch = {batch: _counts([r for r in rows if r["batch"] == batch]) for batch in ("pilot", "fresh")}
    require(all(group["families"] == 32 for group in by_batch.values()), "Original cohort sizes differ")
    diagnostics = [r["chosen_mapping_diagnostic"] for r in rows if "chosen_mapping_diagnostic" in r]
    patched = []
    for batch, result in sorted(handed["batches"].items()):
        for row in result["rows"]:
            key = f"{batch}/{row['opaque_id']}"
            require(keys[key]["first_stage"] == "not_admitted" and row["prior_U"]["terminal"] == "refused"
                    and row["mapping_scope"] == "full_common_set", f"Unexpected handoff: {key}")
            patched.append({"case": key, "scene_exact": row["scene_exact"], "association_FP": row["edges"]["FP"]})
    require(len(patched) == len({r["case"] for r in patched}) == 4, "Unexpected handoff roster")
    [remaining] = [row for row in patched if not row["scene_exact"]]
    require(s7063["case"] == "full_window_handoff/" + remaining["case"] and s7063["numerical_diagnostic_only"],
            "Handoff witness points to a different case")
    return {"scope": "two_original_frozen_U_development_cohorts_not_an_independent_validation",
            "original": {"by_batch": by_batch, "combined": _counts(rows), "rows": rows},
            "out_of_list_diagnostic": {"specified_correct_mappings": len(diagnostics),
                                        "lower_J_than_frozen_winner": sum(d["comparison"] == "lower_J" for d in diagnostics)},
            "handoff_separate_from_original": {"rows": patched, "scene_exact": sum(r["scene_exact"] for r in patched),
                                                "new_association_FP": sum(r["association_FP"] for r in patched),
                                                "remaining_case": remaining["case"], "known_mapping_J": s7063["value"]["reference_fit"]["J"],
                                                "frozen_winner_J": s7063["value"]["frozen_U_winner_J"]},
            "source_sha256": digest(ROOT / "scripts/audit_v4_cu_failure_funnel_20261124.py"), "input_sha256": PINNED,
            "locked_development_receipts_read": True, "raw_images_or_label_archives_read": False,
            "formal_assets_accessed": False, "association_solver_runs": 0}


if __name__ == "__main__":
    print(json.dumps(derive(), sort_keys=True, indent=2, allow_nan=False))
