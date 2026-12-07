"""Compare one known omitted S7063 mapping against its frozen U winner."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import sys
import time
from resource import RLIMIT_AS, getrlimit

from threadpoolctl import threadpool_info

import audit_v4_cu_epoch_balance_20261124 as coverage
import audit_v4_cu_middle_rank_20261124 as middle
import audit_v4_cu_outside_mapping_refit_20261124 as refit
from v4_candidate_artifacts import check_hashes, digest, load, require

ROOT = coverage.ROOT
OUT = ROOT / "runs/20261124_v4_cu_s7063_refit_v1"
SCREEN = "shuangxing_v4_cu_s7063_refit_20261124"
PARENT_SHA = "20e8a75445a1ec530b1f84c88dc5dc525f1fddf38cb881a4a7dfa975a9376284"
MIDDLE_REPORT = {
    "analysis.json": "66752fab2a990d848fb63410a33c68e792a58b414fa11c9453cfa31c8eb84fa6",
    "verification.json": "5863a94ecbd8ffd116c2eda79bfcd4f52083321b23f025d44a512e035fd74df7",
}
CASE = "full_window_handoff/pilot/S7063"


def _prepare():
    parent = coverage.locked(coverage.OUT / "registration.json", PARENT_SHA)
    require(parent == coverage._registration(), "Frozen input sources have changed")
    check_hashes(middle.OUT, MIDDLE_REPORT)
    check_hashes(coverage.OUT, middle.REFERENCES)
    check_hashes(coverage.handoff.OUT, coverage.HANDOFF_REF)
    audit = load(middle.OUT / "verification.json")
    analysis = load(middle.OUT / "analysis.json")
    require(audit["exact_replay"] and audit["analysis_sha256"] == MIDDLE_REPORT["analysis.json"]
            and analysis["gate_passed"] is False and analysis["coverage_only"], "Missing verified midpoint coverage")
    [row] = [r for r in analysis["rows"] if f"{r['group']}/{r['batch']}/{r['opaque_id']}" == CASE]
    [old] = [r for r in load(coverage.OUT / "analysis.json")["rows"]
             if f"{r['group']}/{r['batch']}/{r['opaque_id']}" == CASE]
    require(row["scope"] == "full_common_set" and row["old_exact"] is False and not row["old_covered"]
            and not row["new_covered"] and old["original_rank"] == row["original_rank"] > coverage.WIDTH
            and old["correct_columns"] == row["correct_columns"], "Inconsistent omitted full mapping")
    key, sid = row["batch"], row["opaque_id"]
    prior_lock = load(coverage.handoff.OUT / "predictions_frozen.json")
    pred_sha = prior_lock["solver_receipt_sha256"][f"{key}/{sid}"]
    old_job = load(coverage.handoff.OUT / "registration.json")
    binding = old_job["input_registrations"][key]
    run = ROOT / "runs" / binding["run_id"]
    public = ROOT / "data/v4_fresh_dev" / binding["data_id"] / "payload/anonymous_stage"
    job = coverage.locked(ROOT / "reports" / f"{run.name}_registration.json", binding["registration_sha256"])
    manifest = coverage.locked(run / "public_manifest.json", binding["public_manifest_sha256"])
    full_lock = coverage.locked(coverage.handoff.full.OUT / "predictions_frozen.json", parent["full_window_public_lock_sha256"])
    case = coverage.handoff._case((run, public, job, None, None, manifest), key, sid, full_lock)
    receipt = coverage.locked(coverage.handoff.OUT / "cases" / key / sid / "prediction.json", pred_sha)
    batch, pred = case["batch"], receipt["output"]["prediction"]
    require(receipt["terminal"] == "candidate" and receipt["input_hash"] == pred["input_hash"] == batch.input_hash
            and receipt["frontend_checkpoint_sha256"] == case["frontend_checkpoint_sha256"]
            and receipt["output"]["admission"] == case["decision"], "Frozen U receipt changed")
    names = (*parent["source_sha256"], *(str(Path(m.__file__).resolve().relative_to(ROOT)) for m in (refit, middle)),
             str(Path(__file__).resolve().relative_to(ROOT)), "scripts/run_v4_cu_s7063_refit_screen_20261124.sh")
    reg = {"scope": refit.SCOPE, "case": CASE, "input_hash": batch.input_hash, "reference_columns": row["correct_columns"],
           "reference_proxy_rank": row["original_rank"], "solver_receipt_sha256": pred_sha,
           "middle_report_sha256": MIDDLE_REPORT, "prior_coverage_receipts_sha256": middle.REFERENCES,
           "source_sha256": {name: digest(ROOT / name) for name in sorted(set(names))},
           "method": refit.uniform.configuration(), "witness_deadline_s": refit.CASE_LIMIT,
           "rank_replay_deadline_s": coverage.BUDGET_S, "address_space_bytes": coverage.original.MEMORY,
           "native_threads": 1, "screen": SCREEN, "private_truth_reopened": False, "new_dev_parents": 0,
           "other_candidate_mappings_refitted": 0, "association_predictions_written": 0,
           "shared_start_center": "original_frozen_C_incumbent"}
    return reg, batch, pred


def _compute(reg, batch, pred):
    stop = time.monotonic() + coverage.BUDGET_S
    ranked = sorted(refit.rank._rankings(batch, "norm_r2", stop))
    refit.g0._check(stop)
    position = reg["reference_proxy_rank"]
    cost, mapping = ranked[position - 1]
    beam = [{"mapping_columns": list(p), "rank_J": j} for j, p in ranked[:coverage.WIDTH]]
    require(len(ranked) == math.factorial(len(batch.ids_a)) and list(mapping) == reg["reference_columns"]
            and refit._same_ordered_costs(beam, pred["diagnostics"]["ranked_beam"], "rank_J"), "Frozen ranking differs")
    record, elapsed = refit._compute((batch, pred, {"reference_columns": list(mapping), "reference_proxy_J": cost}))
    require(record["comparison"] != "diagnostic_timeout", "The chosen mapping timed out")
    analysis = {"registration_sha256": digest(OUT / "registration.json"), "scope": refit.SCOPE,
                "case": CASE, "reference_proxy_rank": position, "reference_proxy_J": cost,
                "original_rank_32_proxy_J": beam[-1]["rank_J"], "numerical_diagnostic_only": True,
                "formal_assets_accessed": False, "raw_images_opened": False, "private_truth_reopened": False,
                "other_candidate_mappings_refitted": 0, "value": record}
    print(f"S7063_REFIT comparison={record['comparison']} delta_J={record['J_reference_minus_frozen_winner']} "
          f"wall_s={elapsed:.6f}", flush=True)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    mode = parser.parse_args().mode
    require(sys.executable == coverage.original.PYTHON, "Use the existing shuangxing environment")
    if mode != "prepare":
        pools = threadpool_info()
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN
                and getrlimit(RLIMIT_AS) == (coverage.original.MEMORY,) * 2
                and pools and all(p["num_threads"] == 1 for p in pools), "Use the registered screen and resource limits")
    check_hashes(ROOT, coverage.FORMAL_RECEIPT)
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg, batch, pred = _prepare()
        path = OUT / "registration.json"
        if mode == "prepare":
            coverage._save_atomic(path, reg)
            print(f"S7063_REFIT_PREPARE sha256={digest(path)}", flush=True)
            return
        require(load(path) == reg, "Diagnostic registration differs")
        result = _compute(reg, batch, pred)
        report = OUT / "analysis.json"
        if mode == "run":
            coverage._save_atomic(report, result)
        else:
            require(load(report) == result, "Single-mapping numerical replay differs")
            coverage._save_atomic(OUT / "verification.json", {"exact_replay": True, "analysis_sha256": digest(report),
                                  "registration_sha256": digest(path), "replayed_mappings": 1})
        check_hashes(ROOT, reg["source_sha256"])
        check_hashes(ROOT, coverage.FORMAL_RECEIPT)
        print(f"S7063_REFIT_{mode.upper()} analysis_sha256={digest(report)}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
