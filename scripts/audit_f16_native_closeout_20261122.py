"""Read-only integrity audit for the F16 native-epoch development closeout."""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "dualstar_assoc/dualstar/baselines/f16_search.py": "613d6d745b5d4d43298c3a554cade6b7e18790d4b7cc0321c3995e5d3387f3a6",
    "dualstar_assoc/dualstar/baselines/f16_local.py": "642ff5c9bc39c27f35c40afa91a5ee183dd4ee46ec2fe0d206014a313689907f",
    "dualstar_assoc/dualstar/baselines/f16_coverage.py": "72c505ab822483d771a7426fcf7c854ddd41a04c51018a2b660bff07221be22f",
    "dualstar_assoc/dualstar/evaluation/f16_local_replay.py": "c95d23f12f4106103807b289dc4f0c82cf5b8757b33740b9fce292d18c549973",
    "reports/f16_bound_search_20261121.py": "b0059bb19387cafc6cbbc11c31459013a77ca0764b5051d379cf2b2e224021a7",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    with (ROOT / "reports/evidence_matrix_20261121.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(row["claim_id"], row["evidence_path"]) for row in rows]
    require(len(keys) == len(set(keys)), "Evidence matrix contains duplicate claim/path rows")
    for row in rows:
        path = ROOT / row["evidence_path"]
        require(path.is_file(), f"Missing evidence path: {row['evidence_path']}")
        require(sha256(path) == row["sha256"], f"Evidence hash mismatch: {row['evidence_path']}")

    usage = [json.loads(line) for line in (ROOT / "reports/usage_events_20261117.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    bridge_rows = [row for row in usage if row.get("run_id", "").startswith(
        "20261122_f16_native_epoch_integration")]
    failed = [row for row in bridge_rows if row["run_id"].endswith("_v1")]
    successful = [row for row in bridge_rows if row["run_id"].endswith("_v2")]
    require(len(failed) == 1 and failed[0]["association_solver_runs"] == 0
            and failed[0]["association_solver_entry_attempts"] == 1,
            "Failed bridge initialization is not accurately accounted")
    require(len(successful) == 3 and sum(row["association_solver_runs"] for row in successful) == 3,
            "Three successful existing-Dev searches are not accurately accounted")
    require(all(row["truth_read"] is False and row["calibration_or_test_algorithm_runs"] == 0
                and row["new_dev_parents"] == 0 for row in bridge_rows),
            "Bridge usage ledger contains an inconsistent access or scope claim")

    for relative, expected in FROZEN.items():
        require(sha256(ROOT / relative) == expected, f"Frozen production source changed: {relative}")

    bridge = json.loads((ROOT / "reports/20261122_f16_native_epoch_integration_v2_report.json").read_text())
    verification = json.loads((ROOT / "reports/20261122_f16_native_epoch_integration_v2_verification.json").read_text())
    readiness = json.loads((ROOT / "reports/20261122_f16_native_readiness_v5.json").read_text())
    require(bridge["status"] == "passed_integration_development_diagnostic"
            and bridge["formal_reference_admitted"] is False,
            "Bridge status or formal-admission boundary changed")
    require(verification["status"] == "passed_separate_process_replay_and_legacy_binding"
            and verification["policy"]["association_solver_runs"] == 0,
            "Separate-process replay verification changed")
    require(readiness["status"] == "native_integration_bridge_present_solver_pending"
            and readiness["method"]["solver_present"] is False,
            "Native readiness status changed")

    print(json.dumps({
        "status": "passed_f16_native_epoch_closeout_integrity",
        "evidence_matrix_rows": len(rows),
        "evidence_matrix_hashes_verified": len(rows),
        "usage_ledger_rows": len(usage),
        "bridge_setup_attempts": len(failed),
        "successful_existing_dev_solver_runs": sum(row["association_solver_runs"] for row in successful),
        "new_dev_parents": 0,
        "frozen_production_hashes_verified": len(FROZEN),
        "formal_reference_admitted": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
