"""Verify the first-epoch integration bridge in a separate replay process.

The verifier reads the saved bridge artifacts, reconstructs the input contract,
replays the saved evidence, and compares the resulting summaries and evidence
prefixes with the already registered first-epoch development run. It does not
invoke the bridge search or any numerical proposer.
"""

import json
from pathlib import Path
import sys

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_native_replay import replay_native_artifact
from dualstar.f16_native_contract import METHOD_ID, REFERENCE_METHOD_ID, NativeEpochPolicy, load_native_epoch_case
from dualstar.utils import read_tasks, sha256_file


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_epoch_integration_v2"
REPORT = ROOT / "reports" / f"{RUN_ID}_report.json"
VERIFICATION = ROOT / "reports" / f"{RUN_ID}_verification.json"
CONFIG = ROOT / "configs" / "f16_public_pilot_v1.json"
ROSTER = ROOT / "tasks" / "tca_foundations_dev.csv"
PUBLIC_ROOT = ROOT / "data" / "v3_public" / "solver_input"
OLD_AUDIT = ROOT / "runs" / "20261119_f16_public_v1" / "audit.json"
OLD_REGISTRATION = ROOT / "reports" / "20261119_f16_public_v1_registration.json"
OLD_VALIDATION = ROOT / "reports" / "f16_public_validation_20261119.json"


def _assert_equal(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name} differs from its bound reference")


def main():
    report = read_record(REPORT)
    config = read_record(CONFIG)
    _assert_equal("policy schema", config.pop("schema"), "f16-v3-public-pilot-v1")
    _assert_equal("policy roster", config.pop("roster"), str(ROSTER.relative_to(ROOT)))
    policy = NativeEpochPolicy(**config)
    old_audit = read_record(OLD_AUDIT)
    old_registration = read_record(OLD_REGISTRATION)
    old_validation = read_record(OLD_VALIDATION)
    scene_ids = read_tasks(ROSTER)

    _assert_equal(
        "registered configuration hash",
        sha256_file(CONFIG),
        old_registration["files"]["configs/f16_public_pilot_v1.json"],
    )
    _assert_equal(
        "registered roster hash",
        sha256_file(ROSTER),
        old_registration["files"]["tasks/tca_foundations_dev.csv"],
    )
    _assert_equal("bridge run ID", report.get("run_id"), RUN_ID)
    _assert_equal("bridge status", report.get("status"), "passed_integration_development_diagnostic")
    _assert_equal("bridge method", report["method"], METHOD_ID)
    _assert_equal("bridge reference target", report["reference_target"], REFERENCE_METHOD_ID)
    _assert_equal("bridge role", report["declared_role"], "public_development_only")
    _assert_equal("bridge formal admission", report.get("formal_reference_admitted"), False)
    _assert_equal("bridge solver count", report["policy"]["association_solver_runs"], len(scene_ids))
    _assert_equal("bridge truth access", report["policy"]["truth_read"], False)
    _assert_equal("bridge calibration and test count", report["policy"]["calibration_or_test_algorithm_runs"], 0)
    _assert_equal("registered scene roster", sorted(report["cases"]), sorted(scene_ids))
    _assert_equal("old audit registration binding", old_audit["registration_sha256"], sha256_file(OLD_REGISTRATION))
    _assert_equal("old validation audit binding", old_validation["audit_sha256"], sha256_file(OLD_AUDIT))
    _assert_equal("old validation registration binding", old_validation["registration_sha256"],
                  sha256_file(OLD_REGISTRATION))

    cases = {}
    for scene_id in scene_ids:
        source = PUBLIC_ROOT / f"{scene_id}.jsonl"
        saved = report["cases"][scene_id]
        _assert_equal(f"{scene_id} input path", saved["input_path"], str(source.relative_to(ROOT)))
        _assert_equal(f"{scene_id} registered input hash", sha256_file(source),
                      old_registration["inputs"][saved["input_path"]])
        case, _ = load_native_epoch_case(source, scene_id, policy)
        _assert_equal(f"{scene_id} input hash", case.input_sha256, saved["input_sha256"])
        _assert_equal(f"{scene_id} contract", case.contract(), saved["contract"])
        _assert_equal(
            f"{scene_id} source hash",
            case.input_sha256,
            old_validation["input_sha256"][saved["input_path"]],
        )

        artifact_path = ROOT / "runs" / RUN_ID / scene_id / "search" / "final.json"
        artifact = read_record(artifact_path)
        _assert_equal(f"{scene_id} final artifact hash", sha256_file(artifact_path), saved["final_sha256"])
        replayed = replay_native_artifact(case, artifact)
        _assert_equal(f"{scene_id} report summary", replayed, saved["summary"])

        old_key = f"{scene_id}_first_epoch"
        old_artifact_path = ROOT / "runs" / "20261119_f16_public_v1" / old_key / "search" / "final.json"
        old_artifact = read_record(old_artifact_path)
        old_case = old_audit["cases"][old_key]
        _assert_equal(f"{scene_id} old search hash", sha256_file(old_artifact_path), old_case["search_sha256"])
        _assert_equal(f"{scene_id} summary consistency", artifact["summary"], old_artifact["summary"])
        old_contract = old_artifact["evidence"]["contract"]
        _assert_equal(f"{scene_id} old case contract", old_contract, old_registration["cases"][old_key])
        for field in ("scene_id", "input_sha256", "normalized_bearing_sha256", "ids_a", "ids_b",
                      "source_epochs", "epochs_used", "sigma_rad", "epsilon_rad", "policy"):
            if field == "normalized_bearing_sha256":
                continue
            _assert_equal(f"{scene_id} shared contract {field}", saved["contract"][field], old_contract[field])
        for field in ("coverage", "poses", "cells"):
            _assert_equal(f"{scene_id} evidence {field}", artifact["evidence"][field], old_artifact["evidence"][field])
        _assert_equal(f"{scene_id} accepted stage", old_case["accepted_stage"], "final")

        cases[scene_id] = {
            "input_sha256": case.input_sha256,
            "bridge_final_sha256": saved["final_sha256"],
            "bridge_replay_passed": True,
            "old_first_epoch_sha256": sha256_file(old_artifact_path),
            "summary_equal_to_old_first_epoch": True,
            "evidence_prefixes_equal_to_old_first_epoch": True,
            "interval": replayed["interval"],
            "state": replayed["state"],
            "identity": replayed["identity"],
        }

    forbidden = ("dualstar.baselines.", "dualstar.verify.f16_public_session", "dualstar.f16_native_search")
    _assert_equal("solver modules loaded by replay", sorted(name for name in sys.modules if name.startswith(forbidden)), [])
    result = {
        "run_id": f"{RUN_ID}_verification",
        "status": "passed_separate_process_replay_and_legacy_binding",
        "scope": "read-only verification of the saved first-epoch integration bridge",
        "method": report["method"],
        "reference_target": report["reference_target"],
        "formal_reference_admitted": False,
        "policy": {
            "observations_read": True,
            "truth_read": False,
            "association_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0,
            "separate_python_process": True,
            "numerical_proposer_imported": False,
            "os_file_isolation": False,
        },
        "bindings": {
            "bridge_report": str(REPORT.relative_to(ROOT)),
            "bridge_report_sha256": sha256_file(REPORT),
            "old_audit": str(OLD_AUDIT.relative_to(ROOT)),
            "old_audit_sha256": sha256_file(OLD_AUDIT),
            "old_registration": str(OLD_REGISTRATION.relative_to(ROOT)),
            "old_registration_sha256": sha256_file(OLD_REGISTRATION),
            "old_validation": str(OLD_VALIDATION.relative_to(ROOT)),
            "old_validation_sha256": sha256_file(OLD_VALIDATION),
        },
        "cases": cases,
        "next_action": "Implement native pose search, isolated resource worker, and a separately executed replay before formal admission.",
    }
    receipt = read_record(VERIFICATION)
    receipt.pop("recorded_at")
    _assert_equal("frozen verification receipt (except timestamp)", result, receipt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
