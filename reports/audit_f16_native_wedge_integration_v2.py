"""Pre-register, run and independently replay the artificial F16 wedge gate."""

import argparse
import json
from pathlib import Path
import sys
from datetime import datetime

from dualstar.utils import canonical_hash, local_time, read_json, sha256_file, write_json
from f16_native_wedge_integration_v2_replay import METHOD, evaluate


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261127_f16_native_wedge_integration_v2"
FIXTURE = ROOT / "configs/f16_wedge_product_boundary_20261122.json"
RUN = ROOT / "runs" / RUN_ID
EVIDENCE = RUN / "evidence.json"
ANALYSIS = RUN / "analysis.json"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
SOURCES = (
    "configs/f16_wedge_product_boundary_20261122.json",
    "reports/f16_native_wedge_integration_v2_replay.py",
    "reports/f16_native_wedge_integration_v2_produce.py",
    "reports/test_f16_native_wedge_integration_v2.py",
    "reports/audit_f16_native_wedge_integration_v2.py",
    "reports/run_f16_native_wedge_integration_v2_screen.sh",
    "reports/f16_wedge_product_boundary_replay_20261122.py",
    "reports/f16_wedge_bracket_20261121.py",
    "reports/f16_exact_wedge_cell_20261121.py",
    "reports/f16_native_wedge_n5_comparison_20261122.py",
    "dualstar_assoc/dualstar/baselines/f16_local.py",
    "dualstar_assoc/dualstar/baselines/f16_search.py",
    "dualstar_assoc/dualstar/baselines/f16_native_v2.py",
    "dualstar_assoc/dualstar/evaluation/f16_cell_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_local_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_native_epoch_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_native_epoch_replay_v2.py",
    "dualstar_assoc/dualstar/evaluation/f16_search_replay.py",
    "dualstar_assoc/dualstar/f16_native_contract.py",
    "dualstar_assoc/dualstar/f16_public_contract.py",
    "dualstar_assoc/dualstar/f16_search_contract.py",
    "dualstar_assoc/dualstar/schema.py",
    "dualstar_assoc/dualstar/utils.py",
    "docs/f16_spec.md",
)


def source_hashes():
    return {path: sha256_file(ROOT / path) for path in SOURCES}


def registration_payload():
    return {
        "run_id": RUN_ID,
        "method": METHOD,
        "schema": "f16-artificial-native-wedge-integration-registration-v2",
        "phase": "pre_execution_registration",
        "recorded_at": local_time(),
        "scope": "Artificial native F16 state integration only. No observations, truth, calibration, test, training, Dev, or formal reference admission.",
        "fixture": str(FIXTURE.relative_to(ROOT)),
        "fixture_sha256": sha256_file(FIXTURE),
        "sources": source_hashes(),
        "schedule": {
            "arm_count": 2,
            "seed_count_per_arm": 2,
            "rotation_splits_per_arm": 11,
            "sphere_splits_per_arm": 1,
            "probe_count_per_arm": 2,
            "descendant_count_per_arm": 8,
            "followup_action_checked": True,
        },
        "acceptance": {
            "wedge_certificate": "strict negative rational mixture on widened support-dot upper intervals",
            "edge_scope": "upper-bound frontier only; lower witnesses are immutable",
            "competition": "independent per-leaf forbidden-edge maxima and identity status replay",
            "closed_boundary": "touching closed sets retain edge and cannot emit a strict certificate",
            "inheritance": "only checked descendants of the exact split route inherit the local deletion",
            "disabled_control": "no-op/disabled arm must preserve all core native summary fields",
        },
        "resources": {
            "environment": "/home/ps/anaconda3/envs/shuangxing/bin/python",
            "threads": 1,
            "network": "not used",
            "screen_required": True,
        },
        "policy": {
            "project_observations_read": False,
            "truth_read": False,
            "calibration_or_test_algorithm_runs": 0,
            "formal_reference_admitted": False,
            "new_dev_parents": 0,
        },
    }


def register():
    if REGISTRATION.exists():
        raise ValueError(f"Pre-registration already exists and is immutable: {REGISTRATION}")
    if RUN.exists() and any(RUN.iterdir()):
        raise ValueError(f"Run output already exists before registration: {RUN}")
    payload = registration_payload()
    write_json(REGISTRATION, payload)
    print(json.dumps({
        "status": "pre_registered_artificial_native_wedge_integration",
        "run_id": RUN_ID,
        "registration": str(REGISTRATION.relative_to(ROOT)),
        "source_count": len(payload["sources"]),
        "fixture_sha256": payload["fixture_sha256"],
    }, ensure_ascii=False))


def verify_registration():
    registration = read_json(REGISTRATION)
    if (registration.get("run_id") != RUN_ID or registration.get("method") != METHOD
            or registration.get("phase") != "pre_execution_registration"
            or registration.get("fixture_sha256") != sha256_file(FIXTURE)
            or registration.get("sources") != source_hashes()):
        raise ValueError("Pre-registered source/fixture hashes changed")
    return registration


def run():
    registration = verify_registration()
    if RUN.exists() and any(RUN.iterdir()):
        raise ValueError(f"Run output must be new or empty: {RUN}")
    from f16_native_wedge_integration_v2_produce import produce

    RUN.mkdir(parents=True, exist_ok=True)
    evidence = produce(FIXTURE)
    write_json(EVIDENCE, evidence)
    result = evaluate(FIXTURE, evidence)
    result.update({
        "run_id": RUN_ID,
        "registered_at": registration["recorded_at"],
        "recorded_at": local_time(),
        "registration_sha256": sha256_file(REGISTRATION),
        "evidence_file_sha256": sha256_file(EVIDENCE),
        "source_hashes": registration["sources"],
    })
    if datetime.fromisoformat(result["recorded_at"]) <= datetime.fromisoformat(registration["recorded_at"]):
        raise ValueError("Execution timestamp does not follow pre-registration")
    write_json(ANALYSIS, result)
    print(json.dumps({
        "status": result["status"],
        "run_id": RUN_ID,
        "analysis": str(ANALYSIS.relative_to(ROOT)),
        "registration": str(REGISTRATION.relative_to(ROOT)),
    }, ensure_ascii=False))


def verify():
    registration = verify_registration()
    analysis = read_json(ANALYSIS)
    evidence = read_json(EVIDENCE)
    if (analysis.get("status") != "passed_artificial_native_wedge_integration"
            or analysis.get("registration_sha256") != sha256_file(REGISTRATION)
            or analysis.get("evidence_file_sha256") != sha256_file(EVIDENCE)
            or analysis.get("source_hashes") != registration["sources"]
            or datetime.fromisoformat(analysis["recorded_at"]) <= datetime.fromisoformat(registration["recorded_at"])):
        raise ValueError("Run artifacts do not match the immutable pre-registration")
    if "evidence_sha256" in registration:
        raise ValueError("Pre-registration must not be post-hoc modified with an outcome hash")
    if any(name.startswith("dualstar.baselines") for name in sys.modules):
        raise RuntimeError("Independent verifier imported the numerical proposer")
    result = evaluate(FIXTURE, evidence)
    if (result["status"] != analysis["status"] or result["cases"] != analysis["cases"]
            or result["fixture_sha256"] != registration["fixture_sha256"]):
        raise ValueError("Independent replay differs from canonical report fields")
    print(json.dumps({
        "status": "passed_artificial_native_wedge_integration_replay",
        "run_id": RUN_ID,
        "cases": len(result["cases"]),
        "numerical_proposer_imported": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("register", "run", "verify"))
    args = parser.parse_args()
    {"register": register, "run": run, "verify": verify}[args.phase]()
