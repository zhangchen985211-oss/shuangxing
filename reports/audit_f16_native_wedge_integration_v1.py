"""Register and independently replay the artificial native F16 wedge gate."""

import argparse
import json
from pathlib import Path
import sys

from dualstar.utils import canonical_hash, local_time, read_json, sha256_file, write_json
from f16_native_wedge_integration_v1_replay import METHOD, evaluate


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261127_f16_native_wedge_integration_v1"
FIXTURE = ROOT / "configs/f16_wedge_product_boundary_20261122.json"
RUN = ROOT / "runs" / RUN_ID
EVIDENCE = RUN / "evidence.json"
ANALYSIS = RUN / "analysis.json"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
SOURCES = (
    "configs/f16_wedge_product_boundary_20261122.json",
    "reports/f16_native_wedge_integration_v1_replay.py",
    "reports/f16_native_wedge_integration_v1_produce.py",
    "reports/test_f16_native_wedge_integration_v1.py",
    "reports/audit_f16_native_wedge_integration_v1.py",
    "reports/run_f16_native_wedge_integration_v1_screen.sh",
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


def run():
    if RUN.exists() and any(RUN.iterdir()):
        raise ValueError(f"Output directory must be new or empty: {RUN}")
    from f16_native_wedge_integration_v1_produce import produce

    RUN.mkdir(parents=True, exist_ok=True)
    evidence = produce(FIXTURE)
    write_json(EVIDENCE, evidence)
    result = evaluate(FIXTURE, evidence)
    result.update({
        "run_id": RUN_ID,
        "recorded_at": local_time(),
        "evidence_file_sha256": sha256_file(EVIDENCE),
        "source_hashes": source_hashes(),
    })
    write_json(ANALYSIS, result)
    registration = {
        "run_id": RUN_ID,
        "method": METHOD,
        "schema": "f16-artificial-native-wedge-integration-registration-v1",
        "recorded_at": result["recorded_at"],
        "scope": "Artificial native F16 state integration only. No observations, truth, calibration, test, training, Dev, or formal reference admission.",
        "fixture": str(FIXTURE.relative_to(ROOT)),
        "fixture_sha256": sha256_file(FIXTURE),
        "sources": result["source_hashes"],
        "schedule": {
            "arm_count": 2,
            "seed_count_per_arm": 2,
            "rotation_splits_per_arm": 11,
            "sphere_splits_per_arm": 1,
            "probe_count_per_arm": 2,
            "descendant_count_per_arm": 8,
        },
        "resources": {
            "environment": "/home/ps/anaconda3/envs/shuangxing/bin/python",
            "threads": 1,
            "network": "not used",
        },
        "policy": {
            "project_observations_read": False,
            "truth_read": False,
            "calibration_or_test_algorithm_runs": 0,
            "formal_reference_admitted": False,
            "new_dev_parents": 0,
        },
        "acceptance": {
            "wedge_certificate": "strict negative rational mixture on widened support-dot upper intervals",
            "integration_stage": "after center probe and before sphere/rotation child inheritance",
            "finite_witness_conflict": "rejected by replay",
            "inheritance": "only the eight descendants of the split parent inherit the deleted edge",
            "global_bound": "frontier retained and summary interval recomputed after local deletion",
            "independent_replay": "separate Python process imports no numerical proposer",
        },
        "evidence_sha256": canonical_hash(evidence),
    }
    write_json(REGISTRATION, registration)
    print(json.dumps({
        "status": result["status"],
        "run_id": RUN_ID,
        "analysis": str(ANALYSIS.relative_to(ROOT)),
        "registration": str(REGISTRATION.relative_to(ROOT)),
    }, ensure_ascii=False))


def verify():
    analysis = read_json(ANALYSIS)
    evidence = read_json(EVIDENCE)
    registration = read_json(REGISTRATION)
    if analysis["status"] != "passed_artificial_native_wedge_integration":
        raise ValueError("Artificial native wedge integration did not pass")
    if analysis["evidence_file_sha256"] != sha256_file(EVIDENCE):
        raise ValueError("Evidence file changed after analysis")
    if registration["evidence_sha256"] != canonical_hash(evidence):
        raise ValueError("Registered evidence hash changed")
    if registration["sources"] != source_hashes():
        raise ValueError("Registered source hash changed")
    if any(name.startswith("dualstar.baselines") for name in sys.modules):
        raise RuntimeError("Independent replay imported a numerical proposer")
    result = evaluate(FIXTURE, evidence)
    if result["status"] != analysis["status"] or result["cases"] != analysis["cases"]:
        raise ValueError("Independent replay differs from saved analysis")
    print(json.dumps({
        "status": "passed_artificial_native_wedge_integration_replay",
        "run_id": RUN_ID,
        "cases": len(result["cases"]),
        "numerical_proposer_imported": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    args = parser.parse_args()
    run() if args.phase == "run" else verify()
