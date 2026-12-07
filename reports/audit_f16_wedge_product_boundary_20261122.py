"""Register and independently replay the artificial F16 wedge boundary audit."""

import argparse
import json
from pathlib import Path
import sys

from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from f16_wedge_product_boundary_produce_20261122 import produce
from f16_wedge_product_boundary_replay_20261122 import METHOD, evaluate, load_cases


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_wedge_product_boundary_v1"
FIXTURE = ROOT / "configs/f16_wedge_product_boundary_20261122.json"
RUN = ROOT / "runs" / RUN_ID
EVIDENCE = RUN / "evidence.json"
ANALYSIS = RUN / "analysis.json"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
SOURCES = (
    "configs/f16_wedge_product_boundary_20261122.json",
    "reports/f16_wedge_product_boundary_produce_20261122.py",
    "reports/f16_wedge_product_boundary_replay_20261122.py",
    "reports/test_f16_wedge_product_boundary_20261122.py",
    "reports/audit_f16_wedge_product_boundary_20261122.py",
    "reports/run_f16_wedge_product_boundary_20261122_screen.sh",
    "reports/f16_native_wedge_n5_comparison_20261122.py",
    "reports/f16_wedge_bracket_20261121.py",
    "reports/f16_exact_wedge_cell_20261121.py",
    "dualstar_assoc/dualstar/baselines/f16_local.py",
    "dualstar_assoc/dualstar/baselines/f16_search.py",
    "dualstar_assoc/dualstar/evaluation/f16_cell_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_local_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_native_epoch_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_search_replay.py",
    "dualstar_assoc/dualstar/f16_native_contract.py",
    "docs/f16_spec.md",
)


def source_hashes():
    return {path: sha256_file(ROOT / path) for path in SOURCES}


def run():
    if RUN.exists() and any(RUN.iterdir()):
        raise ValueError(f"Output directory must be new or empty: {RUN}")
    RUN.mkdir(parents=True, exist_ok=True)
    evidence = produce(FIXTURE)
    write_json(EVIDENCE, evidence)
    result = evaluate(load_cases(FIXTURE), evidence)
    result.update({
        "run_id": RUN_ID,
        "recorded_at": local_time(),
        "fixture_sha256": sha256_file(FIXTURE),
        "evidence_file_sha256": sha256_file(EVIDENCE),
        "source_hashes": source_hashes(),
    })
    write_json(ANALYSIS, result)
    registration = {
        "run_id": RUN_ID,
        "method": METHOD,
        "schema": "f16-artificial-wedge-product-boundary-registration-v1",
        "recorded_at": result["recorded_at"],
        "scope": "Artificial product-cell boundary only. No observations, truth, calibration, test, training, Dev, or formal reference admission.",
        "fixture": str(FIXTURE.relative_to(ROOT)),
        "fixture_sha256": result["fixture_sha256"],
        "sources": result["source_hashes"],
        "budget": {"rotation_route_length": 11, "sphere_splits": 1, "probe_count": 1},
        "resources": {"environment": "/home/ps/anaconda3/envs/shuangxing/bin/python",
                      "threads": 1, "network": "not used"},
        "policy": {"project_observations_read": False, "truth_read": False,
                   "calibration_or_test_algorithm_runs": 0, "formal_reference_admitted": False,
                   "new_dev_parents": 0},
        "acceptance": {
            "wedge_certificate": "strict negative rational mixture on the widened support-dot upper intervals",
            "finite_witness_conflict": "rejected by replay",
            "inheritance": "parent deletion copied only to the eight descendants after the sphere split",
            "global_bound": "frontier retained and summary interval recomputed after the local deletion",
        },
        "evidence_sha256": canonical_hash(evidence),
    }
    write_json(REGISTRATION, registration)
    print(json.dumps({"status": result["status"], "run_id": RUN_ID,
                      "analysis": str(ANALYSIS.relative_to(ROOT)),
                      "registration": str(REGISTRATION.relative_to(ROOT))}, ensure_ascii=False))


def verify():
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    if analysis["status"] != "passed_artificial_wedge_product_boundary":
        raise ValueError("Artificial wedge audit status is not passed")
    if analysis["evidence_file_sha256"] != sha256_file(EVIDENCE):
        raise ValueError("Evidence file changed after analysis")
    if registration["evidence_sha256"] != canonical_hash(evidence):
        raise ValueError("Registration evidence hash changed")
    if registration["sources"] != source_hashes():
        raise ValueError("Registered source hash changed")
    result = evaluate(load_cases(FIXTURE), evidence)
    if result["cases"] != analysis["cases"] or result["status"] != analysis["status"]:
        raise ValueError("Independent replay differs from saved analysis")
    print(json.dumps({"status": "passed_artificial_wedge_product_boundary_replay",
                      "run_id": RUN_ID, "cases": len(result["cases"])}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    args = parser.parse_args()
    (run if args.phase == "run" else verify)()
