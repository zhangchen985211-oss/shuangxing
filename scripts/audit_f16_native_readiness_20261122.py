"""Audit whether the native F16 reference admission components exist.

The audit reads source and metadata only. It does not open public JSONL
observations, truth files, search artifacts, or run an association solver.
"""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_readiness_v5"
PAPER = ROOT / "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf"
SPEC = ROOT / "docs/f16_spec.md"
PLAN = ROOT / "技术实施方案_从零实现_完整版_20261117.md"
M0 = ROOT / "reports/m0_reference_status_20261118.json"
ROSTER = ROOT / "tasks/tca_foundations_dev.csv"
PUBLIC_ROOT = ROOT / "data/v3_public/solver_input"
PUBLIC_AUDIT = ROOT / "reports/f16_public_validation_20261119.json"
ADAPTATION_AUDIT = ROOT / "reports/f16_public_adaptation_validation_20261119.json"
NATIVE_CONTRACT = ROOT / "dualstar_assoc/dualstar/f16_native_contract.py"
NATIVE_REPLAY = ROOT / "dualstar_assoc/dualstar/evaluation/f16_native_replay.py"
OUTPUT = ROOT / "reports/20261122_f16_native_readiness_v5.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_ids():
    with ROSTER.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [row.get("scene_id") or row.get("opaque_id") or row.get("id") for row in rows]
    if not values or any(not value for value in values):
        raise ValueError("The public roster has no usable scene IDs")
    return values


def main():
    plan_text = PLAN.read_text(encoding="utf-8")
    native_text = NATIVE_CONTRACT.read_text(encoding="utf-8") if NATIVE_CONTRACT.is_file() else ""
    replay_text = NATIVE_REPLAY.read_text(encoding="utf-8") if NATIVE_REPLAY.is_file() else ""
    public = json.loads(PUBLIC_AUDIT.read_text(encoding="utf-8"))
    adaptation = json.loads(ADAPTATION_AUDIT.read_text(encoding="utf-8"))
    m0 = json.loads(M0.read_text(encoding="utf-8"))
    ids = scene_ids()
    public_paths = [PUBLIC_ROOT / f"{scene_id}.jsonl" for scene_id in ids]
    checks = {
        "paper_present": PAPER.is_file(),
        "spec_present": SPEC.is_file(),
        "plan_section_9_5_present": "### 9.5 F16" in plan_text,
        "native_method_target_registered": 'REFERENCE_METHOD_ID = "F16-native-epoch"' in native_text,
        "native_input_contract_present": NATIVE_CONTRACT.is_file(),
        "integration_bridge_present": (ROOT / "dualstar_assoc/dualstar/f16_native_search.py").is_file(),
        "native_solver_present": (ROOT / "dualstar_assoc/dualstar/baselines/f16_native.py").is_file(),
        "native_replay_present": NATIVE_REPLAY.is_file() and "f16_public_replay" not in replay_text,
        "native_resource_worker_present": (ROOT / "scripts/f16_native_worker.py").is_file(),
        "native_os_file_isolation_present": (ROOT / "scripts/run_f16_native_isolated.py").is_file(),
        "public_input_paths_complete": all(path.is_file() for path in public_paths),
        "existing_public_audit_is_inspired_only": not any(
            "F16-native-epoch" in json.dumps(report) for report in (public, adaptation)
        ),
    }
    result = {
        "run_id": RUN_ID,
        "status": "native_integration_bridge_present_solver_pending",
        "scope": "source-and-metadata readiness audit; no observation/truth reads; no solver run",
        "method": {
            "id": "F16-native-epoch",
            "objective": "maximum-cardinality-one-to-one-partial-matching on the first common epoch",
            "contract_present": checks["native_input_contract_present"],
            "integration_bridge_present": checks["integration_bridge_present"],
            "solver_present": checks["native_solver_present"],
            "independent_replay_present": checks["native_replay_present"],
            "resource_worker_present": checks["native_resource_worker_present"],
            "os_file_isolation_present": checks["native_os_file_isolation_present"],
        },
        "checks": checks,
        "paper": {
            "path": str(PAPER.relative_to(ROOT)),
            "present": PAPER.is_file(),
            "sha256": sha256(PAPER) if PAPER.is_file() else None,
            "spec_path": str(SPEC.relative_to(ROOT)),
        },
        "public_input_inventory": {
            "roster_path": str(ROSTER.relative_to(ROOT)),
            "scene_ids": ids,
            "input_paths": [str(path.relative_to(ROOT)) for path in public_paths],
            "missing_paths": [str(path.relative_to(ROOT)) for path in public_paths if not path.is_file()],
            "contents_read": False,
            "truth_paths_read": [],
        },
        "existing_public_diagnostics": {
            "development_status": public.get("status"),
            "adaptation_status": adaptation.get("status"),
            "development_method_ids": sorted({row.get("method") for row in public.get("cases", {}).values()}),
            "formal_reference_admitted": False,
        },
        "m0": {
            "status": m0.get("status"),
            "method_id": m0.get("method_id"),
            "old_experiment_reproduced": m0.get("old_experiment_reproduced"),
        },
        "policy": {
            "observations_read": False,
            "truth_read": False,
            "association_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0,
            "production_source_modified": False,
        },
        "next_action": "Replace the integration bridge with native pose-search and an independent replay, then add OS file isolation before formal admission.",
    }
    if not all(checks.values()):
        result["status"] = "native_integration_bridge_present_solver_pending"
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT.relative_to(ROOT))
    print(result["status"])


if __name__ == "__main__":
    main()

