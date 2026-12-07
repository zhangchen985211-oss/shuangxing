"""Read-only gate audit for F16 paper/spec availability and M0 status.

This audit inventories public input paths only. It does not read observation
contents, truth files, evaluation outputs, or run an association algorithm.
"""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_reference_gate_v1"
PAPER = ROOT / "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf"
F16_SPEC = ROOT / "docs/f16_spec.md"
PLAN = ROOT / "技术实施方案_从零实现_完整版_20261117.md"
M0_STATUS = ROOT / "reports/m0_reference_status_20261118.json"
PUBLIC_ROSTER = ROOT / "tasks/tca_foundations_dev.csv"
# Keep the inventory root aligned with the public-input worker. The gate only
# checks paths and deliberately does not open the JSONL files.
PUBLIC_ROOT = ROOT / "data/v3_public" / "solver_input"
PUBLIC_AUDIT = ROOT / "reports/f16_public_validation_20261119.json"
PUBLIC_ADAPTATION_AUDIT = ROOT / "reports/f16_public_adaptation_validation_20261119.json"
OUTPUT = ROOT / "reports/20261122_f16_reference_gate_v1.json"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_scene_ids():
    with PUBLIC_ROSTER.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row.get("scene_id") or row.get("opaque_id") or row.get("id") for row in rows]
    if not ids or any(not value for value in ids):
        raise ValueError("Public roster has no usable scene IDs")
    return ids


def main():
    m0 = json.loads(M0_STATUS.read_text(encoding="utf-8"))
    public = json.loads(PUBLIC_AUDIT.read_text(encoding="utf-8"))
    adaptation = json.loads(PUBLIC_ADAPTATION_AUDIT.read_text(encoding="utf-8"))
    scene_ids = read_scene_ids()
    public_paths = [PUBLIC_ROOT / f"{scene_id}.jsonl" for scene_id in scene_ids]
    missing = [str(path.relative_to(ROOT)) for path in public_paths if not path.is_file()]
    result = {
        "run_id": RUN_ID,
        "status": "paper_spec_available_native_not_admitted_m0_unavailable",
        "scope": "metadata-only gate; public input path inventory; no observation/truth reads",
        "f16": {
            "paper_path": str(PAPER.relative_to(ROOT)),
            "paper_present": PAPER.is_file(),
            "paper_sha256": sha256(PAPER) if PAPER.is_file() else None,
            "spec_path": str(F16_SPEC.relative_to(ROOT)),
            "spec_present": F16_SPEC.is_file(),
            "plan_section_9_5_present": "9.5 F16" in PLAN.read_text(encoding="utf-8"),
            "public_dev_audit_present": PUBLIC_AUDIT.is_file(),
            "public_adaptation_audit_present": PUBLIC_ADAPTATION_AUDIT.is_file(),
            "public_dev_audit_status": public.get("status"),
            "public_adaptation_audit_status": adaptation.get("status"),
            "formal_reference_admitted": False,
            "admission_reason": "Existing public runs use f16-inspired development method IDs; native F16 implementation and formal resource gate remain separate.",
        },
        "m0": {
            "status": m0.get("status"),
            "method_id": m0.get("method_id"),
            "g0_is_m0": m0.get("g0_is_m0"),
            "old_experiment_reproduced": m0.get("old_experiment_reproduced"),
            "missing_for_reconstruction": m0.get("missing_for_reconstruction"),
        },
        "public_input_inventory": {
            "roster_path": str(PUBLIC_ROSTER.relative_to(ROOT)),
            "scene_ids": scene_ids,
            "input_paths": [str(path.relative_to(ROOT)) for path in public_paths],
            "missing_paths": missing,
            "contents_read": False,
            "truth_paths_read": [],
        },
        "policy": {
            "observations_read": False,
            "truth_read": False,
            "association_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0,
            "production_source_modified": False,
        },
        "next_action": "Keep M0-spec as REFERENCE_UNAVAILABLE; separately register native F16 public admission only after native method ID, full resource/isolation contract, and independent public replay are bound.",
    }
    if not result["f16"]["paper_present"] or not result["f16"]["spec_present"] or missing:
        result["status"] = "gate_not_ready_missing_local_material"
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT.relative_to(ROOT))
    print(result["status"])


if __name__ == "__main__":
    main()
