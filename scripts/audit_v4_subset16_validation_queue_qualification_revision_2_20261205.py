"""Extended read-only source audit for the M128 subset16 validation candidate.

Scans the complete project tree for only the 26 frozen V3 generator/repair
source basenames, excluding data/payload directories per audit_v3_source_receipt,
and checks the small registered delivery ZIPs. It summarizes V3 consumption
metadata and V4 lineage metadata; it never opens scene truth arrays or score rows.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/20261205_v4_m_mapping_seed_subset16_validation_qualification_v1"
PREVIOUS_SCRIPT = ROOT / "scripts/audit_v4_subset16_validation_queue_qualification_20261205.py"
REPORT_PATH = OUT / "source_qualification_revision_2.json"
V3_AUDIT_SCRIPT = ROOT / "scripts/audit_v3_source_receipt.py"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load audit module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if REPORT_PATH.exists():
        raise SystemExit(f"Refusing to overwrite {REPORT_PATH}")
    sys.path.insert(0, str(ROOT / "scripts"))
    qualification = load_module(PREVIOUS_SCRIPT, "subset16_qualification_v1")
    v3_module = load_module(V3_AUDIT_SCRIPT, "v3_source_receipt_audit_extended")

    # Widen the earlier intake audit's loose search to the whole project tree.
    # Its walker explicitly prunes data, scene payload, solver_input,
    # secret_truth, evaluation_only, caches, and .git; ZIP scanning reads only
    # bounded members whose basenames are among the 26 frozen source names.
    delivery = ROOT / "双星视觉目标匹配方案/交付"
    zips = tuple(sorted(delivery.glob("*.zip")))
    source_audit = v3_module.audit(roots=(ROOT,), zips=zips, day="2026-12-05")
    prior_source = qualification.read_json("reports/v3_source_receipt_audit_20261121.json")

    catalog = qualification.audit_catalog()
    candidate = qualification.audit_candidate()
    legacy = qualification.audit_legacy_source_evidence()
    candidate_eligible = False
    result = {
        "kind": "v4_subset16_validation_queue_source_qualification_audit_revision_2_v1",
        "date": "2026-12-05",
        "timezone": "Asia/Shanghai",
        "workspace_root": ROOT.as_posix(),
        "read_scope": "all-project source basename/hash scan with payload-directory exclusions; V3 history metadata; generation receipt, registration, public-roster and access-state metadata",
        "excluded_from_source_scan": ["data", "scene", "solver_input", "secret_truth", "evaluation_only", "__pycache__", ".git"],
        "truth_arrays_or_score_rows_read": False,
        "raw_truth_archive_opened": False,
        "root_key_opened": False,
        "private_lineage_metadata_read": True,
        "v3_source_recovery": {
            "prior_scoped_audit_status": prior_source["status"],
            "prior_scope_verified_entries": prior_source["verified_entries"],
            "expanded_scope_status": source_audit["status"],
            "expanded_scope_verified_entries": source_audit["verified_entries"],
            "frozen_source_entries": source_audit["source_entries"],
            "unique_frozen_source_basenames": source_audit["source_unique_basenames"],
            "unverified_filenames": [row["file"] for row in source_audit["entries"] if not row["verified"]],
            "same_basename_candidates": [
                {"file": row["file"], "candidate_path": item["location"],
                 "candidate_sha256": item["sha256"], "expected_match": item["matches"]}
                for row in source_audit["entries"] for item in row["candidates"]
            ],
            "v3_history_rows": source_audit["v3_history_rows"],
            "v3_usage_status": source_audit["v3_usage_status"],
            "main_calibration_nominal": source_audit["main_calibration_nominal"],
            "prior_tar_index_candidates_not_verified": source_audit["prior_tar_index_matching_names_not_verified_from_tar"],
            "local_zip_archives_checked": [path.as_posix() for path in zips],
            "audit_artifact_sha256": source_audit["artifact_sha256"],
            "unresolved_records_requested_by_existing_audit": source_audit["requested_from_data_owner"],
        },
        "recorded_v4_lineage_catalog": catalog,
        "sealed_legacy_source_evidence": legacy,
        "candidate_queue": candidate,
        "eligible_for_independent_subset16_confirmation": candidate_eligible,
        "decision": "NO_GO_V3_SOURCE_CHAIN_NOT_RECOVERED_AND_QUEUE_PROTOCOL_MISMATCH",
        "why_known_v4_dedup_does_not_close_the_gap": (
            "The V4 chain verifies 636 recorded families, but the older V3 source audit found 0/26 frozen source hashes in the expanded project-tree/ZIP scan and all 17,200 V3 usage records remain unknown. The candidate UA/UAC queue also registers a different solver/candidate-pool protocol."
        ),
        "next_actions_possible_inside_workspace": [
            "Preserve this source qualification failure as an explicit study limitation.",
            "If a non-independent exploratory comparison is desired, create a separate registration that discloses unknown upstream history and adapts proposal128 candidate generation to the UA/UAC batch without using its labels.",
            "If no such exploratory run is desired, wait for a new dataset with auditable complete lineage before any independent-confirmation claim.",
        ],
        "files_read_sha256": dict(sorted(qualification.INPUT_HASHES.items())),
        "audit_scripts_sha256": {
            PREVIOUS_SCRIPT.relative_to(ROOT).as_posix(): sha(PREVIOUS_SCRIPT),
            V3_AUDIT_SCRIPT.relative_to(ROOT).as_posix(): sha(V3_AUDIT_SCRIPT),
            Path(__file__).resolve().relative_to(ROOT).as_posix(): sha(Path(__file__).resolve()),
        },
    }
    REPORT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": REPORT_PATH.as_posix(),
        "decision": result["decision"],
        "project_tree_v3_source_hashes": f"{source_audit['verified_entries']}/{source_audit['source_entries']}",
        "v3_history_rows": source_audit["v3_history_rows"],
        "v3_usage_status": source_audit["v3_usage_status"],
        "recorded_v4_families": catalog["known_unique_families"],
        "target_truth_opened": candidate["truth_opened"],
        "target_may_score": candidate["may_score"],
        "truth_arrays_or_score_rows_read": False,
    }, indent=2))


if __name__ == "__main__":
    main()
