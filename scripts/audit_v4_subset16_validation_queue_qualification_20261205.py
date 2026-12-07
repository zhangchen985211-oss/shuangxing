"""Read-only source qualification audit for the frozen M128 subset16 candidate.

This audit reads generation receipts, non-label lineage metadata, registrations,
public roster metadata, and access-state metadata only. It never opens files
under private_truth, root_key, or any score-row payload.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_v4_c_ua_independent_catalog_20261130 import BATCHES, INTERRUPTED_DUPLICATE

OUT = ROOT / "runs/20261205_v4_m_mapping_seed_subset16_validation_qualification_v1"
TARGET_RUN = "runs/20261202_v4_ua_uac_adaptive_replication_v1"
QGATE_RUN = "runs/20261204_v4_project_subset_q_gate_validation_v1"
M128_RUN = "runs/20261204_v4_m_proposal128_retrospective_v1"
SEALED_SOURCE_LINEAGE = "data/.v4_1_sealed/20261120_v4_1_sealed_v1/bundle/private/lineage.json"
SEALED_SOURCE_RECEIPT = "data/.v4_1_sealed/20261120_v4_1_sealed_v1/snapshot/metadata/full_dev_receipt.json"
EXTENSIONS = (
    ("20261201_v4_c_ua_independent_replication_v4", "v4_c_ua_independent_replication_v4",
     "f2702fbbfc8cbdb989508ee6324293f200bc858afe3b77796507e0eb78ee2a88", 508, 32,
     "5c65a4734b6ba5e1f2c4e53b89a5abe3cd348d63c8d04b0050ef01ff7fe2bea5"),
    ("20261202_v4_ua_uac_adaptive_replication_v1", "v4_ua_uac_adaptive_replication_v1",
     "9b96496ec1eafdecfbd2c1b0b52bbb34846c8fceff0050cdd0eae804d9770d37", 540, 32,
     "569815d390c98035b3600609bc787e5417c718981fdfb04e33a5d1e045a0b3b0"),
    ("20261202_v4_ua_uac_uaf_fallback_replication_v1_1", "v4_ua_uac_uaf_fallback_replication_v1_1",
     "b37f7b60665dc785de16a07eff6a4beb66d914e1338756c561793b47b8f32d99", 572, 32,
     "9846705238aa24bc1d1b2be7af8c5b292aa4d3fe9b7cd691ca8a772e5dcdf853"),
    ("20261203_v4_white_acceleration_validation_v2", "v4_white_acceleration_validation_v2",
     "f227ef0255f498405cefe6722443c7ad09088150dc6744c8bbda1c70e016d32f", 604, 32,
     "09052f046f3ce61bde4a6746be3da579a1bafc69d86fcf1b354c3a912b284447"),
)
FORBIDDEN_PATH_PARTS = {"private_truth", "root_key", "truth_archive", "score_rows"}


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def safe_path(relative: str) -> Path:
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts,
            f"Unsafe relative path: {relative}")
    require(not any(part in FORBIDDEN_PATH_PARTS for part in rel.parts),
            f"Refusing label-bearing path: {relative}")
    path = ROOT / rel
    require(path.resolve().is_relative_to(ROOT.resolve()) and path.is_file() and not path.is_symlink(),
            f"Missing, symlinked, or out-of-root file: {relative}")
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


INPUT_HASHES: dict[str, str] = {}


def read_json(relative: str) -> dict:
    path = safe_path(relative)
    INPUT_HASHES[relative] = digest(path)
    return json.loads(path.read_text(encoding="utf-8"))


def lineage_relative(receipt: dict) -> str:
    data_path = receipt.get("data_path")
    require(isinstance(data_path, str) and not Path(data_path).is_absolute()
            and ".." not in Path(data_path).parts, "Unsafe lineage data_path in receipt")
    return f"{data_path}/private/lineage.json"


def audit_catalog() -> dict:
    all_batches = [(row[0], None, row[1], row[2], row[3], row[4]) for row in BATCHES] + list(EXTENSIONS)
    expected_run_names = {row[0] for row in all_batches}
    observed_run_names = set()
    for path in sorted((ROOT / "runs").glob("*/generation_receipt.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "dedup" in payload:
            observed_run_names.add(path.parent.name)
    require(observed_run_names == expected_run_names,
            f"Generation receipt catalog changed: missing={sorted(expected_run_names-observed_run_names)}, "
            f"added={sorted(observed_run_names-expected_run_names)}")

    cumulative = 112
    total_added = 0
    lineage_rows = 0
    receipts = []
    lineage_keys = set()
    for item in all_batches:
        (run_name, expected_batch_id, expected_receipt_sha, expected_before,
         expected_new, expected_lineage_sha) = item
        receipt_rel = f"runs/{run_name}/generation_receipt.json"
        receipt_path = safe_path(receipt_rel)
        receipt_sha = digest(receipt_path)
        require(receipt_sha == expected_receipt_sha, f"Pinned generation receipt changed: {run_name}")
        receipt = read_json(receipt_rel)
        if expected_batch_id is not None:
            require(receipt.get("batch_id") == expected_batch_id,
                    f"Unexpected batch_id in receipt: {run_name}")
        dedup = receipt["dedup"]
        require(expected_before == cumulative == dedup.get("known_families"),
                f"Broken known-family chain at {run_name}: {expected_before} vs {cumulative}")
        require(dedup.get("new_families") == expected_new
                and dedup.get("archive_family_pairs") == expected_before * expected_new
                and dedup.get("no_replacement") is True
                and dedup.get("recorded_id_conflicts") == 0
                and dedup.get("stream_conflicts") == 0
                and dedup.get("orbit_conflicts") == 0,
                f"Dedup replay summary changed: {run_name}")
        require(receipt.get("lineage_sha256") == expected_lineage_sha,
                f"Pinned lineage hash changed: {run_name}")
        lineage_rel = lineage_relative(receipt)
        lineage_path = safe_path(lineage_rel)
        require(digest(lineage_path) == expected_lineage_sha,
                f"Lineage bytes differ from receipt: {run_name}")
        lineage = read_json(lineage_rel)
        require(lineage.get("batch_id") == receipt.get("batch_id")
                and len(lineage.get("rows", [])) == expected_new
                and lineage.get("checks") == dedup,
                f"Lineage receipt replay mismatch: {run_name}")
        for row in lineage["rows"]:
            key = (lineage.get("namespace"), lineage["batch_id"], row.get("n"),
                   row.get("index"), row.get("baseline_km"))
            require(type(key[2]) is int and type(key[3]) is int
                    and 0 <= key[3] < expected_new and key not in lineage_keys,
                    f"Malformed or duplicate lineage row key: {run_name}")
            lineage_keys.add(key)

        reg_candidates = [f"runs/{run_name}/registration.json",
                          f"runs/{run_name}/generation_registration.json"]
        matches = []
        for relative in reg_candidates:
            if (ROOT / relative).is_file():
                candidate = read_json(relative)
                if digest(safe_path(relative)) == receipt.get("registration_sha256"):
                    matches.append(relative)
        require(len(matches) == 1, f"Receipt registration binding mismatch: {run_name}")
        receipts.append({"run": run_name, "batch_id": receipt["batch_id"],
                         "known_before": expected_before, "new_families": expected_new,
                         "receipt_sha256": receipt_sha, "lineage_sha256": expected_lineage_sha,
                         "registration_binding": matches[0]})
        cumulative += expected_new
        total_added += expected_new
        lineage_rows += len(lineage["rows"])

    orphan_rel, committed_rel, orphan_sha = INTERRUPTED_DUPLICATE
    orphan_path, committed_path = safe_path(orphan_rel), safe_path(committed_rel)
    require(digest(orphan_path) == digest(committed_path) == orphan_sha,
            "Interrupted lineage copy is no longer an exact duplicate")
    hidden = [p.relative_to(ROOT).as_posix() for p in (ROOT / "data/v4_fresh_dev").rglob("lineage.json")
              if any(part.startswith(".") for part in p.relative_to(ROOT / "data/v4_fresh_dev").parts)]
    require(hidden == [orphan_rel], f"Unexpected hidden lineage files: {hidden}")
    require(cumulative == 636 and total_added == 524 and lineage_rows == total_added,
            "Recorded lineage catalog total differs from expected 636")
    return {"status": "PASS_RECORDED_LINEAGE_CHAIN_ONLY", "known_unique_families": cumulative,
            "new_lineage_rows": lineage_rows, "batches": receipts,
            "interrupted_duplicate_sha256": orphan_sha,
            "full_source_catalog_coverage": False, "unknown_history_excluded": False}


def audit_candidate() -> dict:
    registration = read_json(f"{TARGET_RUN}/registration.json")
    gen_registration = read_json(f"{TARGET_RUN}/generation_registration.json")
    receipt = read_json(f"{TARGET_RUN}/generation_receipt.json")
    presampling = read_json(f"{TARGET_RUN}/presampling_registration.json")
    prediction_registration = read_json(f"{TARGET_RUN}/prediction_registration.json")
    prediction_lock = read_json(f"{TARGET_RUN}/predictions/predictions_frozen.json")
    postgen = read_json(f"{TARGET_RUN}/post_generation_verification.json")
    catalog_preflights = {
        name: read_json(f"{TARGET_RUN}/generation_snapshot/{name}")
        for name in ("catalog_preflight.json", "expanded_catalog_preflight.json", "cu_catalog_preflight.json")
    }
    require(registration.get("batch_id") == "v4_ua_uac_adaptive_replication_v1"
            and receipt.get("batch_id") == registration["batch_id"],
            "Candidate target batch identity mismatch")
    require(receipt.get("registration_sha256") == digest(safe_path(f"{TARGET_RUN}/generation_registration.json"))
            and receipt.get("unknown_history_excluded") is False
            and receipt.get("release_authorized") is False
            and receipt.get("scoring_authorized") is False,
            "Candidate receipt state/binding differs from registration")
    require(prediction_registration.get("may_open_truth") is False
            and prediction_registration.get("may_score") is False
            and prediction_registration.get("release_authorized") is False
            and prediction_lock.get("truth_opened") is False
            and postgen.get("truth_opened") is False,
            "Candidate label-access state is not the expected sealed state")
    require(registration.get("known_exclusion_families") == 540
            and registration.get("unknown_history_excluded") is False
            and registration.get("full_source_catalog_coverage") is False
            and registration.get("execution_ready") is False
            and registration.get("presampling_ready") is False,
            "Candidate registration has unexpected provenance/readiness flags")
    catalog = registration.get("catalog_audit", {})
    require(catalog.get("known_unique_families") == 540
            and catalog.get("status") == "PASS_KNOWN_CATALOG_RECONCILED"
            and catalog.get("unknown_history_excluded") is False
            and catalog.get("full_source_catalog_coverage") is False,
            "Candidate catalog audit fields changed")
    unknown_states = {name: value.get("unrecorded_history")
                      for name, value in catalog_preflights.items()}
    require(all(value == "unknown" for value in unknown_states.values()),
            f"Unexpected unrecorded-history state: {unknown_states}")
    require(gen_registration.get("full_source_catalog_coverage") is False
            and receipt.get("unknown_history_excluded") is False,
            "Candidate generator claims complete source coverage unexpectedly")

    m128 = read_json(f"{M128_RUN}/predictions_frozen.json")
    qgate = read_json(f"{QGATE_RUN}/registration.json")
    qgate_lock = read_json(f"{QGATE_RUN}/evaluation_lock.json")
    m128_ids = set(m128.get("roster", []))
    qgate_ids = {row["opaque_id"] for row in qgate.get("roster", [])}
    overlap = len(m128_ids & qgate_ids)
    require(overlap == len(m128_ids) == 32, "Q-gate overlap with M128 differs from the expected full roster")
    require(qgate_lock.get("truth_archives_opened") == 126,
            "Q-gate evaluation-lock truth access count differs from expected")

    registered_arms = prediction_registration.get("arms", [])
    if isinstance(registered_arms, dict):
        arm_summary = {
            name: {key: arm.get(key) for key in
                   ("method", "five_point_subsets", "candidate_pool", "continuation_enabled") if key in arm}
            for name, arm in registered_arms.items()
        }
    else:
        arm_summary = registered_arms
    return {
        "batch_id": registration["batch_id"],
        "roster_count": len(prediction_registration.get("roster", [])),
        "registered_arms": arm_summary,
        "truth_opened": prediction_lock["truth_opened"],
        "may_open_truth": prediction_registration["may_open_truth"],
        "may_score": prediction_registration["may_score"],
        "release_authorized": prediction_registration["release_authorized"],
        "unknown_history_excluded": registration["unknown_history_excluded"],
        "full_source_catalog_coverage": registration["full_source_catalog_coverage"],
        "unrecorded_history_by_preflight": unknown_states,
        "execution_ready": registration["execution_ready"],
        "presampling_ready": registration["presampling_ready"],
        "M128_roster_overlap_with_q_gate": overlap,
        "q_gate_truth_archives_opened": qgate_lock["truth_archives_opened"],
        "candidate_matches_subset16_method_contract": False,
        "method_contract_note": "The frozen subset16 run is an M128 proposal-pool/incumbent-union experiment; this queued study registers UA/UAC arms and does not contain that M128 candidate pool.",
    }


def audit_legacy_source_evidence() -> dict:
    lineage = read_json(SEALED_SOURCE_LINEAGE)
    receipt = read_json(SEALED_SOURCE_RECEIPT)
    evidence = lineage.get("archive_evidence", {})
    checks = lineage.get("checks", {})
    legacy = evidence.get("legacy_control_families")
    consumed = evidence.get("consumed_dev_families")
    current = checks.get("new_families")
    require((legacy, consumed, current) == (50, 2, 60),
            "Sealed V4.1 source family counts differ from the recorded catalog")
    require(legacy + consumed + current == 112,
            "Sealed V4.1 source evidence does not reconstruct the 112-family legacy catalog")
    require(evidence.get("unrecorded_history") == "unknown_not_a_clean_bill_for_old_versions"
            and evidence.get("legacy_payloads_opened") is False
            and receipt.get("release_authorized") is False,
            "Sealed-source provenance status differs from the recorded unknown-history state")
    return {
        "sealed_source_lineage_sha256": INPUT_HASHES[SEALED_SOURCE_LINEAGE],
        "sealed_source_receipt_sha256": INPUT_HASHES[SEALED_SOURCE_RECEIPT],
        "legacy_control_families": legacy,
        "previously_consumed_development_families": consumed,
        "sealed_lineage_families": current,
        "reconstructed_known_legacy_catalog": legacy + consumed + current,
        "release_authorized": receipt.get("release_authorized"),
        "unrecorded_history": evidence["unrecorded_history"],
        "qualification_effect": "confirms the recorded 112-family base but explicitly leaves older unrecorded history unknown",
        "per_row_state_values_emitted": False,
    }


def main() -> None:
    catalog = audit_catalog()
    candidate = audit_candidate()
    legacy_source = audit_legacy_source_evidence()
    eligible = (catalog["full_source_catalog_coverage"] is True
                and catalog["unknown_history_excluded"] is True
                and candidate["unknown_history_excluded"] is True
                and candidate["full_source_catalog_coverage"] is True
                and candidate["truth_opened"] is False
                and candidate["may_open_truth"] is False
                and candidate["may_score"] is False)
    result = {
        "kind": "v4_subset16_validation_queue_source_qualification_audit_v1",
        "date": "2026-12-05",
        "timezone": "Asia/Shanghai",
        "read_scope": "generation receipt, source registration, private lineage metadata, public roster metadata, prediction access-state metadata, and prior evaluation-lock counters only",
        "truth_arrays_or_score_rows_read": False,
        "raw_truth_archive_opened": False,
        "private_lineage_metadata_read": True,
        "per_row_private_state_values_emitted": False,
        "legacy_source_evidence": legacy_source,
        "recorded_catalog": catalog,
        "candidate_queue": candidate,
        "eligible_for_independent_subset16_confirmation": eligible,
        "decision": "PROCEED_WITH_NEW_PRE-REGISTERED_VALIDATION" if eligible else "NO_GO_PROVENANCE_OR_PROTOCOL_GAP",
        "blocking_requirements": ([] if eligible else [
            "Reconcile and document the unrecorded upstream source history; current preflights say unrecorded_history=unknown.",
            "Establish complete source-catalog coverage and unknown_history_excluded=true under a new reviewed registration.",
            "Register a compatible M128/subset16 candidate-pool pipeline for this queue; its existing UA/UAC prediction registration is a different experiment.",
        ]),
        "files_read_sha256": dict(sorted(INPUT_HASHES.items())),
        "audit_script_sha256": digest(Path(__file__).resolve()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "source_qualification.json"
    require(not output.exists(), f"Refusing to overwrite audit output: {output}")
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": output.as_posix(), "eligible": eligible,
                      "decision": result["decision"],
                      "recorded_known_families": catalog["known_unique_families"],
                      "target_truth_opened": candidate["truth_opened"],
                      "target_unknown_history_excluded": candidate["unknown_history_excluded"],
                      "target_full_source_catalog_coverage": candidate["full_source_catalog_coverage"],
                      "target_registered_arms": candidate["registered_arms"],
                      "truth_arrays_or_score_rows_read": False}, indent=2))


if __name__ == "__main__":
    main()
