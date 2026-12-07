"""Build evaluator-side design manifests and public opaque-only task lists.

This module uses only the standard library.  It joins frozen design metadata,
never observations, labels, historical solver results, or a geometry routine.
The nominal design split does not establish a scene's historical usage status.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any


PROTOCOL_PATH = "docs/审查附件/评测协议_v1.1.json"
INDEX_PATH = "dataset_v3/scene_index.csv"
SPLIT_PATH = "dataset_v2/configs/split_manifest.csv"
HASH_TABLE_PATH = "dataset_v3/configs/file_hashes.csv"
SPLITS = frozenset({"dev", "calibration", "test_id", "test_ood", "challenge", "pressure"})

# Scheme section 11.  Selection depends only on dev design metadata and parent ID.
PILOT_STRATA: tuple[tuple[str, int], ...] = (
    ("N5_K2_s2_B100_R800_d480_static", 3),
    ("N6_K2_s2_B100_R800_d480_static", 3),
    ("N6_K3_s2_B100_R800_d480_static", 3),
    ("N7_K2_s2_B100_R800_d480_static", 3),
    ("N7_K3_s2_B100_R800_d480_static", 3),
    ("N8_K2_s2_B100_R800_d480_static", 3),
    ("N8_K3_s2_B100_R800_d480_static", 3),
    ("N6_K2_s2_B100_R800_d60_static", 3),
    ("N6_K2_s2_B100_R800_d120_static", 3),
    ("N6_K2_s2_B100_R800_d0_static", 3),
    ("N6_K2_s2_B24_R800_d480_static", 2),
)

MANIFEST_FIELDS = (
    "dataset_version", "opaque_id", "source_scene_id", "source_config_id",
    "parent_scene_id", "split", "scene_family", "seed", "n_lines",
    "protocol_scope", "calibration_role", "count_status", "usage_status",
    "permitted_role", "solver_input_path", "solver_input_bytes",
    "solver_input_sha256", "secret_truth_path", "secret_truth_bytes",
    "secret_truth_sha256",
)
CONSUMPTION_FIELDS = (
    "dataset_version", "opaque_id", "parent_scene_id", "family_id",
    "declared_split", "assigned_role", "protocol_scope", "usage_status",
    "evidence_path", "decision_date", "permitted_role", "count_status",
)
PILOT_FIELDS = MANIFEST_FIELDS + (
    "pilot_stratum", "pilot_rank", "selection_sha256", "diagnostic_300s",
)


class ManifestError(ValueError):
    """Frozen design metadata do not satisfy the manifest contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_file(root: Path, relative: str) -> Path:
    """Resolve a recorded relative file without accepting path traversal."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ManifestError(f"Invalid relative input path: {relative!r}")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or any(part in {".", ".."} for part in relative.split("/")):
        raise ManifestError(f"Invalid relative input path: {relative!r}")
    if str(parts) != relative:
        raise ManifestError(f"Input path is not normalized: {relative!r}")
    path = root.joinpath(*parts.parts).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ManifestError(f"Missing or out-of-root input file: {relative}")
    return path


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if not header or len(header) != len(set(header)) or any(not x or x != x.strip() for x in header):
                raise ManifestError(f"Invalid or duplicate CSV header in {path}")
            if not set(required).issubset(header):
                raise ManifestError(f"Missing CSV columns in {path}: {sorted(set(required) - set(header))}")
            rows = []
            for line_number, values in enumerate(reader, 2):
                if len(values) != len(header):
                    raise ManifestError(f"Wrong CSV field count in {path}:{line_number}")
                row = dict(zip(header, values))
                if any(not row[key] or row[key] != row[key].strip() for key in required):
                    raise ManifestError(f"Empty or whitespace-padded CSV value in {path}:{line_number}")
                rows.append(row)
            return rows
    except (csv.Error, UnicodeError) as exc:
        raise ManifestError(f"Cannot parse CSV {path}: {exc}") from exc


def _unique(rows: list[dict[str, str]], field: str, source: str) -> dict[str, dict[str, str]]:
    result = {}
    for row in rows:
        key = row[field]
        if key in result:
            raise ManifestError(f"Duplicate {field}={key!r} in {source}")
        result[key] = row
    return result


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ManifestError(f"{label} must be an integer >= {minimum}")
    if isinstance(value, int):
        result = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        result = int(value)
    else:
        raise ManifestError(f"{label} must be an integer >= {minimum}")
    if result < minimum:
        raise ManifestError(f"{label} must be an integer >= {minimum}")
    return result


def _expect_counts(actual: dict[str, int], expected: Any, label: str) -> None:
    if not isinstance(expected, dict):
        raise ManifestError(f"Protocol {label} must be an object")
    declared = {key: _integer(value, f"{label}.{key}") for key, value in expected.items()}
    # Zero-valued declarations are useful in small independent fixture datasets.
    if {k: v for k, v in actual.items() if v} != {k: v for k, v in declared.items() if v}:
        raise ManifestError(f"{label} count mismatch: actual={actual}, declared={declared}")


def _scope(row: dict[str, str], core_configs: set[str]) -> str:
    if row["source_config_id"] in core_configs:
        return "S_core_v1"
    if row["split"] == "test_ood":
        return "test_ood_noise_s1_s5"
    if "_K1_" in row["source_config_id"]:
        return "k1"
    if row["split"] == "pressure":
        return "pressure_low_parallax"
    families = {
        "pose_drift": "pose_drift_smooth_free", "timing_error": "timing",
        "partial_overlap": "partial_overlap", "spatial_degeneracy": "spatial_degeneracy",
        "null_correspondence": "null_correspondence", "degraded_detection": "degraded_detection",
        "continuous_motion": "continuous_motion",
    }
    try:
        return families[row["scene_family"]]
    except KeyError as exc:
        raise ManifestError(f"Excluded scene has no declared diagnostic stratum: {row['opaque_id']}") from exc


def _select_pilot(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    parents_used: set[str] = set()
    for config_id, count in PILOT_STRATA:
        candidates: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row["split"] == "dev" and row["source_config_id"] == config_id:
                parent = row["parent_scene_id"]
                # A parent is one selection unit even if a dataset has derived views.
                current = candidates.get(parent)
                if current is None or row["source_scene_id"] < current["source_scene_id"]:
                    candidates[parent] = row
        ranked = sorted(
            candidates.values(),
            key=lambda row: (hashlib.sha256(("pilot-v1/" + row["parent_scene_id"]).encode("utf-8")).hexdigest(),
                             row["parent_scene_id"]),
        )
        if len(ranked) < count:
            raise ManifestError(f"Pilot stratum {config_id} needs {count} distinct dev parents, found {len(ranked)}")
        for rank, row in enumerate(ranked[:count], 1):
            parent = row["parent_scene_id"]
            if parent in parents_used:
                raise ManifestError(f"Pilot strata reuse parent {parent!r}")
            parents_used.add(parent)
            selected.append({
                **row, "pilot_stratum": config_id, "pilot_rank": rank,
                "selection_sha256": hashlib.sha256(("pilot-v1/" + parent).encode("utf-8")).hexdigest(),
                "diagnostic_300s": rank == 1,
            })
    return selected


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def build_manifests(project_root: Path, output_dir: Path) -> dict[str, Any]:
    """Validate design joins and export frozen evaluator/public task manifests.

    Return schema: ``counts`` contains ``all``, ``all_by_split``, ``core``,
    ``core_by_split``, ``excluded_strata``, and per-file ``tasks`` counts;
    ``source_hashes`` and ``output_hashes`` map relative paths to SHA256 digests;
    ``pilot_ids`` follows stratum/rank selection order.  All counts are nominal,
    and every scene's historical ``usage_status`` remains ``unknown``.

    Recorded protocol input hashes are verified.  The v3 hash inventory is
    validated and copied into the secret manifests; hashing every observation
    and truth file is a separate full-data integrity audit.
    """
    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve()
    protocol_path = _relative_file(project_root, PROTOCOL_PATH)
    try:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ManifestError(f"Invalid evaluation protocol: {exc}") from exc
    if not isinstance(protocol, dict):
        raise ManifestError("Evaluation protocol must be an object")
    provenance = protocol.get("provenance", {})
    expected_hashes = provenance.get("input_sha256") if isinstance(provenance, dict) else None
    if not isinstance(expected_hashes, dict) or not {INDEX_PATH, SPLIT_PATH}.issubset(expected_hashes):
        raise ManifestError("Protocol must record scene-index and split-manifest input hashes")
    source_hashes = {PROTOCOL_PATH: _sha256(protocol_path)}
    for relative, expected in sorted(expected_hashes.items()):
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ManifestError(f"Invalid recorded SHA256 for {relative}")
        actual = _sha256(_relative_file(project_root, relative))
        if actual != expected:
            raise ManifestError(f"Recorded input hash mismatch for {relative}: expected={expected}, actual={actual}")
        source_hashes[relative] = actual

    index_rows = _read_csv(_relative_file(project_root, INDEX_PATH),
                           ("opaque_id", "source_scene_id", "source_config_id", "n_lines"))
    split_rows = _read_csv(_relative_file(project_root, SPLIT_PATH),
                           ("scene_id", "config_id", "parent_scene_id", "split", "scene_family", "seed"))
    hash_path = _relative_file(project_root, HASH_TABLE_PATH)
    hash_rows = _read_csv(hash_path, ("opaque_id", "kind", "path", "bytes", "sha256"))
    source_hashes[HASH_TABLE_PATH] = _sha256(hash_path)
    by_opaque = _unique(index_rows, "opaque_id", INDEX_PATH)
    by_source = _unique(index_rows, "source_scene_id", INDEX_PATH)
    by_scene = _unique(split_rows, "scene_id", SPLIT_PATH)
    if set(by_source) != set(by_scene):
        missing = sorted(set(by_source) - set(by_scene))[:5]
        extra = sorted(set(by_scene) - set(by_source))[:5]
        raise ManifestError(f"Scene-index/split join is not one-to-one: missing={missing}, extra={extra}")

    parent_splits: dict[str, str] = {}
    for row in split_rows:
        if row["split"] not in SPLITS:
            raise ManifestError(f"Unknown split {row['split']!r} for {row['scene_id']}")
        parent = row["parent_scene_id"]
        if parent in parent_splits and parent_splits[parent] != row["split"]:
            raise ManifestError(f"Parent {parent!r} crosses splits: {parent_splits[parent]} vs {row['split']}")
        parent_splits[parent] = row["split"]

    hashes: dict[tuple[str, str], dict[str, str]] = {}
    paths_seen: set[str] = set()
    for row in hash_rows:
        opaque, kind = row["opaque_id"], row["kind"]
        if opaque not in by_opaque:
            raise ManifestError(f"Hash table contains unknown opaque_id {opaque!r}")
        if kind not in {"solver_input", "secret_truth"}:
            raise ManifestError(f"Unknown v3 hash kind {kind!r}")
        key = (opaque, kind)
        if key in hashes:
            raise ManifestError(f"Duplicate hash-table key {key!r}")
        suffix = ".jsonl" if kind == "solver_input" else ".npz"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", opaque):
            raise ManifestError(f"Unsafe opaque_id {opaque!r}")
        expected_path = f"{kind}/{opaque}{suffix}"
        if row["path"] != expected_path or row["path"] in paths_seen:
            raise ManifestError(f"Unexpected or duplicate v3 hash-table path {row['path']!r}")
        _integer(row["bytes"], f"bytes for {key!r}", minimum=1)
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ManifestError(f"Invalid file SHA256 for {key!r}")
        paths_seen.add(row["path"])
        hashes[key] = row
    missing_keys = {(opaque, kind) for opaque in by_opaque for kind in ("solver_input", "secret_truth")} - set(hashes)
    if missing_keys:
        raise ManifestError(f"Missing v3 hash-table rows: {sorted(missing_keys)[:5]}")

    core_protocol = protocol.get("s_core_v1")
    if not isinstance(core_protocol, dict):
        raise ManifestError("Protocol is missing s_core_v1")
    config_ids = core_protocol.get("config_ids")
    if (not isinstance(config_ids, list) or not config_ids
            or any(not isinstance(x, str) or not x or x != x.strip() for x in config_ids)
            or len(config_ids) != len(set(config_ids))):
        raise ManifestError("s_core_v1.config_ids must be a nonempty, unique string whitelist")
    core_configs = set(config_ids)
    unknown_configs = core_configs - {row["source_config_id"] for row in index_rows}
    if unknown_configs:
        raise ManifestError(f"Core whitelist configurations are absent: {sorted(unknown_configs)}")

    all_rows: list[dict[str, Any]] = []
    for index_row in sorted(index_rows, key=lambda row: row["opaque_id"]):
        opaque = index_row["opaque_id"]
        split = by_scene[index_row["source_scene_id"]]
        if index_row["source_config_id"] != split["config_id"]:
            raise ManifestError(f"Configuration conflict for {opaque}: index={index_row['source_config_id']}, split={split['config_id']}")
        row: dict[str, Any] = {
            "dataset_version": "v3", **index_row,
            "parent_scene_id": split["parent_scene_id"], "split": split["split"],
            "scene_family": split["scene_family"], "seed": split["seed"],
            "n_lines": _integer(index_row["n_lines"], f"n_lines for {opaque}", minimum=1),
            "count_status": "nominal", "usage_status": "unknown",
            "permitted_role": "development" if split["split"] == "dev" else "exploratory_only_pending_usage_audit",
            "calibration_role": "",
        }
        row["protocol_scope"] = _scope(row, core_configs)
        if row["protocol_scope"] == "S_core_v1" and row["split"] == "calibration":
            bit = int(hashlib.sha256(("cal-v1/" + row["parent_scene_id"]).encode("utf-8")).hexdigest(), 16) & 1
            row["calibration_role"] = "select" if bit == 0 else "check"
        for kind in ("solver_input", "secret_truth"):
            entry = hashes[(opaque, kind)]
            for field in ("path", "bytes", "sha256"):
                row[f"{kind}_{field}"] = entry[field]
        all_rows.append(row)

    core_rows = [row for row in all_rows if row["protocol_scope"] == "S_core_v1"]
    if any(row["split"] not in {"dev", "calibration", "test_id"} for row in core_rows):
        raise ManifestError("Core whitelist includes a scene outside dev/calibration/test_id")
    all_by_split = dict(sorted(Counter(row["split"] for row in all_rows).items()))
    core_by_split = dict(sorted(Counter(row["split"] for row in core_rows).items()))
    excluded = dict(sorted(Counter(row["protocol_scope"] for row in all_rows if row["protocol_scope"] != "S_core_v1").items()))
    if len(all_rows) != _integer(protocol.get("s_all_total"), "s_all_total"):
        raise ManifestError(f"s_all_total count mismatch: actual={len(all_rows)}, declared={protocol.get('s_all_total')}")
    if len(core_rows) != _integer(core_protocol.get("total"), "s_core_v1.total"):
        raise ManifestError(f"s_core_v1 total count mismatch: actual={len(core_rows)}, declared={core_protocol.get('total')}")
    _expect_counts(core_by_split, core_protocol.get("counts_by_split"), "s_core_v1.counts_by_split")
    if "excluded_strata_counts" in protocol:
        _expect_counts(excluded, protocol["excluded_strata_counts"], "excluded_strata_counts")
    calibration_counts = dict(Counter(row["calibration_role"] for row in core_rows if row["split"] == "calibration"))
    calibration_protocol = protocol.get("calibration_select_check", {})
    if not isinstance(calibration_protocol, dict):
        raise ManifestError("calibration_select_check must be an object")
    _expect_counts(calibration_counts, calibration_protocol.get("nominal_counts"), "calibration_select_check.nominal_counts")

    pilot_rows = _select_pilot(core_rows)
    pilot_ids = [row["opaque_id"] for row in pilot_rows]
    tasks: dict[str, list[dict[str, Any]]] = {
        "dev_opaque": [row for row in core_rows if row["split"] == "dev"],
        "pilot32_opaque": pilot_rows,
        "calibration_select_opaque": [row for row in core_rows if row["calibration_role"] == "select"],
        "calibration_check_opaque": [row for row in core_rows if row["calibration_role"] == "check"],
        "test_id_opaque": [row for row in core_rows if row["split"] == "test_id"],
        "test_ood_opaque": [row for row in all_rows if row["split"] == "test_ood"],
        "challenge_opaque": [row for row in all_rows if row["split"] == "challenge"],
        "pressure_opaque": [row for row in all_rows if row["split"] == "pressure"],
        "all_opaque": all_rows,
    }
    consumption = [{
        "dataset_version": "v3", "opaque_id": row["opaque_id"],
        "parent_scene_id": row["parent_scene_id"], "family_id": row["parent_scene_id"],
        "declared_split": row["split"],
        "assigned_role": f"calibration_{row['calibration_role']}" if row["calibration_role"] else row["split"],
        "protocol_scope": row["protocol_scope"], "usage_status": "unknown",
        "evidence_path": "", "decision_date": "", "permitted_role": row["permitted_role"],
        "count_status": "nominal",
    } for row in all_rows]

    # All validation precedes publication, so a bad join cannot emit a task list.
    outputs = {
        "eval/core_manifest_v1.csv": (MANIFEST_FIELDS, core_rows),
        "eval/all_manifest.csv": (MANIFEST_FIELDS, all_rows),
        "eval/consumption_manifest.csv": (CONSUMPTION_FIELDS, consumption),
        "eval/pilot_selection.csv": (PILOT_FIELDS, pilot_rows),
    }
    outputs.update({f"tasks/{name}.csv": (("opaque_id",), rows) for name, rows in tasks.items()})
    for relative, (fields, rows) in outputs.items():
        _write_csv(output_dir / relative, fields, rows)
    output_hashes = {relative: _sha256(output_dir / relative) for relative in outputs}
    return {
        "protocol_version": protocol.get("protocol_version", "unknown"),
        "count_status": "nominal", "usage_history_verified": False,
        "file_content_hashes_verified": False,
        "counts": {
            "all": len(all_rows), "all_by_split": all_by_split,
            "core": len(core_rows), "core_by_split": core_by_split,
            "excluded_strata": excluded,
            "calibration_select": calibration_counts.get("select", 0),
            "calibration_check": calibration_counts.get("check", 0),
            "pilot": len(pilot_rows), "unknown_usage": len(all_rows),
            "tasks": {name: len(rows) for name, rows in tasks.items()},
        },
        "source_hashes": source_hashes, "output_hashes": output_hashes,
        "pilot_ids": pilot_ids,
    }
