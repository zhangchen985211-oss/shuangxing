"""Audit every public input; no evaluation metadata is read here."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import time

from dualstar.io.v3_reader import read_public_meta, read_scene
from dualstar.schema import InputError
from dualstar.utils import write_json


def audit_public(public_root: Path, output: Path, *, expected_ids: list[str] | None = None) -> dict:
    public_root, output = Path(public_root), Path(output)
    source = public_root / "solver_input"
    meta = read_public_meta(source / "_meta.json")
    files = {path.stem: path for path in source.glob("*.jsonl")}
    if expected_ids is not None and set(files) != set(expected_ids):
        raise ValueError("Public scene IDs differ from expected tasks")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    nk = Counter()
    reasons = Counter()
    invalid = 0
    observations = 0
    adjustments = 0
    max_norm_error = 0.0
    with (output / "public_scan.jsonl").open("w", encoding="utf-8") as ledger, (output / "quarantine.jsonl").open("w", encoding="utf-8") as quarantine, (output / "public_input_hashes.csv").open("w", encoding="utf-8") as hashes:
        hashes.write("opaque_id,sha256\n")
        for position, (scene_id, path) in enumerate(sorted(files.items()), 1):
            try:
                batch = read_scene(path, scene_id=scene_id)
                gate = batch.core_reasons()
                record = {
                    "opaque_id": scene_id,
                    "K": batch.k, "N_A": batch.n_a, "N_B": batch.n_b,
                    "core_input_compatible": not gate,
                    "reason_codes": gate,
                    "input_hash": batch.input_hash,
                    "max_norm_error": batch.max_norm_error,
                    "normalization_adjustments": batch.normalization_adjustments,
                }
                observations += int(batch.valid_a.sum() + batch.valid_b.sum())
                adjustments += batch.normalization_adjustments
                max_norm_error = max(max_norm_error, batch.max_norm_error)
                nk[f"K{batch.k}_NA{batch.n_a}_NB{batch.n_b}"] += 1
                hashes.write(f"{scene_id},{batch.input_hash}\n")
                if gate:
                    reasons.update(gate)
                else:
                    reasons["INPUT_COMPATIBLE"] += 1
            except (InputError, OSError, ValueError) as exc:
                invalid += 1
                record = {"opaque_id": scene_id, "core_input_compatible": False, "reason_codes": [getattr(exc, "reason", "INPUT_INVALID")], "error": str(exc)}
                quarantine.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                reasons.update(record["reason_codes"])
            ledger.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if position % 1000 == 0 or position == len(files):
                print(f"public audit {position}/{len(files)} invalid={invalid} elapsed={time.monotonic()-started:.1f}s", flush=True)
    report = {
        "status": "passed" if invalid == 0 else "failed",
        "meta": meta,
        "scene_count": len(files), "invalid_scene_count": invalid,
        "observation_count": observations,
        "input_compatibility_counts": dict(sorted(reasons.items())),
        "nk_counts": dict(sorted(nk.items())),
        "normalization_adjustments": adjustments,
        "max_norm_error": max_norm_error,
        "elapsed_s": time.monotonic() - started,
        "note": "Input compatibility is not design-layer membership, identifiability, or algorithm accuracy.",
        "isolation": "public reader imports no evaluation module; process/filesystem isolation is not claimed",
    }
    write_json(output / "public_audit.json", report)
    return report
