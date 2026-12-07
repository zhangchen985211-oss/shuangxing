"""Read-only v2/v3 generator-source intake audit; do not inspect scene payloads."""

import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
import os
from pathlib import Path
import re
from zipfile import ZipFile

from v4_candidate_artifacts import ROOT, digest, load, require, write

FREEZE = ROOT / "dataset_v2/configs/freeze.json"
HISTORY = ROOT / "reports/session_consumption_manifest_20261117.csv"
ARCHIVE_INDEX = ROOT / "reports/preflight/archive_list.txt"
DELIVERY = ROOT / "双星视觉目标匹配方案/交付"
TABLES = ("source_sha256", "label_repair_sha256")


def _loose_matches(roots, expected):
    for root in roots:
        for base, dirs, files in os.walk(root, followlinks=False):
            # These contain data/products, caches, or repository metadata, not
            # incoming source. Do not open or enumerate their payloads.
            dirs[:] = sorted(d for d in dirs if d not in {"data", "scene", "solver_input", "secret_truth", "evaluation_only",
                                                        "__pycache__", ".git", ".pytest_cache"})
            for n in sorted(set(files) & expected):
                path = Path(base) / n
                if path.is_file() and path.resolve() == path and path.stat().st_size <= 4 * 2**20:
                    yield {"basename": n, "location": str(path), "sha256": digest(path)}


def _zip_matches(zips, expected):
    for path in zips:
        with ZipFile(path) as zipped:
            for member in zipped.infolist():
                n = Path(member.filename).name
                # Only bounded candidate source members; never unpack the archive.
                if n in expected and not member.is_dir() and member.file_size <= 4 * 2**20:
                    yield {"basename": n, "location": f"{path}::{member.filename}", "sha256": sha256(zipped.read(member)).hexdigest()}


def audit(roots=(), zips=(), *, day="2026-11-20"):
    date.fromisoformat(day)
    freeze = load(FREEZE)
    entries = [(table, name, value) for table in TABLES for name, value in freeze[table].items()]
    require(all(Path(name).name == name and name.endswith(".py") and re.fullmatch(r"[a-f0-9]{64}", h)
                for _, name, h in entries), "Invalid frozen source entries")
    names = {name for _, name, _ in entries}
    found = list(_loose_matches(roots, names)) + list(_zip_matches(zips, names))
    manifest = []
    for table, name, expected in entries:
        candidates = [{**r, "matches": r["sha256"] == expected} for r in found if r["basename"] == name]
        manifest.append({"table": table, "file": name, "expected_sha256": expected, "candidates": candidates,
                         "verified": any(r["matches"] for r in candidates)})
    with HISTORY.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    source = [r for r in rows if r["dataset_version"] == "v3"]
    nominal = {role: [r for r in source if r["assigned_role"] == f"calibration_{role}"] for role in ("select", "check")}
    counts = {role: {"rows": len(rs), "unique_parent_scenes": len({r["parent_scene_id"] for r in rs}),
                     "usage_status": dict(Counter(r["usage_status"] for r in rs))} for role, rs in nominal.items()}
    verified = sum(r["verified"] for r in manifest)
    tracked = [FREEZE, HISTORY, ARCHIVE_INDEX, Path(__file__).resolve(), *zips]
    return {"date": day, "status": "SOURCE_HASHES_MATCH_REPLAY_AND_HISTORY_PENDING" if verified == len(manifest) else "SOURCE_CHAIN_NOT_RECOVERED",
            "scope": "local_source_and_history_metadata_intake_only", "release_authorized": False, "role_upgrade_performed": False,
            "source_entries": len(manifest), "source_unique_basenames": len(names), "verified_entries": verified,
            "dependency_versions_from_freeze": freeze["dependency_versions"], "entries": manifest,
            "loose_roots": [str(p) for p in roots], "zip_sources": [str(p) for p in zips],
            "prior_tar_index_matching_names_not_verified_from_tar": [line for line in ARCHIVE_INDEX.read_text().splitlines() if Path(line).name in names],
            "v3_history_rows": len(source), "v3_usage_status": dict(Counter(r["usage_status"] for r in source)),
            "main_calibration_nominal": counts, "requested_from_data_owner": ["matching proto source snapshot and license", "locked dependencies",
                    "generation, certification, label repair and export commands", "parent seed lineage and historical access evidence"],
            "artifact_sha256": {str(p): digest(p) for p in tracked}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path, action="append", default=[], help="Optional local directory or ZIP supplied by the data owner")
    p.add_argument("--date", default="2026-11-20")
    args = p.parse_args()
    roots = [DELIVERY, ROOT / "dataset_v2", ROOT / "dataset_v3", ROOT / "scripts", ROOT / "reports/reproducibility"]
    zips = sorted(DELIVERY.glob("*.zip"))
    for given in args.source:
        path = given.resolve(strict=True)
        require(path.is_dir() or path.is_file() and path.suffix.lower() == ".zip", "Expected a local source directory or ZIP")
        (roots if path.is_dir() else zips).append(path)
    result = audit(tuple(dict.fromkeys(roots)), tuple(dict.fromkeys(zips)), day=args.date)
    write(args.output, result)
    print(result["status"], f'{result["verified_entries"]}/{result["source_entries"]} frozen entries')
    print("v3 contact-history census:", result["v3_usage_status"], result["main_calibration_nominal"])


if __name__ == "__main__":
    main()
