"""Read only the named v4 catalog metadata and receipts; never approve G1."""

import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

from v4_candidate_artifacts import ROOT, require, write


LEGACY = "双星视觉目标匹配方案/交付/双星研究数据集_v4"
DESIGN = "docs/审查附件/v4.1正式批设计草案_v0.1.md"
PRE = "reports/20261120_v4_1_dev_preflight_v1_registration.json"
FULL = "reports/20261120_v4_1_full_dev_v1_registration.json"
ENTRY = "reports/20261120_v4_1_g1_entry_v2_registration.json"
ENTRY_RECEIPT = "reports/v4_1_g1_entry_v2_audit_20261120.json"
PRE_RECEIPT = "data/v4_1_dev_preflight/20261120_v4_1_dev_preflight_v1/audit.json"
FULL_RECEIPT = "data/v4_1_full_dev/20261120_v4_1_full_dev_v1/generation_audit.json"
TRAIN = {
    "reports/20261119_v4_f0_train_v1_registration.json": "0360967516282557fe0fa13ef75ceafcc2221459909226945a1d35767d63a78b",
    "reports/20261119_v4_f0_tracking_v1_registration.json": "d9c884d642c147514276e6b097181285dd6b81df8662465226aa988d49a5fab9",
    "reports/20261119_v4_tracklets_v1_registration.json": "fc7e33bc064a7cf63081d86b098d8ec949600554a3a8cc51443a07ea345253b8",
    "reports/20261119_v4_candidate_g0_v1_registration.json": "280acee92464816edb8d347cdd41e1e53b5e98540add178b502aa043f51f99ed",
    "reports/20261119_v4_rank_ablation_v1_registration.json": "a2d85c412735ad49eaa70a34ee4f1b2952037f2f852532e26736db982f29768c",
    "reports/20261119_v4_rank_seed_ablation_v1_registration.json": "2a4f796793d8d1d298245b4ce1584a730341bf97a85d635228674f8f7b8547c8",
    "reports/20261120_v4_partial_unknown_train_v1_registration.json": "e42f2bd0008b4395d921f311898a24d47ccdf1c2c7a9885d5c7ee22df424f1fc",
}
PINS = {DESIGN: "fa461ead50e2bd1874b7a7a3c4f84d43e0dd696a302fd702825c6b6332fa6947",
        PRE: "865b55e95d8322da411829764d23fb75c3080976fffddcbd8bdf91ce8b0f6b8e",
        FULL: "7f09e82aab71ce0ce8fd3b40dddea85908f3103489692edc07c115b40f24b224",
        PRE_RECEIPT: "7e69e1823cd0ebd131e414569a076ce65953c917b10bf9ab4fe4e7b7e74d2fce",
        FULL_RECEIPT: "a3db66f1e11117148ef395061cb1109264a531c8e6e0a4bd7671e1c0c4370925",
        ENTRY: "b56367038b6cae3233dbef469f7e0bc38d4bd3491273b9a15856be1516de7389",
        ENTRY_RECEIPT: "d0f8a77e5ead9ea8193ce6cf81c118f5ff7dc772f5a85d94a5922963e9b4ce48",
        **TRAIN}
SOURCES = ("design.py", "orbit_core.py", "legacy_geometry.py", "generate.py")
INVENTORY = "reports/release_inventory.json"
MANIFEST, SPLITS, CATALOG = "configs/manifest.json", "configs/splits.json", "reports/sequence_catalog.csv"
LEGACY_FILES = (INVENTORY, MANIFEST, SPLITS, CATALOG, "reports/environment.json", "requirements-lock.txt", "README.md",
                *(f"src/{name}" for name in SOURCES))
ALLOWED = frozenset(PINS) | {f"{LEGACY}/{name}" for name in LEGACY_FILES}
PROFILES = ("control", "wide_baseline", "pointing_partial", "identity_negative", "asynchronous", "projected_crossing",
            "physical_interruption", "sensor_stress")
SPLIT_COUNTS = {"train": 35, "validation": 5, "test": 10}
FLAGS = dict.fromkeys(("generation_authorized", "release_authorized", "scoring_authorized"), False)
STATUS = "G1_LOCAL_METADATA_CHECKED_ADMIN_REVIEW_PENDING"


def _read(root, rel):
    require(rel in ALLOWED, "Read outside the fixed metadata allowlist")
    p = root / rel
    require(p.resolve() == p and p.is_file() and p.stat().st_size <= 2**21, "Unexpected metadata file type, location or size")
    return p.read_bytes()


def _json(raw):
    def unique(pairs):
        values = dict(pairs)
        require(len(values) == len(pairs), "Duplicate metadata JSON key")
        return values

    def invalid(_value):
        raise ValueError("Non-finite metadata JSON value")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def _matches(raw, expected):
    require(sha256(raw).hexdigest() == expected, "Metadata digest differs from its frozen reference")


def _coverage(rows, split_rows, csv_rows):
    require(type(rows) is list and len(rows) == 400, "Wrong frozen sequence count")
    by_id, pairs, family_split = {}, set(), {}
    for row in rows:
        sid, fid, pi, profile, split = (row[k] for k in ("sequence_id", "family_id", "profile_index", "profile", "split"))
        require(type(sid) is str and re.fullmatch(r"S[0-9]{4}", sid) and sid not in by_id and type(fid) is int and 0 <= fid < 50
                and type(pi) is int and 0 <= pi < len(PROFILES) and profile == PROFILES[pi] and split in SPLIT_COUNTS,
                "Invalid or duplicate frozen sequence metadata")
        require((fid, pi) not in pairs and family_split.setdefault(fid, split) == split, "Missing or reassigned family/profile key")
        pairs.add((fid, pi))
        by_id[sid] = (fid, profile, split, row["metrics"]["target_count"])
    require(pairs == {(f, p) for f in range(50) for p in range(len(PROFILES))}
            and Counter(family_split.values()) == SPLIT_COUNTS, "Frozen family/profile coverage differs")
    require(split_rows.keys() == SPLIT_COUNTS.keys() and all(type(ids) is list and len(ids) == 8 * SPLIT_COUNTS[label]
            and set(ids) == {sid for sid, row in by_id.items() if row[2] == label} for label, ids in split_rows.items()),
            "Split metadata differs from the manifest")
    csv_projection = {r["sequence_id"]: (int(r["family_id"]), r["profile"], r["split"], int(r["target_count"])) for r in csv_rows}
    require(len(csv_rows) == 400 and csv_projection == by_id, "CSV catalog disagrees with the manifest")
    return by_id


def _training(registrations, by_id):
    expected = {sid for sid, (_, profile, split, n) in by_id.items() if (profile, split) == ("control", "train") and n in (6, 8)}
    require(len(expected) == 12, "Wrong frozen development roster size")
    for reg in registrations:
        ids = reg["roster"]
        role = reg.get("role", reg.get("declared_role"))
        require(role in ("train_only_development", "train_control_development_only") and len(ids) == 12 and set(ids) == expected,
                "The known training registration is not the same frozen cohort")
    count = len({by_id[sid][0] for sid in expected})
    require(count == 12, "Known training sequences do not map to distinct old control families")
    return count


def _dev_count(pre, full, pre_qa, full_qa, by_id):
    a, b = pre["development"], full["development"]
    require(a["role"] == b["role"] == full["role"] == "dev_only" and full["generation_of_formal_batch"] is False
            and all(r["release_authorized"] is False for r in (a, b, full, pre_qa, full_qa)), "Unexpected dev authorization or role")
    require(all(a[k] == b[k] for k in ("scenes", "seed_namespace", "master_seed"))
            and a["original_exposure_times_s"] == [44., 60., 76.]
            and b["original_exposure_times_s"] == list(range(0, 121, 2)), "Fixed dev lineage or full-frame extension differs")
    rows = a["scenes"]
    sids = {r["opaque_id"] for r in rows}
    require(len(rows) == len(sids) == len({r["family_id"] for r in rows}) == 2 and sids.isdisjoint(by_id)
            and {r["target_count"] for r in rows} == {6, 8} and all(r["profile_index"] == 0 for r in rows)
            and a["master_seed"] != pre["legacy"]["master_seed"], "Expected two distinct known dev families")
    counts = full_qa["comparison"]
    require(pre_qa["status"] == "DEV_PREFLIGHT_PASSED_NO_RELEASE" and pre_qa["registration_sha256"] == PINS[PRE]
            and full_qa["status"] == "FULL_FRAME_DEV_EXPORT_VALIDATED" and full_qa["total_frames"] == 244
            and counts == {"legacy_families": 50, "development_families": 2, "family_pairs": 101, "track_pairs": 13499, "conflicts": []}
            and full["source_sha256"][PRE] == PINS[PRE] and full["source_sha256"][PRE_RECEIPT] == PINS[PRE_RECEIPT],
            "Dev audit linkage or scope differs")
    return len(rows)


def metadata(root):
    old, digests, referenced = {}, {}, {}
    for rel, pin in PINS.items():
        raw = _read(root, rel)
        _matches(raw, pin)
        digests[rel] = pin
        if rel != DESIGN:
            referenced[rel] = _json(raw)
    pre, full = (referenced[k] for k in (PRE, FULL))
    for name in LEGACY_FILES:
        rel = f"{LEGACY}/{name}"
        old[name] = _read(root, rel)
        digests[rel] = sha256(old[name]).hexdigest()
        if rel in pre["artifact_sha256"]:
            require(digests[rel] == pre["artifact_sha256"][rel] == full["source_sha256"][rel], "Dev legacy anchor differs")
    inventory = _json(old[INVENTORY])["files"]
    require(all(inventory[name] == {"bytes": len(old[name]), "sha256": digests[f"{LEGACY}/{name}"]}
                for name in LEGACY_FILES if name != INVENTORY), "Legacy source/metadata disagree with the pinned release inventory")
    fingerprint = sha256(b"".join(n.encode() + old[f"src/{n}"] for n in SOURCES)).hexdigest()
    m, env, original = _json(old[MANIFEST]), _json(old["reports/environment.json"]), pre["legacy"]
    require(original == full["legacy"] and original["metadata_only"] is True and original["family_ids"] == list(range(50))
            and m["version"] == env["dataset_version"] == original["version"] == "4.0.0-research"
            and fingerprint == env["generator_sha256"] == original["generator_sha256"]
            and m["master_seed"] == original["master_seed"], "Legacy source fingerprint, version or recorded scope differs")
    csv_rows = list(csv.DictReader(io.StringIO(old[CATALOG].decode("utf-8-sig"))))
    by_id = _coverage(m["sequences"], _json(old[SPLITS]), csv_rows)
    require(referenced[next(iter(TRAIN))]["roster_source_sha256"][CATALOG] == digests[f"{LEGACY}/{CATALOG}"], "Training metadata source differs")
    train = _training([referenced[k] for k in TRAIN], by_id)
    dev = _dev_count(pre, full, referenced[PRE_RECEIPT], referenced[FULL_RECEIPT], by_id)
    g1 = referenced[ENTRY_RECEIPT]
    require(g1["registration_sha256"] == PINS[ENTRY] and g1["status"] == "ARTIFICIAL_ENTRY_INTEGRATION_PASSED_NO_AUTHORIZATION"
            and g1["source_only_isolation_verified"] is True and all(g1[k] is False for k in FLAGS), "Prior entry receipt differs")
    return {"legacy_version": m["version"], "legacy_source_fingerprint_matches": True, "legacy_sequence_metadata_rows": len(by_id),
            "legacy_control_base_families": sum(r[1] == "control" for r in by_id.values()), "legacy_splits_family_counts": SPLIT_COUNTS,
            "known_legacy_training_registrations": len(TRAIN), "known_legacy_training_families_already_in_control": train,
            "known_v41_dev_registrations": 2, "known_distinct_v41_dev_families": dev, "known_base_family_union": 50 + dev,
            "historical_unrecorded_batches": "unknown", "real_catalog_signoff": "pending", "payloads_opened": False,
            "metadata_and_receipt_sha256": digests}


def _filesystem(path):
    dev, v = path.stat().st_dev, os.statvfs(path)
    info = subprocess.check_output(["/usr/bin/findmnt", "--noheadings", "--output", "FSTYPE,FS-OPTIONS", "--target", str(path)],
                                   text=True, timeout=5).strip().split(maxsplit=1)
    options = info[1].split(",") if len(info) > 1 else []
    quota_options = {"quota", "usrquota", "grpquota", "prjquota", "uquota", "gquota", "pquota", "usrjquota", "grpjquota", "project"}
    return dev, {"filesystem_type": info[0], "available_to_unprivileged_bytes": v.f_frsize * v.f_bavail,
                 "available_inodes": v.f_favail, "mode_octal": format(stat.S_IMODE(path.stat().st_mode), "04o"),
                 "mount_quota_options_visible": sorted(x for x in options if x.partition("=")[0] in quota_options)}


def host_snapshot(root):
    path = root / "data"
    # Check parent directories only, not any dataset or proposed private root.
    data_dev, data = _filesystem(path)
    temp_dev, temp = _filesystem(Path(tempfile.gettempdir()))
    runtime = {"python": sys.version, "numpy": version("numpy"), "scipy": version("scipy"), "threadpoolctl": version("threadpoolctl")}
    frozen = _json(_read(root, ENTRY))
    require(sys.executable == frozen["environment"]["executable"], "Run the local check in the existing shuangxing environment")
    return {"observed_at_shanghai": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "scope": "current shell and workspace parent only", "environment": Path(sys.prefix).name, "versions": runtime,
            "g1_fixture_runtime_versions_match": all(frozen["environment"][k] == v for k, v in runtime.items()),
            "workspace_data_parent": data, "shell_temp_parent": temp, "same_filesystem_by_device": data_dev == temp_dev,
            "visible_logical_cpus": len(os.sched_getaffinity(0)), "shell_rlimit_as_bytes": list(resource.getrlimit(resource.RLIMIT_AS)),
            "shell_rlimit_fsize_bytes": list(resource.getrlimit(resource.RLIMIT_FSIZE)), "quota_client_present": shutil.which("quota") is not None,
            "bwrap_and_prlimit_present": all(os.access(p, os.X_OK) for p in ("/usr/bin/bwrap", "/usr/bin/prlimit")),
            "approved_run_root": "pending", "actual_user_project_quota": "unverified", "actual_acl": "unverified",
            "production_peak_space_and_failure_persistence": "unverified", "production_worker_capacity": "unverified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New aggregate receipt, never overwritten")
    args = parser.parse_args()
    history = metadata(ROOT)
    snapshot = host_snapshot(ROOT)
    paths = history["metadata_and_receipt_sha256"]
    source = Path(__file__).resolve()
    paths[source.relative_to(ROOT).as_posix()] = sha256(source.read_bytes()).hexdigest()
    frames = 60 * 2 * 61
    result = {"status": STATUS, **FLAGS, "formal_families": 0, "approved_gates": 0, "history": history, "host": snapshot,
              "planned_raw_pixels_only": {"frames": frames, "bytes": frames * 512 * 512 * 2},
              "pending": ["history_coverage_and_use_permission", "actual_rng_domains_and_coordinate_provenance",
                          "data_custodian_and_independent_reviewer", "production_filesystem_quota_acl_and_peak_budget",
                          "formal_entry_freeze_and_failure_persistence", "G1_signature"]}
    write(args.output, result)
    print(STATUS, f"{history['legacy_control_base_families']} legacy control + {history['known_distinct_v41_dev_families']} known dev; no formal authorization")


if __name__ == "__main__":
    main()
