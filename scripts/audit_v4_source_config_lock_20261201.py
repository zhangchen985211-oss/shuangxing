#!/usr/bin/env python3
"""Read-only audit of the registered V4 C/UA source, config, and receipt locks.

Reads registrations, job configs, and source/snapshot bytes for hashing. It
does not open dataset arrays, private truth, predictions, or scored outputs.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261201_v4_c_ua_independent_replication_v4"
PROTOCOL = "docs/审查附件/v4_C_UA全流程新名册独立复验协议_v4.0.md"


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Expected canonical regular file: {path}")
    return digest_bytes(path.read_bytes())


def canonical_hash(value):
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False).encode("utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    # Importing the locked runner provides the same canonical contract hash
    # routine used to create the engineering-preflight receipt. No stage runs.
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import run_v4_c_ua_independent_replication_v4_20261201 as runner
    import v4_candidate_artifacts

    registration_path = RUN / "generation_registration.json"
    receipt_path = RUN / "generation_receipt.json"
    preflight_path = RUN / "engineering_preflight.json"
    presampling_path = RUN / "presampling_registration.json"
    protocol_registration_path = RUN / "registration.json"

    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    presampling = json.loads(presampling_path.read_text(encoding="utf-8"))
    protocol_registration = json.loads(protocol_registration_path.read_text(encoding="utf-8"))
    experiment = registration["experiment_contract"]
    source_pins = experiment["source_sha256"]
    snapshot_pins = experiment["generation_source_sha256"]

    require(registration["frozen_sha256"] == snapshot_pins,
            "Registration and experiment generator snapshot maps differ")
    require(all(not Path(name).is_absolute() and ".." not in Path(name).parts
                and not name.startswith("data/") and "evaluation_only" not in name
                and "truth" not in name.lower() for name in source_pins),
            "Source lock contains a data/truth path or unsafe relative path")
    v4_candidate_artifacts.check_hashes(ROOT, source_pins)

    snapshot_root = RUN / "generation_snapshot"
    for rel, expected in snapshot_pins.items():
        path = snapshot_root / rel
        require(path.is_file() and path.resolve() == path and digest(path) == expected,
                f"Generation snapshot pin differs: {rel}")

    registration_hash = digest(registration_path)
    receipt_hash = digest(receipt_path)
    require(receipt["registration_sha256"] == registration_hash,
            "Generation receipt is not bound to generation registration")

    pins = registration["engineering_preflight_sha256"]
    require(set(pins) == {"engineering_preflight.json", "presampling_registration.json"},
            "Unexpected preflight pin-map schema")
    require(digest(preflight_path) == pins["engineering_preflight.json"]
            == presampling["engineering_preflight_sha256"],
            "Engineering-preflight hash chain differs")
    require(digest(presampling_path) == pins["presampling_registration.json"],
            "Presampling-registration hash differs")
    require(presampling["execution_contract"] == experiment,
            "Presampling contract differs from registered execution contract")
    require(preflight["experiment_contract_sha256"] == runner.artifacts._sha(experiment),
            "Engineering preflight is bound to a different execution contract")

    protocol_registration_hash = digest(protocol_registration_path)
    require(experiment["protocol_registration_sha256"] == protocol_registration_hash,
            "Protocol registration hash differs")
    require(experiment["protocol_sha256"] == source_pins[PROTOCOL],
            "Protocol source and source-lock hashes differ")

    job_files = {}
    for arm in ("C", "UA"):
        job_path = RUN / "predictions" / f"{arm}_job.json"
        job = json.loads(job_path.read_text(encoding="utf-8"))
        require(job == experiment["jobs"][arm], f"{arm} job differs from registered config")
        job_files[arm] = {
            "sha256": digest(job_path),
            "matches_registered_config": True,
        }

    runtime = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "opencv-python-headless": importlib.metadata.version("opencv-python-headless"),
        "threadpoolctl": importlib.metadata.version("threadpoolctl"),
        "Pillow": importlib.metadata.version("Pillow"),
    }
    require(runtime == experiment["runtime"], "Runtime versions differ from the registration")
    require(receipt["status"] == "FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED"
            and receipt["release_authorized"] is False
            and receipt["scoring_authorized"] is False
            and receipt["solver_invoked"] is False,
            "Generation receipt scope or state differs")

    return {
        "kind": "v4_source_config_lock_readonly_audit_v2",
        "batch_id": experiment["batch_id"],
        "decision": "PASS_SOURCE_SNAPSHOT_CONFIG_AND_RECEIPT_BINDINGS",
        "scope": {
            "solver_invoked": False,
            "worker_or_generation_stage_invoked": False,
            "dataset_arrays_opened": False,
            "private_truth_values_read": False,
            "prediction_or_scoring_started": False,
        },
        "audit_script_sha256": digest(Path(__file__).resolve()),
        "counts": {
            "live_source_pins_verified": len(source_pins),
            "generation_snapshot_pins_verified": len(snapshot_pins),
            "job_configs_verified": len(job_files),
        },
        "hashes": {
            "generation_registration_sha256": registration_hash,
            "generation_receipt_sha256": receipt_hash,
            "receipt_registration_sha256": receipt["registration_sha256"],
            "engineering_preflight_sha256": pins["engineering_preflight.json"],
            "presampling_registration_sha256": pins["presampling_registration.json"],
            "protocol_registration_sha256": protocol_registration_hash,
            "protocol_source_sha256": experiment["protocol_sha256"],
            "live_source_map_sha256": canonical_hash(source_pins),
            "generation_snapshot_map_sha256": canonical_hash(snapshot_pins),
        },
        "job_configs": job_files,
        "runtime": runtime,
        "resource_contract": experiment["resources"],
        "generation_receipt_state": {
            "status": receipt["status"],
            "release_authorized": receipt["release_authorized"],
            "scoring_authorized": receipt["scoring_authorized"],
            "solver_invoked": receipt["solver_invoked"],
        },
        "source_lock_excludes_dataset_and_truth_paths": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new JSON receipt; existing files are never replaced")
    args = parser.parse_args(argv)
    rendered = json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
