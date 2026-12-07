"""Audit the mapping-level obstruction bridge without numerical proposal code."""
import argparse
from pathlib import Path

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from f16_mapping_obstruction_bridge_20261122 import (
    CURRENT_N5_SEARCH, METHOD, OLD_AMBIGUOUS_SEARCH, OLD_ROTATED_SEARCH, ROOT,
    SOURCE_FIXTURE, bridge_summary,
)


RUN_ID = "20261122_f16_mapping_obstruction_bridge_v1"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
OUTPUT = ROOT / "runs" / RUN_ID
FILES = (
    SOURCE_FIXTURE,
    OLD_ROTATED_SEARCH,
    OLD_AMBIGUOUS_SEARCH,
    CURRENT_N5_SEARCH,
    "reports/f16_mapping_obstruction_bridge_20261122.py",
    "scripts/audit_f16_mapping_obstruction_bridge_20261122.py",
    "reports/test_f16_mapping_obstruction_bridge_20261122.py",
    "reports/f16_rotation_upper_split_contract_20261122.py",
    "reports/f16_bound_search_n5_replay_20261122.py",
    "reports/f16_bound_matching_n5_20261122.py",
    "dualstar_assoc/dualstar/f16_adaptation_contract.py",
    "dualstar_assoc/dualstar/evaluation/f16_adaptation_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_search_replay.py",
    "技术实施方案_从零实现_完整版_20261117.md",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def registration():
    return {
        "run_id": RUN_ID,
        "method": METHOD,
        "schema": "f16-mapping-obstruction-bridge-registration-v1",
        "scope": "replay old global full-mapping obstructions and apply survivors to the current ambiguous N5 frontier",
        "files": {path: sha256_file(ROOT / path) for path in sorted(FILES)},
        "resources": {"truth_read": False, "numerical_proposer_imported": False,
                      "production_source_modified": False, "network": "not used"},
        "expectations": {"current_bridge_competition_upper": 5,
                          "old_rotated_positive_control_upper": 4,
                          "identity_confirmed": False},
    }


def check_registration():
    record = read_record(REGISTRATION)
    timestamp = record.pop("registered_at", None)
    require(bool(timestamp), "Bridge registration has no timestamp")
    require(canonical_hash(record) == canonical_hash(registration()),
            "Bridge registration or source hashes changed")


def audit_record():
    result = bridge_summary()
    return {"run_id": RUN_ID, "status": "passed_bridge_nonclosure",
            "registration_sha256": sha256_file(REGISTRATION), "summary": result,
            "mapping_bridge_replayed": True, "competition_below_five_verified": False,
            "truth_read": False, "formal_reference_admitted": False,
            "production_source_modified": False, "pilot32_eligible": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "verify"))
    phase = parser.parse_args().phase
    if phase == "prepare":
        require(not OUTPUT.exists() and not REGISTRATION.exists(), "Bridge run ID is in use")
        write_json(REGISTRATION, {**registration(), "registered_at": local_time()})
        print(REGISTRATION.relative_to(ROOT), flush=True)
        return
    check_registration()
    if phase == "run":
        OUTPUT.mkdir(parents=True, exist_ok=False)
        write_json(OUTPUT / "audit.json", audit_record())
    else:
        require(canonical_hash(audit_record()) == canonical_hash(read_record(OUTPUT / "audit.json")),
                "Published bridge audit differs from read-only replay")
    print((OUTPUT / "audit.json").relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
