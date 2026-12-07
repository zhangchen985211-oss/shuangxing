"""Read-only audit for the isolated native F16 v2 development run."""

import hashlib
import json
from pathlib import Path

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_native_epoch_replay_v2 import replay_native_epoch_artifact_v2
from dualstar.f16_native_contract import NativeEpochPolicy, load_native_epoch_case
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_epoch_isolated_v3"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
RUN_REPORT = ROOT / "reports" / f"{RUN_ID}_report.json"
AUDIT = ROOT / "reports" / f"{RUN_ID}_audit.json"
OUTPUT = ROOT / "runs" / RUN_ID
PUBLIC_ROOT = ROOT / "data/v3_public/solver_input"
CONFIG = ROOT / "configs/f16_public_pilot_v1.json"
EXPECTED = {
    "061f0a8a68cf59d3": [1, 5],
    "3f07a7f2ce955a86": [1, 7],
    "6a5cd909e1b1bc3f": [1, 6],
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    registration = read_record(REGISTRATION)
    report = read_record(RUN_REPORT)
    if report["run_id"] != RUN_ID or report["status"] != "passed_native_isolated_development_prefix_v2":
        raise ValueError("Native F16 v2 run report has an unexpected identity or status")
    if set(registration["scene_ids"]) != set(EXPECTED) or set(report["cases"]) != set(EXPECTED):
        raise ValueError("Native F16 v2 run changed its fixed development roster")

    source_mismatches = {
        relative: {"registered": expected, "actual": _sha256(ROOT / relative)}
        for relative, expected in registration["files"].items()
        if _sha256(ROOT / relative) != expected
    }
    input_mismatches = {
        scene: {"registered": expected,
                "actual": sha256_file(PUBLIC_ROOT / f"{scene}.jsonl")}
        for scene, expected in registration["inputs"].items()
        if sha256_file(PUBLIC_ROOT / f"{scene}.jsonl") != expected
    }
    if source_mismatches or input_mismatches:
        raise ValueError("Registered Native F16 v2 source or input hashes changed")

    policy_values = json.loads(CONFIG.read_text(encoding="utf-8"))
    policy_values.pop("schema")
    policy_values.pop("roster")
    policy = NativeEpochPolicy(**policy_values)
    cases = {}
    for scene, expected_interval in EXPECTED.items():
        row = report["cases"][scene]
        folder = OUTPUT / scene
        case, _ = load_native_epoch_case(PUBLIC_ROOT / f"{scene}.jsonl", scene, policy)
        if case.input_sha256 != registration["inputs"][scene]:
            raise ValueError(f"Native F16 v2 input identity changed for {scene}")

        session = read_record(folder / "session.json")
        artifact = read_record(folder / "search/final.json")
        terminal = read_record(folder / "terminal.json")
        summary = replay_native_epoch_artifact_v2(case, artifact)
        if (summary != row["summary"] or summary != terminal["summary"]
                or summary["interval"] != expected_interval
                or summary["state"] != "candidate_match"
                or summary["confirmed_match"] is not False
                or summary["counts"] != {"probe": 12, "rotate": 3, "sphere": 4, "seed": 2}
                or summary["unchecked_cells"] != 32
                or summary["product_frontier_count"] != 44
                or summary["logical_stop"] != "pose_budget"):
            raise ValueError(f"Native F16 v2 independently replayed result changed for {scene}")
        if (terminal["truth_read"] is not False
                or terminal["calibration_or_test_algorithm_runs"] != 0
                or terminal["formal_reference_admitted"] is not False
                or terminal["search_sha256"] != sha256_file(folder / "search/final.json")
                or terminal["contract_sha256"] != session["native_v2_contract_sha256"]):
            raise ValueError(f"Native F16 v2 terminal receipt changed for {scene}")

        receipts = {}
        for phase in ("search", "verify"):
            receipt = read_record(folder / f"{phase}_receipt.json")
            command = receipt["command"]
            if (receipt["returncode"] != 0 or "--unshare-all" not in command
                    or "--cap-drop" not in command or "--clearenv" not in command
                    or not receipt["unit"].startswith(RUN_ID + "_")):
                raise ValueError(f"Native F16 v2 {phase} isolation receipt changed for {scene}")
            receipts[phase] = {"unit": receipt["unit"], "returncode": receipt["returncode"],
                               "elapsed_seconds": receipt["elapsed_seconds"]}

        cases[scene] = {
            "input_sha256": case.input_sha256,
            "search_sha256": terminal["search_sha256"],
            "interval": summary["interval"], "state": summary["state"],
            "counts": summary["counts"], "frontier_cells": summary["product_frontier_count"],
            "unchecked_cells": summary["unchecked_cells"],
            "logical_stop": summary["logical_stop"],
            "elapsed_seconds": row["elapsed_seconds"],
            "receipts": receipts,
        }

    artifact = {
        "run_id": RUN_ID,
        "status": "passed_native_v2_isolated_replay_no_interval_improvement",
        "recorded_at": local_time(),
        "registration_sha256": _sha256(REGISTRATION),
        "run_report_sha256": _sha256(RUN_REPORT),
        "registered_source_count": len(registration["files"]),
        "source_hash_mismatches": 0,
        "input_hash_mismatches": 0,
        "independent_host_replay_cases": len(cases),
        "fixed_dev_parents": list(EXPECTED),
        "new_dev_parents": 0,
        "truth_read": False,
        "calibration_or_test_algorithm_runs": 0,
        "formal_reference_admitted": False,
        "pilot32_eligible": False,
        "v1_native_intervals": {
            scene: read_record(ROOT / "runs" / "20261122_f16_native_epoch_isolated_v2"
                               / scene / "search/final.json")["summary"]["interval"]
            for scene in EXPECTED
        },
        "cases": cases,
        "interpretation": {
            "lower_bound": "two independently replayed fixed-pose anchors restore the previously observed partial-match lower bound",
            "global_upper": "unchanged at N; 32 of 44 product cells remain unchecked",
            "scheduler": "outer coverage reaches rotation depth 2, splits one S2 root per active rotation, then balances cell probes",
            "formal_status": "prototype only; no full matching witness, no identity competition search, no formal reference admission",
        },
    }
    write_json(AUDIT, artifact)
    print(json.dumps({"status": artifact["status"], "cases": len(cases),
                      "registered_sources": len(registration["files"]),
                      "audit": str(AUDIT.relative_to(ROOT))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
