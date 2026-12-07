"""Run the first-epoch integration bridge on the registered public dev inputs.

This is a development diagnostic. It is deliberately not a formal native
F16 admission run because the bridge still uses the existing inspired search
and has no OS file namespace isolation.
"""

import csv
import json
from pathlib import Path
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_native_replay import replay_native_artifact
from dualstar.f16_native_contract import NativeEpochPolicy, load_native_epoch_case
from dualstar.f16_native_search import run_native_epoch_session
from dualstar.utils import local_time, sha256_file


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_epoch_integration_v2"
CONFIG = ROOT / "configs/f16_public_pilot_v1.json"
ROSTER = ROOT / "tasks/tca_foundations_dev.csv"
PUBLIC_ROOT = ROOT / "data/v3_public/solver_input"
OUTPUT = ROOT / "runs" / RUN_ID
REPORT = ROOT / "reports" / f"{RUN_ID}_report.json"
NANO = 10**9


def _scene_ids():
    with ROSTER.open(newline="", encoding="utf-8") as handle:
        return [row["opaque_id"] for row in csv.DictReader(handle)]


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.pop("schema")
    config.pop("roster")
    policy = NativeEpochPolicy(**config)
    OUTPUT.mkdir(exist_ok=False)
    results = {}
    try:
        for scene_id in _scene_ids():
            path = PUBLIC_ROOT / f"{scene_id}.jsonl"
            case, batch = load_native_epoch_case(path, scene_id, policy)
            folder = OUTPUT / scene_id
            folder.mkdir()
            checkpoints = []
            deadline = monotonic_ns() + policy.wall_seconds * NANO
            search_until = deadline - policy.replay_reserve_seconds * NANO
            started = monotonic_ns()
            run = run_native_epoch_session(
                folder / "search", case, batch, deadline, search_until,
                lambda **row: checkpoints.append(row),
            )
            elapsed = (monotonic_ns() - started) / NANO
            artifact_path = folder / "search" / "final.json"
            artifact = read_record(artifact_path)
            summary = replay_native_artifact(case, artifact)
            results[scene_id] = {
                "input_path": str(path.relative_to(ROOT)),
                "input_sha256": case.input_sha256,
                "contract": case.contract(),
                "summary": summary,
                "run": run,
                "checkpoint_count": len(checkpoints),
                "final_sha256": sha256_file(artifact_path),
                "elapsed_seconds": elapsed,
            }
            print(f"{scene_id}: {summary['interval']} {summary['state']} {elapsed:.3f}s", flush=True)
        report = {
            "run_id": RUN_ID,
            "status": "passed_integration_development_diagnostic",
            "recorded_at": local_time(),
            "method": "f16-inspired-native-epoch-integration-v1",
            "reference_target": "F16-native-epoch",
            "formal_reference_admitted": False,
            "declared_role": "public_development_only",
            "policy": {
                "observations_read": True,
                "truth_read": False,
                "calibration_or_test_algorithm_runs": 0,
                "association_solver_runs": len(results),
                "file_isolation": "public input allowlist only; no OS filesystem namespace",
                "resource_isolation": "screen host process; no native cgroup worker",
            },
            "cases": results,
            "next_action": "Replace the bridge with a native search and independent replay before formal admission.",
        }
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(REPORT.relative_to(ROOT))
    except Exception as exc:
        failure = {"run_id": RUN_ID, "status": "failed", "reason": str(exc), "completed_cases": results}
        REPORT.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()

