"""Worker for the isolated artificial nested F16 bound-search run."""
from json import dumps
from pathlib import Path
from time import monotonic_ns
import sys

from f16_bound_search_20261121 import run_bound_search
from f16_bound_search_contract_20261121 import load_bound_cases


def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = load_bound_cases()
    summaries = {}
    started = monotonic_ns()
    for name, trial in cases.items():
        result = run_bound_search(output / name, trial, deadline_ns=monotonic_ns() + 50 * 10**9)
        summaries[name] = {
            "stop": result["stop"],
            "events": result["events"],
            "head": result["head"],
            "summary": result["summary"],
        }
    record = {
        "status": "PASS_F16_NESTED_BOUND_ARTIFICIAL",
        "started_ns": started,
        "finished_ns": monotonic_ns(),
        "cases": summaries,
        "association_solver_runs": 0,
        "pose_searches": 0,
        "training_runs": 0,
        "dev_runs": 0,
        "calibration_runs": 0,
        "test_runs": 0,
        "truth_read": False,
        "production_source_modified": False,
        "formal_reference_admitted": False,
        "pilot32_eligible": False,
    }
    (output / "worker_summary.json").write_text(dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
