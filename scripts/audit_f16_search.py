"""Register, run, or independently recheck the artificial F16 search cases."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_search_replay import replay_artifact
from dualstar.f16_search_contract import make_contract, load_cases
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "configs/f16_artificial_search.json"
PAPER = ROOT / "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf"
TESTS = ROOT / "dualstar_assoc/tests/test_f16_search.py"
EXPECTED = {
    "budget_cutoff": {"lower": 1, "upper": 2, "identity": "not_applicable", "cells_unchecked": 50},
    "rotation_roots_only": {"lower": 1, "upper": 2, "identity": "not_applicable"},
    "rotation_child": {"lower": 2, "upper": 2, "identity": "unresolved", "pose_cell": "R07/1"},
    "ambiguous_full": {"lower": 2, "upper": 2, "identity": "ambiguous"},
    "exclusive_cutoff": {"lower": 2, "upper": 2, "identity": "unresolved", "cells_unchecked": 1},
    "exclusive_full": {"lower": 2, "upper": 2, "identity": "excluded", "cells_unchecked": 0},
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _registration(run_id, cases):
    _require(set(cases) == set(EXPECTED), "Artificial F16 case roster changed")
    return {
        "run_id": run_id,
        "scope": "artificial product-domain search; no dev, calibration, test or truth input",
        "files": {str(path.relative_to(ROOT)): sha256_file(path)
                  for path in (FIXTURE, PAPER, TESTS, Path(__file__).resolve())},
        "contracts": {name: make_contract(case) for name, case in cases.items()},
        "expected_summary_fields": EXPECTED,
        "evidence_requirements": [
            "Budget cutoff retains split, pose and cell stop reasons, a verified local exclusion, and at least one bounded cell with upper < 2.",
            "The rotation child supplies a full witness at an independently checked non-root pose.",
            "Two distinct full witnessed mappings preserve ambiguity at zero cardinality gap.",
            "On two tracks, one unchecked root keeps the competition upper at 2; bounding all roots puts every forbidden-edge upper at 1.",
        ],
        "resource_scope": "logical caps; per-case wall time from setup through fsync and hash; disk replay timed separately",
    }


def _accept(name, summary):
    for field, expected in EXPECTED[name].items():
        _require(summary[field] == expected, f"{name}.{field}: expected {expected!r}, got {summary[field]!r}")
    _require(summary["state"] == "candidate_match", f"{name}: unexpected candidate state")
    if name == "budget_cutoff":
        _require(set(summary["stop_reasons"]) == {"split_budget", "pose_budget", "cell_budget"}
                 and summary["local_epoch_exclusions"] > 0
                 and any(row["upper"] < 2 for row in summary["frontier"].values()),
                 "Budget cutoff didn't also exercise a nontrivial cell bound")
    elif name == "ambiguous_full":
        alternative = summary["competition"]["alternative"]
        _require(alternative is not None and alternative["mapping"] != summary["mapping"],
                 "No distinct full alternative witness")
    elif name in {"exclusive_cutoff", "exclusive_full"}:
        expected = 1 if name == "exclusive_full" else 2
        competition = summary["competition"]
        _require(summary["axis_excluded_edges"] == [[0, 1]] and summary["mapping"] == [[0, 0], [1, 1]]
                 and competition["forbidden_edge_upper"] == [expected, expected]
                 and competition["alternative"] is None, "Full-case identity evidence is incomplete")


def _recheck(case, output, digest):
    path = output / case.name / "search.json"
    _require(sha256_file(path) == digest, f"{case.name}: published artifact hash mismatch")
    return replay_artifact(case, read_record(path))


def _run(cases, output, registration_path, expected):
    from dualstar.verify.f16_search_session import run_search_session

    output.mkdir(parents=True, exist_ok=False)
    results = {}
    try:
        for name, case in cases.items():
            result = run_search_session(output / name, case)
            results[name] = result
            start = perf_counter()
            replay = _recheck(case, output, result["search_sha256"])
            result["disk_replay_seconds"] = perf_counter() - start
            _accept(name, replay)
            print(json.dumps({"case": name, "interval": [replay["lower"], replay["upper"]],
                              "identity": replay["identity"], "wall_seconds": result["wall_seconds"]["total"]}),
                  flush=True)
        _require(_registration(expected["run_id"], cases) == expected, "Inputs or source changed during audit")
        write_json(output / "audit.json", {
            "status": "passed", "recorded_at": local_time(),
            "registration": str(registration_path.relative_to(ROOT)),
            "registration_sha256": sha256_file(registration_path), "cases": results,
            "artificial_search_runs": len(results), "dev_association_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0, "truth_read": False, "tca_policy": "STOP_BEFORE_PILOT32",
        })
    except Exception as exc:
        write_json(output / "failure.json", {"status": "failed", "error": str(exc),
                                             "recorded_at": local_time(), "cases": results})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    parser.add_argument("--run-id", default="20261119_f16_search_v1")
    args = parser.parse_args()
    _require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id), "Invalid run ID")
    cases = load_cases(read_record(FIXTURE))
    output = ROOT / "runs" / args.run_id
    registration_path = ROOT / "reports" / f"{args.run_id}_registration.json"
    expected = _registration(args.run_id, cases)
    if args.mode == "prepare":
        _require(not registration_path.exists() and not output.exists(), "F16 run ID in use")
        write_json(registration_path, {**expected, "registered_at": local_time()})
        print(registration_path.relative_to(ROOT))
        return
    registered = read_record(registration_path)
    _require(registered.pop("registered_at", None) and canonical_hash(registered) == canonical_hash(expected),
             "F16 registration, inputs, source or test changed")
    if args.mode == "run":
        _run(cases, output, registration_path, expected)
    else:
        audit = read_record(output / "audit.json")
        _require(audit["status"] == "passed" and audit["registration_sha256"] == sha256_file(registration_path)
                 and set(audit["cases"]) == set(cases), "F16 audit registration or case roster mismatch")
        for name, case in cases.items():
            result = audit["cases"][name]
            summary = _recheck(case, output, result["search_sha256"])
            _require(canonical_hash(result["summary"]) == canonical_hash(summary), "F16 audit summary changed")
            _accept(name, summary)
    print((output / "audit.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
