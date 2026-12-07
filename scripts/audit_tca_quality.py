#!/usr/bin/env python3
"""Pre-register local quality replay of four frozen candidates, without search."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import time

from dualstar.evaluation.exact_coverage_replay import canonical_hash, read_json, sha256_file
from dualstar.evaluation.quality_replay import QualityThresholds, replay_quality
from dualstar.utils import local_time, prepare_output, write_json


ROOT = Path(__file__).resolve().parents[1]
FLAGS = dict(interval_certified=False, coverage_closed=False, confirmed_match=False, pruning=False)
SCENES = ("artificial_permuted", "061f0a8a68cf59d3", "3f07a7f2ce955a86", "6a5cd909e1b1bc3f")
CONFIGURATION = {"sqrt_bits": 192, "retry_sqrt_bits": 384, "v_floor": 1e-24,
                 "quality_thresholds": {"min_pose_singular_value": None,
                                        "max_pose_condition": None, "max_depth_condition": None}}
SOURCE_PATHS = (
    "scripts/audit_tca_quality.py", "dualstar_assoc/dualstar/evaluation/quality_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_candidate_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_coverage_replay.py",
    "dualstar_assoc/dualstar/evaluation/assignment_verifier.py", "dualstar_assoc/dualstar/utils.py",
)
TEST_PATHS = ("dualstar_assoc/tests/test_quality_replay.py", "dualstar_assoc/tests/test_quality_audit.py")


def _hashes(paths):
    return {name: sha256_file(ROOT / name) for name in paths}


def _parent_evidence(args):
    paths = {"coverage_registration": args.coverage_registration,
             "coverage_audit": args.coverage_run / "audit.json",
             "candidate_registration": args.candidate_registration,
             "candidate_audit": args.candidate_run / "audit.json"}
    bindings = {key: {"path": str(path), "sha256": sha256_file(path)} for key, path in paths.items()}
    coverage_reg, coverage, candidate_reg, candidates = (read_json(paths[key]) for key in paths)
    if (coverage_reg["status"] != "registered_before_execution" or coverage["status"] != "passed"
            or candidate_reg["status"] != "registered_before_execution" or candidates["status"] != "passed"
            or coverage_reg["output"] != str(args.coverage_run)
            or candidate_reg["output"] != str(args.candidate_run)
            or coverage["registration_sha256"] != bindings["coverage_registration"]["sha256"]
            or candidates["registration_sha256"] != bindings["candidate_registration"]["sha256"]
            or coverage_reg["candidate_registration_sha256"] != bindings["candidate_registration"]["sha256"]
            or coverage_reg["candidate_audit_sha256"] != bindings["candidate_audit"]["sha256"]
            or coverage["candidate_registration_sha256"] != bindings["candidate_registration"]["sha256"]
            or coverage_reg["candidate_run_id"] != args.candidate_run.name
            or set(coverage_reg["selected_inputs"]) != set(SCENES)
            or set(coverage["scenes"]) != set(SCENES)
            or set(candidates["results_sha256"]) != set(SCENES)
            or any(parent.get(key) is not False for parent in (coverage_reg, coverage, candidate_reg, candidates)
                   for key in FLAGS)):
        raise ValueError("Parent registrations, audits, paths or fixed scene set disagree")
    selected = {}
    for scene in SCENES:
        source = coverage_reg["selected_inputs"][scene]
        relative = Path(source["candidate_result_relative"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Candidate result must stay inside its frozen run")
        path = args.candidate_run / relative
        digest = sha256_file(path)
        candidate = read_json(path)
        public = Path(source["public_input"])
        summary = coverage["scenes"][scene]
        result_path = args.coverage_run / f"{scene}.json"
        ledger_name = Path(summary["frontier_ledger"])
        if ledger_name.is_absolute() or ".." in ledger_name.parts:
            raise ValueError("Coverage ledger must stay inside its frozen run")
        if (digest != source["candidate_result_sha256"] or digest != candidates["results_sha256"][scene]
                or candidate["candidate_sha256"] != candidate_reg["selected_candidates"][scene]["candidate_sha256"]
                or sha256_file(public) != source["input_sha256"]
                or candidate_reg["input_sha256"][scene] != source["input_sha256"]
                or candidate["input_sha256"] != source["input_sha256"]
                or summary["input_sha256"] != source["input_sha256"]
                or candidate["exact"]["input_sha256"] != source["input_sha256"]
                or sha256_file(result_path) != coverage["results_sha256"][scene]
                or read_json(result_path) != summary
                or sha256_file(args.coverage_run / ledger_name) != summary["frontier_ledger_sha256"]
                or candidate["exact"]["status"] != "passed"
                or candidate["exact"]["feasible_upper_bound_proved"] is not True
                or candidate["exact"]["mapping_columns"] != source["expected_incumbent_mapping_columns"]
                or candidate["incumbent_version"] != source["expected_incumbent_version"]
                or summary["candidate_exact_upper"] != candidate["exact"]["J_interval"]["upper"]
                or any(candidate["exact"].get(key) is not False for key in FLAGS)
                or any(summary.get(key) is not False for key in FLAGS)):
            raise ValueError(f"Frozen public input, candidate or coverage evidence differs: {scene}")
        selected[scene] = {"public_input": str(public), "input_sha256": source["input_sha256"],
                           "candidate_result": str(path), "candidate_result_sha256": digest,
                           "candidate_sha256": candidate["candidate_sha256"],
                           "incumbent_version": candidate["incumbent_version"],
                           "exact_pose": candidate["exact"]["pose_raw_binary64"],
                           "mapping_ids": candidate["exact"]["mapping_ids"],
                           "coverage_result": str(result_path),
                           "coverage_result_sha256": coverage["results_sha256"][scene],
                           "global_competition_lower_integer": summary["minimum_current_leaf_competition_lower_integer"],
                           "competition_gap_lower_exact": summary["competition_gap_lower_exact"]}
    return bindings, selected


def prepare_registration(args):
    if args.registration.exists() or args.output.exists():
        raise ValueError("Quality registration and output must be new")
    parents, selected = _parent_evidence(args)
    sources, tests = _hashes(SOURCE_PATHS), _hashes(TEST_PATHS)
    result = {"schema_version": "tca-quality-registration-v1", "status": "registered_before_execution",
              "registered_at": local_time(), "run_id": args.output.name,
              "purpose": "Independent five-DOF local rank and ray-depth condition enclosures for fixed candidates.",
              "scope": "Same four frozen public inputs; evaluator replay only, with all quality thresholds unset.",
              "source_files": sources, "source_hash": canonical_hash(sources), "test_source_files": tests,
              "configuration": deepcopy(CONFIGURATION), "parent_evidence": parents, "selected_inputs": selected,
              "output": str(args.output), "association_solver_runs": 0, "truth_read": False,
              "calibration_or_test_algorithm_runs": 0, **FLAGS}
    write_json(args.registration, result)
    return result


def _validate_registration(args, reg):
    parents, selected = _parent_evidence(args)
    sources, tests = _hashes(SOURCE_PATHS), _hashes(TEST_PATHS)
    if (reg.get("schema_version") != "tca-quality-registration-v1"
            or reg.get("status") != "registered_before_execution" or reg.get("output") != str(args.output)
            or reg.get("run_id") != args.output.name or reg.get("configuration") != CONFIGURATION
            or reg.get("source_files") != sources or reg.get("source_hash") != canonical_hash(sources)
            or reg.get("test_source_files") != tests or reg.get("parent_evidence") != parents
            or reg.get("selected_inputs") != selected or any(reg.get(key) is not False for key in FLAGS)):
        raise ValueError("Quality registration differs from frozen sources, inputs, candidates or configuration")
    return sources, tests


def run_audit(args):
    started = time.monotonic()
    registration_sha256 = sha256_file(args.registration)
    reg = read_json(args.registration)
    sources, tests = _validate_registration(args, reg)
    output = prepare_output(args.output)
    reports = {}
    try:
        for scene in SCENES:
            selected = reg["selected_inputs"][scene]
            candidate = read_json(Path(selected["candidate_result"]))
            pose = selected["exact_pose"]
            quality = replay_quality(Path(selected["public_input"]), selected["mapping_ids"],
                                     pose["q_bar"], pose["t_bar"],
                                     expected_input_sha256=selected["input_sha256"],
                                     thresholds=QualityThresholds(**CONFIGURATION["quality_thresholds"]),
                                     **{key: CONFIGURATION[key] for key in ("sqrt_bits", "retry_sqrt_bits", "v_floor")})
            if (quality["candidate_replay"] != candidate["exact"]
                    or quality["quality_policy"]["status"] != "QUALITY_THRESHOLDS_UNFROZEN"
                    or quality["calibrated_quality_gates_applied"] is not False
                    or any(quality.get(key) is not False for key in FLAGS)):
                raise ValueError(f"Quality replay changed its frozen candidate or overstates a decision: {scene}")
            report = {"scene_id": scene, "candidate_result_sha256": selected["candidate_result_sha256"],
                      "candidate_sha256": selected["candidate_sha256"],
                      "incumbent_version": selected["incumbent_version"],
                      "global_competition_lower_integer_reused_by_hash": selected["global_competition_lower_integer"],
                      "competition_gap_lower_exact_reused_by_hash": selected["competition_gap_lower_exact"],
                      "quality": quality, **FLAGS}
            write_json(output / f"{scene}.json", report)
            reports[scene] = report
        if sha256_file(args.registration) != registration_sha256:
            raise ValueError("Quality registration changed during replay")
        _validate_registration(args, reg)
        result = {"schema_version": "tca-quality-audit-v1", "status": "passed",
                  "recorded_at": local_time(), "registration_sha256": registration_sha256,
                  "source_files": sources, "source_hash": canonical_hash(sources), "test_source_files": tests,
                  "parent_evidence": reg["parent_evidence"], "configuration": reg["configuration"],
                  "scene_count": len(reports), "quality_replays": len(reports),
                  "candidate_replays": len(reports),
                  "ray_pair_replays": sum(len(row["quality"]["candidate_replay"]["depths"]) for row in reports.values()),
                  "rank_five_proved_count": sum(bool(row["quality"]["pose_spectrum"] and
                                                     row["quality"]["pose_spectrum"]["rank_five_proved"])
                                                 for row in reports.values()),
                  "candidate_replays_exactly_match_parent": True, "quality_thresholds_frozen": False,
                  "coverage_replayed_this_stage": False,
                  "results_sha256": {scene: sha256_file(output / f"{scene}.json") for scene in reports},
                  "elapsed_seconds": time.monotonic() - started, "association_solver_runs": 0,
                  "truth_read": False, "calibration_or_test_algorithm_runs": 0, **FLAGS}
        write_json(output / "audit.json", result)
        return result
    except Exception as exc:
        write_json(output / "audit.json", {"schema_version": "tca-quality-audit-v1", "status": "failed",
                   "registration_sha256": registration_sha256, "recorded_at": local_time(),
                   "error": {"type": type(exc).__name__, "message": str(exc)}, **FLAGS})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coverage-registration", type=Path, default=Path("reports/20261118_tca_exact_coverage_v1_registration.json"))
    parser.add_argument("--coverage-run", type=Path, default=Path("runs/20261118_tca_exact_coverage_v1"))
    parser.add_argument("--candidate-registration", type=Path, default=Path("reports/20261118_tca_exact_candidate_v2_registration.json"))
    parser.add_argument("--candidate-run", type=Path, default=Path("runs/20261118_tca_exact_candidate_v2"))
    parser.add_argument("--prepare-registration", action="store_true")
    args = parser.parse_args()
    result = prepare_registration(args) if args.prepare_registration else run_audit(args)
    print(f"{result['status']}: {args.registration if args.prepare_registration else args.output / 'audit.json'}", flush=True)


if __name__ == "__main__":
    main()
