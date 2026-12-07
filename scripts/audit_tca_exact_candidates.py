#!/usr/bin/env python3
"""Replay preregistered current route incumbents with exact candidate bounds."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from dualstar.evaluation.exact_candidate_replay import propose_quaternion, replay_candidate
from dualstar.utils import canonical_hash, local_time, prepare_output, read_json, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = (
    "scripts/audit_tca_exact_candidates.py",
    "dualstar_assoc/dualstar/evaluation/exact_candidate_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py",
    "dualstar_assoc/dualstar/evaluation/assignment_verifier.py",
    "dualstar_assoc/dualstar/utils.py",
)


def _sources():
    return {name: sha256_file(ROOT / name) for name in SOURCE_PATHS}


def select_incumbent(run_dir):
    summary = read_json(run_dir / "summary.json")
    candidates = read_json(run_dir / "candidates.json")
    incumbent = summary.get("incumbent")
    if incumbent is None:
        raise ValueError("Frozen route has no incumbent")
    matches = [row for row in candidates if row["attempt_id"] == incumbent["attempt_id"]]
    if len(matches) != 1:
        raise ValueError("Frozen incumbent attempt is missing or duplicated")
    candidate = matches[0]
    if (candidate["status"] != "feasible" or candidate["mapping_columns"] != incumbent["mapping_columns"]
            or candidate["upper_J"] != incumbent["upper_J"]
            or summary["pose"] != candidate["pose"]
            or summary["predicted_mapping"] != candidate["mapping_ids"]):
        raise ValueError("Frozen route summary/candidate incumbent mismatch")
    return summary, candidates, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route-run", type=Path, required=True)
    parser.add_argument("--route-registration", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--artificial-input", type=Path, required=True)
    parser.add_argument("--dev-public-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registration_sha256 = sha256_file(args.registration)
    route_registration_sha256 = sha256_file(args.route_registration)
    reg, route_reg = read_json(args.registration), read_json(args.route_registration)
    sources = _sources()
    if (reg["status"] != "registered_before_execution" or reg["run_id"] != args.output.name
            or reg["route_run_id"] != args.route_run.name or route_reg["run_id"] != args.route_run.name):
        raise ValueError("Run identity differs from the pre-execution registration")
    if sha256_file(args.route_registration) != reg["route_registration_sha256"]:
        raise ValueError("Route registration hash changed")
    if (sources != reg["source_files"] or canonical_hash(sources) != reg["source_hash"]
            or route_reg["source_hash"] != reg["route_source_hash"]):
        raise ValueError("Exact replay source or route source differs from registration")
    cases = [("artificial_permuted", args.artificial_input,
              args.route_run / "artificial/artificial_permuted")]
    cases += [(scene, args.dev_public_root / f"{scene}.jsonl", args.route_run / "dev" / scene)
              for scene in route_reg["dev_scene_ids"]]
    if set(reg["selected_candidates"]) != {scene for scene, _, _ in cases}:
        raise ValueError("Registration must cover exactly the fixed route inputs")
    output = prepare_output(args.output)
    started = time.monotonic()
    results = []
    try:
        for scene, public_path, run_dir in cases:
            selected = reg["selected_candidates"][scene]
            for filename, digest in selected["artifact_sha256"].items():
                if sha256_file(run_dir / filename) != digest:
                    raise ValueError(f"Frozen route artifact changed: {scene}/{filename}")
            summary, candidates, candidate = select_incumbent(run_dir)
            checkpoint = read_json(run_dir / "checkpoint.json")
            state, semantic = checkpoint["state"], checkpoint["semantic"]
            expected_input = route_reg["input_sha256"][scene]
            if (canonical_hash(state) != checkpoint["state_hash"]
                    or canonical_hash(semantic) != checkpoint["semantic_hash"]
                    or canonical_hash(checkpoint["source_files"]) != reg["route_source_hash"]
                    or semantic["source_hash"] != reg["route_source_hash"]
                    or semantic["input_hash"] != expected_input or summary["input_hash"] != expected_input
                    or state["incumbent"] != summary["incumbent"]
                    or state["incumbent_version"] != summary["incumbent_version"]
                    or state["candidates"] != candidates):
                raise ValueError("Frozen checkpoint/summary/candidate content mismatch")
            for name in ("summary.json", "candidates.json", "cells.jsonl"):
                if state["published_artifacts"][name] != sha256_file(run_dir / name):
                    raise ValueError(f"Published route artifact mismatch: {scene}/{name}")
            if (selected["candidate_sha256"] != canonical_hash(candidate)
                    or selected["attempt_id"] != candidate["attempt_id"]
                    or selected["incumbent_version"] != summary["incumbent_version"]
                    or selected["q_bar"] != propose_quaternion(candidate["pose"]["R"])
                    or selected["t_bar"] != candidate["pose"]["t"]
                    or semantic["config"]["v_floor"] != reg["configuration"]["v_floor"]):
                raise ValueError("Selected candidate proposal differs from registration or route semantics")
            print(f"exact_candidate_start {scene}", flush=True)
            scene_started = time.monotonic()
            replay = replay_candidate(
                public_path, candidate["mapping_ids"], selected["q_bar"], selected["t_bar"],
                expected_input_sha256=expected_input, **reg["configuration"])
            if replay["mapping_columns"] != candidate["mapping_columns"]:
                raise ValueError("Explicit IDs do not reproduce frozen mapping columns")
            if (replay["status"] != "passed" or not replay["feasible_upper_bound_proved"]
                    or replay["interval_certified"] or replay["confirmed_match"]):
                raise ValueError(f"Exact incumbent objective/depth replay did not pass: {replay['status']}")
            numeric = float(candidate["upper_J"])
            safe_upper = replay["J_interval"]["float_upper"]
            result = {
                "scene_id": scene, "attempt_id": candidate["attempt_id"],
                "incumbent_version": summary["incumbent_version"],
                "candidate_sha256": canonical_hash(candidate), "input_sha256": expected_input,
                "route_numeric_J": numeric, "exact": replay,
                "safe_upper_minus_route_numeric_diagnostic": None if safe_upper is None else safe_upper - numeric,
                "comparison_scope": "Different exact normalized proposal; numeric J is diagnostic and never the certified upper bound.",
                "elapsed_seconds": time.monotonic() - scene_started,
            }
            write_json(output / f"{scene}.json", result)
            results.append(result)
            print(f"exact_candidate_passed {scene} safe_upper={safe_upper}", flush=True)
        if (sources != _sources() or sha256_file(args.registration) != registration_sha256
                or sha256_file(args.route_registration) != route_registration_sha256):
            raise ValueError("Registered sources or registration changed during exact candidate audit")
        report = {
            "schema_version": "tca-exact-candidate-audit-v1", "status": "passed", "recorded_at": local_time(),
            "registration_sha256": sha256_file(args.registration),
            "route_registration_sha256": sha256_file(args.route_registration),
            "source_hash": reg["source_hash"], "source_files": sources,
            "route_source_hash": reg["route_source_hash"], "configuration": reg["configuration"],
            "scene_count": len(results), "candidate_replays": len(results),
            "ray_pair_replays": sum(row["exact"]["n"]*row["exact"]["k"] for row in results),
            "all_input_hashes_matched": True, "truth_read": False,
            "association_solver_runs": 0, "calibration_or_test_algorithm_runs": 0,
            "interval_certified": False, "coverage_closed": False,
            "confirmed_match": False, "pruning": False,
            "scope": "Exact upper bounds and LS positive depths for four fixed normalized proposals; no full-cover/global identity certificate or calibrated quality gates.",
            "elapsed_seconds": time.monotonic() - started,
            "results_sha256": {row["scene_id"]: sha256_file(output / f"{row['scene_id']}.json") for row in results},
        }
        write_json(output / "audit.json", report)
        print(f"exact_candidate_audit_passed scenes={len(results)} seconds={report['elapsed_seconds']}", flush=True)
    except BaseException as exc:
        write_json(output / "failure.json", {
            "status": "failed", "recorded_at": local_time(), "error_type": type(exc).__name__,
            "error": str(exc), "completed_scenes": [row["scene_id"] for row in results],
            "interval_certified": False, "confirmed_match": False,
        })
        raise


if __name__ == "__main__":
    main()
