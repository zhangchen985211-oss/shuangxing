#!/usr/bin/env python3
"""Run and independently audit the persistent non-pruning TCA search."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shutil
import time
from pathlib import Path

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.io.v3_reader import read_scene
from dualstar.runner import _solver_sources
from dualstar.search.b1 import combined_cost_lower
from dualstar.search.coverage import _cell_from_node, verify_coverage
from dualstar.search.pose_charts import PoseCell
from dualstar.search.session import NumericSearchConfig, SCHEMA, search_numeric, verify_session_state
from dualstar.utils import canonical_hash, local_time, prepare_output, read_tasks, sha256_file, write_json
from dualstar.verification import verify_candidate
from dualstar.search.assignment import quantize_lower_costs


def _assert_assignment(cell: dict, batch, incumbent, scale_bits: int, v_floor: float) -> None:
    pose_cell = _cell_from_node(cell)
    costs = quantize_lower_costs(
        combined_cost_lower(batch, pose_cell, v_floor=v_floor).edge_lower, scale_bits=scale_bits)
    ordinary = assignment_dp(costs)
    if (ordinary["integer_cost"] != cell["lower_all_integer"]
            or list(ordinary["mapping"]) != cell["assignment_mapping"]):
        raise AssertionError(f"Ordinary assignment mismatch in {cell['cell_id']}")
    if incumbent is None:
        if cell["competition_incumbent_version"] is not None:
            raise AssertionError("Incumbent-free tree contains a competition value")
        return
    competition = assignment_dp(costs, exclude_mapping=incumbent["mapping_columns"])
    if (not competition["feasible"]
            or competition["integer_cost"] != cell["lower_comp_integer"]
            or list(competition["mapping"]) != cell["competing_mapping"]):
        raise AssertionError(f"Competition assignment mismatch in {cell['cell_id']}")
    expected_forbidden = []
    for row, column in enumerate(incumbent["mapping_columns"]):
        result = assignment_dp(costs, forbidden=((row, column),))
        stored = cell["forbidden_assignments"][row]
        if (not result["feasible"] or stored["dual_verified"] is not True
                or list(result["mapping"]) != stored["mapping"]
                or result["integer_cost"] != stored["integer_cost"]):
            raise AssertionError(f"Banned-edge assignment replay mismatch in {cell['cell_id']}")


def _audit_epoch(epoch_path: Path, batch, scale_bits: int, v_floor: float) -> dict:
    epoch = json.loads(epoch_path.read_text(encoding="utf-8"))
    nodes = epoch["nodes"]
    coverage = verify_coverage(nodes)
    incumbent = epoch["incumbent"]
    expected_version = epoch["incumbent_version"]
    replayed = 0
    for node in nodes.values():
        if node["incumbent_version"] != expected_version:
            raise AssertionError("Archived node version differs from its coverage epoch")
        if node["bound_status"] == "numerical_bound_only":
            _assert_assignment(node, batch, incumbent, scale_bits, v_floor)
            replayed += 1
    if epoch["coverage"]["node_count"] != coverage["node_count"]:
        raise AssertionError("Archived coverage summary mismatch")
    return {"file": str(epoch_path), "incumbent_version": expected_version,
            "node_count": coverage["node_count"], "frontier_count": coverage["frontier_count"],
            "replayed_nodes": replayed, "coverage_tree_verified": True}


def _audit_scene(scene_id, *, args, config, task_sha256, run_dir):
    public_path = Path(args.public_root)/"solver_input"/f"{scene_id}.jsonl"
    batch = read_scene(public_path, scene_id=scene_id,
                       normalization_tolerance=config.normalization_tolerance)
    first = search_numeric(public_path, run_dir, config=config, task_sha256=task_sha256,
                           stop_after_steps=args.first_steps)
    shutil.copy2(run_dir/"cells.jsonl", run_dir/"first_cells.jsonl")
    shutil.copy2(run_dir/"summary.json", run_dir/"first_summary.json")
    final = search_numeric(public_path, run_dir, config=config, task_sha256=task_sha256,
                           resume=True, stop_after_steps=args.final_steps)
    shutil.copy2(run_dir/"cells.jsonl", run_dir/"final_cells.jsonl")
    shutil.copy2(run_dir/"candidates.json", run_dir/"final_candidates.json")

    checkpoint = json.loads((run_dir/"checkpoint.json").read_text(encoding="utf-8"))
    state = checkpoint["state"]
    if checkpoint["state_hash"] != canonical_hash(state):
        raise AssertionError("Final checkpoint state hash mismatch")
    if checkpoint["semantic_hash"] != canonical_hash(checkpoint["semantic"]):
        raise AssertionError("Session semantic hash mismatch")
    if checkpoint["source_files"] != _solver_sources():
        raise AssertionError("Checkpoint source manifest differs from the audited workspace")
    coverage = verify_session_state(state, config)
    ledger = {row["cell_id"]: row for row in map(json.loads, (run_dir/"final_cells.jsonl").read_text().splitlines())}
    if ledger != state["nodes"] or len(ledger) != coverage["node_count"]:
        raise AssertionError("Published cell ledger differs from checkpoint state")
    candidate_ledger = json.loads((run_dir/"final_candidates.json").read_text(encoding="utf-8"))
    if candidate_ledger != state["candidates"]:
        raise AssertionError("Published candidate ledger differs from checkpoint state")
    published = json.loads((run_dir/"summary.json").read_text(encoding="utf-8"))
    for filename in ("cells.jsonl", "candidates.json", "summary.json"):
        if state["published_artifacts"].get(filename) != sha256_file(run_dir/filename):
            raise AssertionError("Published artifact hash differs from the final checkpoint")
    if (published["cell_ledger_sha256"] != sha256_file(run_dir/"cells.jsonl")
            or published["candidate_ledger_sha256"] != sha256_file(run_dir/"candidates.json")
            or published["incumbent_version"] != state["incumbent_version"]):
        raise AssertionError("Published summary differs from final ledgers/checkpoint")

    replayed_current = 0
    for node in ledger.values():
        if node["bound_status"] == "numerical_bound_only":
            _assert_assignment(node, batch, state["incumbent"], config.scale_bits, config.v_floor)
            replayed_current += 1
    archived = []
    for record in state["archives"]:
        epoch_path = run_dir/record["file"]
        if sha256_file(epoch_path) != record["sha256"]:
            raise AssertionError("Archived incumbent epoch hash mismatch")
        archived.append(_audit_epoch(epoch_path, batch, config.scale_bits, config.v_floor))

    replayed_candidates = 0
    for candidate in state["candidates"]:
        if candidate["status"] != "feasible":
            continue
        replay = verify_candidate(public_path, {
            "input_hash": batch.input_hash,
            "predicted_mapping": candidate["mapping_ids"],
            "pose": candidate["pose"], "J": candidate["J"],
        }, v_floor=config.v_floor, normalization_tolerance=config.normalization_tolerance)
        if (candidate["fresh_input_replay"].get("status") != "passed"
                or not math.isclose(replay["J"], candidate["upper_J"], rel_tol=1e-7, abs_tol=1e-7)):
            raise AssertionError("Candidate replay differs from saved upper bound")
        replayed_candidates += 1
    if sha256_file(public_path) != batch.input_hash:
        raise AssertionError("Public input changed during independent audit")
    if final["pruned_count"] or final["proven_count"] or final["confirmed_match"] or final["interval_certified"]:
        raise AssertionError("Numeric-only diagnostic overstated its result")
    if final["node_count"] != coverage["node_count"] or first["scene_id"] != scene_id:
        raise AssertionError("First/final call or coverage metadata mismatch")
    return {
        "scene_id": scene_id, "input_sha256": batch.input_hash,
        "first_call": {key: first[key] for key in ("stop_reason", "node_count", "frontier_count",
                                                       "incumbent_version", "candidate_fits")},
        "final_call": {key: final[key] for key in (
            "stop_reason", "node_count", "frontier_count", "split_count", "incumbent_version",
            "candidate_fits", "feasible_upper_bounds", "frontier_evaluated_count",
            "frontier_evaluated_fraction", "frontier_evaluated_chart_volume_fraction",
            "minimum_competing_lower_numerical_only", "positive_competing_frontier_cells",
            "elapsed_seconds_cumulative", "elapsed_seconds_this_call", "timing_seconds_cumulative",
            "peak_rss_mib", "competition_frontier_complete", "pruned_count", "proven_count",
            "interval_certified", "confirmed_match")},
        "replay": {"current_tree_nodes": replayed_current, "archived_epochs": archived,
                   "candidate_upper_bounds": replayed_candidates},
        "artifacts": {"checkpoint_sha256": sha256_file(run_dir/"checkpoint.json"),
                      "cell_ledger_sha256": sha256_file(run_dir/"final_cells.jsonl"),
                      "candidate_ledger_sha256": sha256_file(run_dir/"final_candidates.json")},
        "coverage": coverage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--artificial", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=45.)
    parser.add_argument("--max-nodes", type=int, default=48)
    parser.add_argument("--max-mappings", type=int, default=16)
    parser.add_argument("--initial-mappings", type=int, default=4)
    parser.add_argument("--first-steps", type=int, default=2)
    parser.add_argument("--final-steps", type=int, default=256)
    args = parser.parse_args()
    scene_ids = read_tasks(Path(args.tasks))
    if args.manifest:
        with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
            manifest = {row["opaque_id"]: row for row in csv.DictReader(handle)}
        if any(scene not in manifest or manifest[scene]["split"] != "dev" for scene in scene_ids):
            raise ValueError("Only preselected dev scenes may be audited")
    elif not args.artificial:
        raise ValueError("Supply a dev manifest or explicitly declare an artificial input")
    if args.max_mappings > 64 or args.initial_mappings > 8 or args.first_steps < 0 or args.final_steps < 1:
        raise ValueError("Search bounds exceed the registered mapping-generator limits")
    output = prepare_output(Path(args.output))
    task_hash = sha256_file(Path(args.tasks))
    manifest_hash = sha256_file(Path(args.manifest)) if args.manifest else None
    config = NumericSearchConfig(
        max_seconds=args.max_seconds, max_nodes=args.max_nodes,
        max_new_mapping_refines=args.max_mappings, initial_mapping_limit=args.initial_mappings,
        initial_budget_fraction=.20, refine_depth_stride=5, seed=20261118,
        five_point_subsets=1, max_nfev=200,
    )
    config.validate()
    started = time.monotonic()
    run_meta = {
        "schema_version": "tca-persistent-session-audit-v1", "status": "running",
        "registered_at": local_time(), "purpose": "Persistent candidate and competition diagnostic before interval arithmetic",
        "scope": "One artificial public fixture and the same three preselected dev parents. No truth, calibration, or test access.",
        "task_sha256": task_hash, "manifest_sha256": manifest_hash,
        "input_hashes": {scene: sha256_file(Path(args.public_root)/"solver_input"/f"{scene}.jsonl")
                         for scene in scene_ids},
        "source_hash": canonical_hash(_solver_sources()),
        "arguments": vars(args), "arguments_hash": canonical_hash(vars(args)),
        "configuration": config.__dict__, "configuration_hash": canonical_hash(config.__dict__),
        "python": platform.python_version(), "truth_read": False,
        "precision_mode": "prototype_float64", "bound_status": "numerical_bound_only",
        "pruning": False, "confirmation_policy": "candidate_only",
    }
    write_json(output/"run_meta.json", run_meta)
    results = []
    try:
        for scene_id in scene_ids:
            print(f"starting {scene_id}", flush=True)
            result = _audit_scene(scene_id, args=args, config=config, task_sha256=task_hash,
                                  run_dir=output/scene_id)
            expected = run_meta["input_hashes"][scene_id]
            if result["input_sha256"] != expected:
                raise AssertionError("Input differed from preregistered initial hash")
            results.append(result)
            write_json(output/"scene_results.json", results)
            print(json.dumps({"scene_id": scene_id, "nodes": result["final_call"]["node_count"],
                              "frontier": result["final_call"]["frontier_count"],
                              "incumbent_version": result["final_call"]["incumbent_version"],
                              "candidates": result["final_call"]["candidate_fits"],
                              "elapsed_s": result["final_call"]["elapsed_seconds_cumulative"]}, ensure_ascii=False), flush=True)
        report = {
            "schema_version": "tca-persistent-session-audit-v1", "status": "passed",
            "recorded_at": local_time(), "source_hash": run_meta["source_hash"],
            "task_sha256": task_hash, "manifest_sha256": manifest_hash,
            "scene_count": len(results), "results": results,
            "all_coverage_trees_verified": all(row["coverage"]["coverage_tree_verified"] for row in results),
            "fresh_input_assignment_replays": sum(row["replay"]["current_tree_nodes"] +
                sum(epoch["replayed_nodes"] for epoch in row["replay"]["archived_epochs"])
                for row in results),
            "fresh_input_candidate_replays": sum(row["replay"]["candidate_upper_bounds"] for row in results),
            "truth_read": False, "calibration_or_test_algorithm_runs": 0,
            "pruned_count": 0, "proven_count": 0,
            "interval_certified": False, "formal_bound_validity_established": False,
            "confirmed_match": False, "precision_mode": "prototype_float64",
            "elapsed_s": time.monotonic()-started,
            "conclusion_scope": "Queue persistence, version invalidation, candidate upper bounds and numeric competition profiling only; not correctness of interval bounds, global optimality, identity accuracy or operational readiness.",
        }
        write_json(output/"audit.json", report)
        write_json(output/"run_meta.json", {**run_meta, "status": "completed",
                                              "audit_sha256": sha256_file(output/"audit.json")})
        print(json.dumps({"status": report["status"], "scene_count": report["scene_count"],
                          "assignment_replays": report["fresh_input_assignment_replays"],
                          "candidate_replays": report["fresh_input_candidate_replays"],
                          "elapsed_s": report["elapsed_s"]}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write_json(output/"audit_failure.json", {
            "recorded_at": local_time(), "status": "failed", "error_type": type(exc).__name__,
            "error": str(exc), "completed_scene_ids": [row["scene_id"] for row in results],
            "truth_read": False,
        })
        write_json(output/"run_meta.json", {**run_meta, "status": "failed",
                                              "failure_sha256": sha256_file(output/"audit_failure.json")})
        raise


if __name__ == "__main__":
    main()
