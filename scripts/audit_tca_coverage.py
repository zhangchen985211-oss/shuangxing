#!/usr/bin/env python3
"""Registered public-only exercise of the TCA non-pruning coverage ledger."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.io.v3_reader import read_scene
from dualstar.runner import _solver_sources
from dualstar.search.assignment import lower_cost_float, quantize_lower_costs
from dualstar.search.b1 import combined_cost_lower
from dualstar.search.coverage import explore_numeric, verify_coverage
from dualstar.search.pose_charts import PoseCell
from dualstar.utils import canonical_hash, local_time, prepare_output, read_json, read_tasks, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--artificial", action="store_true")
    parser.add_argument("--first-node-limit", type=int, default=40)
    parser.add_argument("--final-node-limit", type=int, default=64)
    parser.add_argument("--max-seconds", type=float, default=60.)
    parser.add_argument("--min-halfwidth", type=float, default=.25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (not 24 <= args.first_node_limit < args.final_node_limit
            or args.first_node_limit % 2 or args.final_node_limit % 2):
        raise ValueError("Node limits must be even and satisfy 24 <= first < final")
    ids = read_tasks(Path(args.tasks))
    if args.manifest:
        with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
            design = {row["opaque_id"]: row for row in csv.DictReader(handle)}
        if any(scene not in design or design[scene]["split"] != "dev" for scene in ids):
            raise ValueError("Only registered development scenes may be audited")
    elif not args.artificial:
        raise ValueError("Supply a dev manifest or explicitly declare an artificial input")
    output = Path(args.output)
    if args.resume:
        if not output.is_dir():
            raise ValueError("Cannot resume without the audit output directory")
    else:
        output = prepare_output(output)
    sources = _solver_sources()
    source_hash = canonical_hash(sources)
    results = []
    started = time.monotonic()
    for scene in ids:
        batch = read_scene(Path(args.public_root)/"solver_input"/f"{scene}.jsonl", scene_id=scene)
        scene_output = output/scene
        first_path = scene_output/"first_call.json"
        first_ledger_path = scene_output/"cells_after_first_call.jsonl"
        if args.resume and first_path.is_file():
            first = read_json(first_path)
            if sha256_file(first_ledger_path) != first["cell_ledger_sha256"]:
                raise ValueError("Frozen first-call ledger changed before resume")
        else:
            first = explore_numeric(
                batch, scene_output, min_halfwidth=args.min_halfwidth,
                max_nodes=args.first_node_limit, max_seconds=args.max_seconds,
                task_sha256=sha256_file(Path(args.tasks)),
                resume=args.resume and (scene_output/"checkpoint.json").is_file(),
            )
            shutil.copy2(scene_output/"cells.jsonl", first_ledger_path)
            first["cell_ledger"] = str(first_ledger_path)
            first["cell_ledger_sha256"] = sha256_file(first_ledger_path)
            write_json(first_path, first)
        resumed = explore_numeric(
            batch, scene_output, min_halfwidth=args.min_halfwidth,
            max_nodes=args.final_node_limit, max_seconds=args.max_seconds,
            task_sha256=sha256_file(Path(args.tasks)), resume=True,
        )
        ledger = [json.loads(line) for line in Path(resumed["cell_ledger"]).read_text(encoding="utf-8").splitlines()]
        node_map = {node["cell_id"]: node for node in ledger}
        coverage = verify_coverage(node_map)
        # Fresh public input and endpoint-based lower reconstruction: no cached
        # solver edge matrix or fitted pose is accepted by the DP replay.
        replay_batch = read_scene(Path(args.public_root)/"solver_input"/f"{scene}.jsonl", scene_id=scene)
        replayed_nodes = 0
        for node in ledger:
            if node["bound_status"] == "not_evaluated":
                continue
            cell = PoseCell(node["rotation_chart"], node["translation_axis"], node["translation_sign"],
                            node["lower"], node["upper"])
            rebuilt = combined_cost_lower(replay_batch, cell)
            quantized = quantize_lower_costs(rebuilt.edge_lower)
            expected = assignment_dp(quantized)
            if (expected["integer_cost"] != node["lower_all_integer"]
                    or list(expected["mapping"]) != node["assignment_mapping"]
                    or lower_cost_float(expected["integer_cost"]) != node["lower_all_float"]):
                raise AssertionError("Fresh-input independent assignment replay disagrees with ledger")
            replayed_nodes += 1
        if (first["node_count"] != args.first_node_limit
                or first["frontier_count"] != (args.first_node_limit + 24)//2
                or resumed["frontier_count"] != (args.final_node_limit + 24)//2
                or resumed["source_hash"] != source_hash or resumed["semantic_hash"] != first["semantic_hash"]
                or resumed["node_count"] != args.final_node_limit
                or resumed["evaluated_nodes"] != args.final_node_limit
                or resumed["pruned_count"] != 0 or resumed["proven_count"] != 0
                or not coverage["coverage_tree_verified"] or resumed["interval_certified"]):
            raise AssertionError("Coverage/resume audit invariant failed")
        result = {
            "scene_id": scene,
            "input_hash": batch.input_hash,
            "first_call": {key: first[key] for key in (
                "state", "stop_reason", "node_count", "active_count", "coverage_tree_verified",
                "semantic_hash", "cell_ledger_sha256"
            )},
            "resumed_call": {key: resumed[key] for key in (
                "state", "stop_reason", "node_count", "evaluated_nodes", "unevaluated_nodes",
                "active_count", "unresolved_count", "split_count", "coverage_tree_verified",
                "semantic_hash", "source_hash", "cell_ledger", "cell_ledger_sha256",
                "checkpoint", "interval_certified"
            )},
            "coverage": coverage,
            "fresh_input_dp_replayed_nodes": replayed_nodes,
        }
        results.append(result)
        print(f"audited {scene}: nodes={resumed['node_count']}; frontier={coverage['frontier_count']}; resumed=true", flush=True)
    if sources != _solver_sources():
        raise ValueError("Solver source changed while audit was running")
    report = {
        "schema_version": "tca-coverage-numerical-audit-v1",
        "status": "passed",
        "recorded_at": local_time(),
        "truth_read": False,
        "first_node_limit": args.first_node_limit,
        "final_node_limit": args.final_node_limit,
        "min_halfwidth": args.min_halfwidth,
        "task_sha256": sha256_file(Path(args.tasks)),
        "source_hash": source_hash,
        "source_files": sources,
        "script_sha256": sha256_file(Path(__file__)),
        "assignment_verifier_sha256": sha256_file(Path(assignment_dp.__code__.co_filename)),
        "scene_count": len(results),
        "node_count_per_scene": args.final_node_limit,
        "first_frontier_count_per_scene": (args.first_node_limit + 24)//2,
        "final_frontier_count_per_scene": (args.final_node_limit + 24)//2,
        "resumed_from_checkpoint": True,
        "coverage_tree_verified": all(result["coverage"]["coverage_tree_verified"] for result in results),
        "fresh_input_dp_replayed_nodes": sum(result["fresh_input_dp_replayed_nodes"] for result in results),
        "pruned_count": 0,
        "proven_count": 0,
        "interval_certified": False,
        "precision_mode": "prototype_float64",
        "formal_bound_validity_established": False,
        "elapsed_s": time.monotonic()-started,
        "results": results,
        "scope": "Public-only non-pruning coverage and checkpoint-resume diagnostics. Numeric bounds only order cells; no confirmation or interval claim.",
    }
    write_json(output/"audit.json", report)
    print(json.dumps({key: report[key] for key in (
        "status", "scene_count", "node_count_per_scene", "coverage_tree_verified", "elapsed_s"
    )}, indent=2))


if __name__ == "__main__":
    main()
