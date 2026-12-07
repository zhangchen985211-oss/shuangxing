#!/usr/bin/env python3
"""Independently replay one positive-competing-bound route cell per input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from dualstar.evaluation.exact_bound_replay import replay_cell_lower_bound
from dualstar.utils import canonical_hash, local_time, prepare_output, sha256_file, write_json


def _jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _choose_cell(run_dir: Path, summary: dict) -> dict:
    active = [cell for cell in _jsonl(run_dir / "cells.jsonl")
              if cell.get("status") == "active"
              and cell.get("competition_incumbent_version") == summary["incumbent_version"]
              and cell.get("lower_comp_integer", 0) > 0]
    if not active:
        raise ValueError(f"No positive active competing cell in {run_dir}")
    return min(active, key=lambda cell: (-cell["lower_comp_integer"], cell["cell_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route-run", type=Path, required=True)
    parser.add_argument("--route-registration", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--artificial-input", type=Path, required=True)
    parser.add_argument("--dev-public-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sqrt-bits", type=int, default=192)
    args = parser.parse_args()

    route_registration = json.loads(args.route_registration.read_text(encoding="utf-8"))
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    route_meta = json.loads((args.route_run / "artificial/run_meta.json").read_text(encoding="utf-8"))
    if registration.get("status") != "registered_before_execution":
        raise ValueError("Exact cell audit must have a pre-execution registration")
    if route_registration["run_id"] != args.route_run.name:
        raise ValueError("Route run directory does not match its registration")
    if registration["route_registration_sha256"] != sha256_file(args.route_registration):
        raise ValueError("Route registration hash differs from the exact audit registration")
    if registration["route_source_hash"] != route_meta["source_hash"]:
        raise ValueError("Route source hash differs from the registered source")
    if registration["evaluator_source_sha256"] != sha256_file(
            Path(__file__).resolve().parents[1]
            / "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py"):
        raise ValueError("Exact evaluator source differs from its registration")
    if registration["audit_script_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("Audit script differs from its registration")
    if args.sqrt_bits != registration["configuration"]["sqrt_bits"] or args.sqrt_bits < 64:
        raise ValueError("sqrt_bits differs from the registered exact configuration")

    output = prepare_output(args.output)
    cases = [("artificial_permuted", args.artificial_input,
              args.route_run / "artificial/artificial_permuted")]
    cases.extend((scene_id, args.dev_public_root / f"{scene_id}.jsonl",
                  args.route_run / f"dev/{scene_id}")
                 for scene_id in route_registration["dev_scene_ids"])
    if set(registration["selected_cells"]) != {scene for scene, _, _ in cases}:
        raise ValueError("Exact registration does not cover exactly the selected route inputs")
    started = time.monotonic()
    results = []
    try:
        for scene_id, public_path, run_dir in cases:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            expected_input = route_registration["input_sha256"][scene_id]
            if summary["input_hash"] != expected_input:
                raise ValueError(f"Frozen route summary input differs for {scene_id}")
            cell = _choose_cell(run_dir, summary)
            expected_cell = registration["selected_cells"][scene_id]
            for filename, digest in expected_cell["artifact_sha256"].items():
                if sha256_file(run_dir / filename) != digest:
                    raise ValueError(f"Frozen route artifact changed: {scene_id}/{filename}")
            checkpoint = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))
            if (checkpoint["state_hash"] != canonical_hash(checkpoint["state"])
                    or checkpoint["semantic_hash"] != canonical_hash(checkpoint["semantic"])
                    or canonical_hash(checkpoint["source_files"]) != registration["route_source_hash"]
                    or checkpoint["semantic"]["input_hash"] != expected_input):
                raise ValueError(f"Frozen route checkpoint identity/content mismatch: {scene_id}")
            for filename in ("summary.json", "cells.jsonl", "candidates.json"):
                if checkpoint["state"]["published_artifacts"][filename] != sha256_file(run_dir / filename):
                    raise ValueError(f"Frozen published artifact mismatch: {scene_id}/{filename}")
            if (checkpoint["state"]["nodes"].get(cell["cell_id"]) != cell
                    or checkpoint["state"]["incumbent"] != summary["incumbent"]):
                raise ValueError(f"Frozen route cell/incumbent differs from checkpoint: {scene_id}")
            if (cell["cell_id"] != expected_cell["cell_id"]
                    or canonical_hash(cell) != expected_cell["cell_sha256"]
                    or cell["lower_comp_integer"] != expected_cell["route_numeric_lower_comp_integer"]):
                raise ValueError(f"Selected cell differs from its pre-execution registration: {scene_id}")
            if cell["competing_mapping"] == summary["incumbent"]["mapping_columns"]:
                raise ValueError("Frozen competing assignment equals the incumbent")
            print(json.dumps({"stage": "replay_start", "scene_id": scene_id,
                              "cell_id": cell["cell_id"], "nodes": summary["node_count"]}), flush=True)
            audit_started = time.monotonic()
            replay = replay_cell_lower_bound(
                public_path, cell,
                incumbent=summary["incumbent"]["mapping_columns"],
                scale_bits=registration["configuration"]["scale_bits"],
                v_floor=registration["configuration"]["v_floor_binary64"],
                sqrt_bits=args.sqrt_bits,
                expected_input_sha256=expected_input,
            )
            if not replay["ordinary"]["feasible"] or not replay["competition"]["feasible"]:
                raise AssertionError("Exact cell assignment replay is unexpectedly infeasible")
            if replay["competition"]["mapping"] == tuple(summary["incumbent"]["mapping_columns"]):
                raise AssertionError("Exact DP returned the excluded incumbent")
            if replay["interval_certified"] or replay["confirmed_match"] or replay["coverage_closed"]:
                raise AssertionError("Single-cell replay overstated its result")
            result = {
                "scene_id": scene_id, "input_sha256": expected_input,
                "cell_id": cell["cell_id"], "cell_sha256": canonical_hash(cell),
                "route_numeric_lower_comp_integer": cell["lower_comp_integer"],
                "route_numeric_lower_comp_mapping": cell["competing_mapping"],
                "exact": replay,
                "elapsed_seconds": time.monotonic() - audit_started,
            }
            results.append(result)
            write_json(output / f"{scene_id}.json", result)
            print(json.dumps({"stage": "replay_complete", "scene_id": scene_id,
                              "cell_id": cell["cell_id"],
                              "exact_lower_comp_integer": replay["competition"]["integer_cost"],
                              "exact_positive": replay["competition"]["integer_cost"] > 0,
                              "elapsed_s": result["elapsed_seconds"]}), flush=True)

        report = {
            "schema_version": "tca-exact-cell-replay-audit-v1",
            "status": "passed",
            "recorded_at": local_time(),
            "route_run": str(args.route_run),
            "registration_sha256": sha256_file(args.registration),
            "route_registration_sha256": sha256_file(args.route_registration),
            "route_source_hash": route_registration["source_hash"],
            "audit_script_sha256": sha256_file(Path(__file__)),
            "evaluator_source_sha256": sha256_file(
                Path(__file__).resolve().parents[1]
                / "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py"),
            "configuration": registration["configuration"],
            "scene_count": len(results),
            "exact_positive_competing_cells": sum(
                item["exact"]["competition"]["integer_cost"] > 0 for item in results),
            "all_inputs_hash_matched": True,
            "all_assignments_independently_dp_replayed": True,
            "truth_read": False,
            "calibration_or_test_algorithm_runs": 0,
            "coverage_closed": False,
            "interval_certified": False,
            "confirmed_match": False,
            "elapsed_seconds": time.monotonic() - started,
            "scope": "One exact-rational local B0/B1 cell replay per input; no global coverage, upper-bound proof, pruning, confirmation, or identity claim.",
            "results_sha256": {item["scene_id"]: sha256_file(output / f"{item['scene_id']}.json")
                               for item in results},
        }
        write_json(output / "audit.json", report)
        print(json.dumps({"stage": "audit_complete", "status": report["status"],
                          "scene_count": len(results), "elapsed_s": report["elapsed_seconds"]}), flush=True)
    except BaseException as exc:
        write_json(output / "failure.json", {
            "recorded_at": local_time(), "status": "failed",
            "error_type": type(exc).__name__, "error": str(exc),
            "completed_scenes": [item["scene_id"] for item in results],
            "interval_certified": False, "confirmed_match": False,
        })
        raise


if __name__ == "__main__":
    main()
