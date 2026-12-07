#!/usr/bin/env python3
"""Public-only center-proposal, feasible-upper-bound and competition diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import importlib.metadata
import platform

import numpy as np

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.io.v3_reader import read_scene
from dualstar.runner import _solver_sources
from dualstar.search.assignment import lower_cost_float, quantize_lower_costs
from dualstar.search.candidates import (
    competition_lower_bound,
    fit_center_mapping,
    propose_center_mapping,
    propose_center_mappings,
)
from dualstar.search.coverage import _cell_from_node, explore_numeric, verify_coverage
from dualstar.utils import (
    canonical_hash,
    local_time,
    prepare_output,
    read_tasks,
    sha256_file,
    write_json,
)
from dualstar.verification import verify_candidate


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _write_json(path, value) -> None:
    write_json(path, _json_safe(value))


def _mapping_ids(batch, mapping: tuple[int, ...]) -> list[list[int]]:
    return [[int(a_id), int(batch.tracklet_ids_b[j])]
            for a_id, j in zip(batch.tracklet_ids_a, mapping)]


def _fit_record(batch, cell, mapping, proposal_cost, *, args, deadline):
    feasible, any_pose, fit_diagnostics = fit_center_mapping(
        batch,
        cell,
        mapping,
        seed=args.seed,
        five_point_subsets=args.five_point_subsets,
        max_nfev=args.max_nfev,
        ftol=args.ftol,
        xtol=args.xtol,
        gtol=args.gtol,
        v_floor=args.v_floor,
        deadline=deadline,
    )
    record = {
        "mapping_columns": list(mapping),
        "mapping_ids": _mapping_ids(batch, mapping),
        "center_J": float(proposal_cost),
        "fit_complete": fit_diagnostics["completed"],
        "fit_diagnostics": fit_diagnostics,
        "feasible_upper_bound": False,
        "fresh_input_replay": None,
    }
    candidate = feasible if feasible is not None else any_pose
    if candidate is None or candidate.objective is None:
        record["candidate_status"] = "no_pose"
        return record, None
    record["candidate_status"] = "feasible" if candidate.feasible else "infeasible_pose"
    if not math.isfinite(candidate.objective.J):
        record["candidate_status"] = "nonfinite_objective"
        return record, None
    record["J"] = float(candidate.objective.J)
    record["q"] = candidate.objective.q
    record["pose"] = {"R": candidate.rotation.tolist(), "t": candidate.translation.tolist()}
    record["pose_source"] = candidate.source
    if not candidate.feasible:
        return record, None

    replay_input = Path(args.public_root) / "solver_input" / f"{batch.scene_id}.jsonl"
    if sha256_file(replay_input) != batch.input_hash:
        raise ValueError("Public input changed before candidate replay")
    replay_result = {
        "input_hash": batch.input_hash,
        "predicted_mapping": record["mapping_ids"],
        "pose": record["pose"],
        "J": record["J"],
    }
    try:
        replay = verify_candidate(
            replay_input,
            replay_result,
            v_floor=args.v_floor,
            normalization_tolerance=args.normalization_tolerance,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        if sha256_file(replay_input) != batch.input_hash:
            raise ValueError("Public input changed during candidate replay") from exc
        record["candidate_status"] = "replay_failed"
        record["fresh_input_replay"] = {"status": "failed", "message": str(exc)}
        return record, None
    if sha256_file(replay_input) != batch.input_hash:
        raise ValueError("Public input changed during candidate replay")
    record["fresh_input_replay"] = replay
    record["feasible_upper_bound"] = replay["status"] == "passed"
    if record["feasible_upper_bound"]:
        upper_bound = {
            "mapping_columns": list(mapping),
            "mapping_ids": record["mapping_ids"],
            "J": record["J"],
            "q": record["q"],
            "pose": record["pose"],
            "pose_source": candidate.source,
            "fit_complete": fit_diagnostics["completed"],
            "fresh_input_replay": replay,
            "state": "candidate_match",
            "confirmation_policy": "candidate_only",
        }
        return record, upper_bound
    return record, None


def _audit_scene(scene_id: str, *, args, task_sha256: str) -> dict:
    public_dir = (Path(args.public_root).resolve() / "solver_input").resolve()
    scene_path = (public_dir / f"{scene_id}.jsonl").resolve()
    if scene_path.parent != public_dir or not scene_path.is_file():
        raise ValueError(f"Missing or unsafe public input for scene {scene_id}")
    input_sha256 = sha256_file(scene_path)
    batch = read_scene(scene_path, scene_id=scene_id, normalization_tolerance=args.normalization_tolerance)
    if batch.input_hash != input_sha256:
        raise ValueError("Public input changed while parsing the initial scene")
    if batch.core_reasons():
        raise ValueError(f"Unsupported core input {scene_id}: {batch.core_reasons()}")
    scene_output = Path(args.output) / scene_id
    coverage = explore_numeric(
        batch,
        scene_output / "coverage",
        min_halfwidth=args.min_halfwidth,
        max_nodes=args.max_nodes,
        max_seconds=args.coverage_seconds,
        v_floor=args.v_floor,
        scale_bits=args.scale_bits,
        task_sha256=task_sha256,
    )
    nodes = {
        row["cell_id"]: row
        for row in map(json.loads, Path(coverage["cell_ledger"]).read_text(encoding="utf-8").splitlines())
    }
    tree_check = verify_coverage(nodes)
    proposal_started = time.monotonic()
    proposal_by_mapping = {}
    for cell_id in tree_check["coverage_frontier_ids"]:
        node = nodes[cell_id]
        if node["bound_status"] != "numerical_bound_only":
            continue
        cell = _cell_from_node(node)
        proposal = propose_center_mapping(batch, cell, v_floor=args.v_floor)
        key = proposal.mapping
        row = {
            "cell_id": cell_id,
            "mapping_columns": list(key),
            "mapping_ids": _mapping_ids(batch, key),
            "center_J": proposal.cost,
            "pose": "chart_cell_center",
        }
        old = proposal_by_mapping.get(key)
        if old is None or (proposal.cost, cell_id) < (old["center_J"], old["cell_id"]):
            proposal_by_mapping[key] = {**row, "_cell": cell}

    ordered_proposals = sorted(
        proposal_by_mapping.values(),
        key=lambda item: (item["center_J"], tuple(item["mapping_columns"]), item["cell_id"]),
    )
    center_proposal_elapsed = time.monotonic() - proposal_started
    candidate_started = time.monotonic()
    candidate_deadline = candidate_started + args.candidate_seconds
    fit_records = []
    upper_bounds = []
    fitted_mappings = set()
    center_competitors = []
    competition_records = []
    progress_path = scene_output / "candidate_audit_progress.json"

    def save_progress(phase: str) -> None:
        _write_json(progress_path, {
            "schema_version": "tca-center-candidate-diagnostic-progress-v1",
            "state": "running",
            "phase": phase,
            "scene_id": scene_id,
            "input_sha256": input_sha256,
            "input_hash": batch.input_hash,
            "coverage_state": coverage["state"],
            "coverage_frontier_ids": tree_check["coverage_frontier_ids"],
            "candidate_fits": fit_records,
            "feasible_upper_bounds": upper_bounds,
            "incumbent": min(upper_bounds, key=lambda row: (row["J"], tuple(row["mapping_columns"])))
            if upper_bounds else None,
            "center_competitor_proposals": center_competitors,
            "competition_diagnostics": competition_records,
        })

    for proposal in ordered_proposals[:args.max_candidate_mappings]:
        if time.monotonic() >= candidate_deadline:
            break
        try:
            record, upper_bound = _fit_record(
                batch,
                proposal["_cell"],
                tuple(proposal["mapping_columns"]),
                proposal["center_J"],
                args=args,
                deadline=candidate_deadline,
            )
        except Exception as exc:
            record = {
                "mapping_columns": proposal["mapping_columns"],
                "mapping_ids": proposal["mapping_ids"],
                "center_J": proposal["center_J"],
                "candidate_status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            fit_records.append(record)
            fitted_mappings.add(tuple(proposal["mapping_columns"]))
            save_progress("candidate_fit_error")
            raise
        fit_records.append(record)
        fitted_mappings.add(tuple(proposal["mapping_columns"]))
        if upper_bound is not None:
            upper_bounds.append(upper_bound)
        save_progress("candidate_fitting")
    incumbent = min(
        upper_bounds,
        key=lambda row: (row["J"], tuple(row["mapping_columns"])),
    ) if upper_bounds else None
    candidate_fit_elapsed = time.monotonic() - candidate_started

    # This staged diagnostic fixes the selected incumbent before replay. It
    # records the center competitors for the next queue integration; it does
    # not change incumbent, queue order or the already saved coverage tree.
    center_competitor_started = time.monotonic()
    if incumbent is not None:
        for cell_id in tree_check["coverage_frontier_ids"]:
            if nodes[cell_id]["bound_status"] != "numerical_bound_only":
                continue
            cell = _cell_from_node(nodes[cell_id])
            proposals = propose_center_mappings(
                batch, cell, incumbent=incumbent["mapping_columns"], v_floor=args.v_floor,
            )
            center_competitors.append({
                "cell_id": cell_id,
                "mappings": [{"mapping_columns": list(proposal.mapping), "center_J": proposal.cost}
                             for proposal in proposals],
            })
            save_progress("center_competitor_proposals")
    center_competitor_elapsed = time.monotonic() - center_competitor_started

    competition_started = time.monotonic()
    if incumbent is not None:
        incumbent_mapping = tuple(incumbent["mapping_columns"])
        for cell_id in tree_check["coverage_frontier_ids"]:
            node = nodes[cell_id]
            if node["bound_status"] != "numerical_bound_only":
                continue
            if sha256_file(scene_path) != input_sha256:
                raise ValueError("Public input changed before competition replay")
            replay_batch = read_scene(
                scene_path,
                scene_id=scene_id,
                normalization_tolerance=args.normalization_tolerance,
            )
            if replay_batch.input_hash != batch.input_hash:
                raise ValueError("Public input changed during competition replay")
            cell = _cell_from_node(node)
            result, edge_lower = competition_lower_bound(
                replay_batch,
                cell,
                incumbent_mapping,
                v_floor=args.v_floor,
                scale_bits=args.scale_bits,
            )
            quantized = quantize_lower_costs(edge_lower, scale_bits=args.scale_bits)
            ordinary_dp = assignment_dp(quantized)
            competing_dp = assignment_dp(quantized, exclude_mapping=incumbent_mapping)
            ordinary_ok = (
                result.ordinary.feasible == ordinary_dp["feasible"]
                and result.ordinary.integer_cost == ordinary_dp["integer_cost"]
                and result.ordinary.mapping == ordinary_dp["mapping"]
            )
            competing_ok = (
                result.competing.feasible == competing_dp["feasible"]
                and result.competing.integer_cost == competing_dp["integer_cost"]
                and result.competing.mapping == competing_dp["mapping"]
            )
            if not ordinary_ok or not competing_ok:
                raise AssertionError(f"Independent assignment DP disagrees for {scene_id}/{cell_id}")
            competition_records.append({
                "cell_id": cell_id,
                "incumbent_version": 1,
                "bound_status": "numerical_bound_only",
                "precision_mode": "prototype_float64",
                "interval_certified": False,
                "ordinary_lower_integer": result.ordinary.integer_cost,
                "ordinary_lower": lower_cost_float(result.ordinary.integer_cost, scale_bits=args.scale_bits),
                "ordinary_mapping": list(result.ordinary.mapping),
                "ordinary_dp_verified": ordinary_ok,
                "competing_feasible": result.competing.feasible,
                "competing_lower_integer": result.competing.integer_cost,
                "competing_lower": (
                    lower_cost_float(result.competing.integer_cost, scale_bits=args.scale_bits)
                    if result.competing.feasible else None
                ),
                "competing_mapping": list(result.competing.mapping) if result.competing.feasible else None,
                "competing_dp_verified": competing_ok,
            })
            save_progress("competition_diagnostics")

    comp_values = [row["competing_lower"] for row in competition_records
                   if row["competing_feasible"]]
    competition_frontier_count = len(tree_check["coverage_frontier_ids"])
    competition_frontier_complete = len(competition_records) == competition_frontier_count
    min_competition = (
        min(comp_values)
        if competition_frontier_complete and len(comp_values) == competition_frontier_count and comp_values
        else None
    )
    if sha256_file(scene_path) != input_sha256:
        raise ValueError("Public input changed during candidate diagnostic")
    return {
        "scene_id": scene_id,
        "input_sha256": input_sha256,
        "input_hash": batch.input_hash,
        "coverage": {
            key: coverage[key]
            for key in ("state", "stop_reason", "node_count", "evaluated_nodes", "unevaluated_nodes",
                        "coverage_tree_verified", "frontier_count", "split_count", "cell_ledger_sha256")
        },
        "center_proposal_count": len(proposal_by_mapping),
        "center_proposals": [
            {key: value for key, value in row.items() if key != "_cell"}
            for row in ordered_proposals
        ],
        "candidate_fit_count": len(fit_records),
        "candidate_proposals_unfitted": len(ordered_proposals) - len(fitted_mappings),
        "candidate_fits": fit_records,
        "feasible_upper_bound_count": len(upper_bounds),
        "incumbent": incumbent,
        "center_competitor_proposals": center_competitors,
        "competition_diagnostics": competition_records,
        "competition_checked_cells": len(competition_records),
        "competition_frontier_count": competition_frontier_count,
        "competition_frontier_complete": competition_frontier_complete,
        "minimum_competing_lower_numerical_only": min_competition,
        "incumbent_J_minus_minimum_competing_lower_numerical_only": (
            incumbent["J"] - min_competition
            if incumbent is not None and min_competition is not None else None
        ),
        "candidate_elapsed_s": candidate_fit_elapsed,
        "center_proposal_elapsed_s": center_proposal_elapsed,
        "center_competitor_elapsed_s": center_competitor_elapsed,
        "competition_elapsed_s": time.monotonic() - competition_started,
        "state": "candidate_upper_bound_available" if incumbent else "no_feasible_upper_bound",
        "confirmation_policy": "candidate_only",
        "confirmed_match": False,
        "pruned_count": 0,
        "proven_count": 0,
        "interval_certified": False,
        "precision_mode": "prototype_float64",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--artificial", action="store_true")
    parser.add_argument("--max-nodes", type=int, default=40)
    parser.add_argument("--coverage-seconds", type=float, default=60.)
    parser.add_argument("--candidate-seconds", type=float, default=60.)
    parser.add_argument("--min-halfwidth", type=float, default=.25)
    parser.add_argument("--max-candidate-mappings", type=int, default=8)
    parser.add_argument("--five-point-subsets", type=int, default=1)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--v-floor", type=float, default=1e-24)
    parser.add_argument("--scale-bits", type=int, default=32)
    parser.add_argument("--normalization-tolerance", type=float, default=1e-8)
    parser.add_argument("--ftol", type=float, default=1e-10)
    parser.add_argument("--xtol", type=float, default=1e-10)
    parser.add_argument("--gtol", type=float, default=1e-10)
    args = parser.parse_args(argv)
    if not args.artificial and not args.manifest:
        raise ValueError("Supply a dev manifest or explicitly declare an artificial input")
    for name in ("coverage_seconds", "candidate_seconds", "min_halfwidth", "v_floor",
                 "normalization_tolerance", "ftol", "xtol", "gtol"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0.:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("max_candidate_mappings", "five_point_subsets", "max_nfev"):
        value = getattr(args, name)
        if type(value) is not int or value < (0 if name == "five_point_subsets" else 1):
            raise ValueError(f"{name} has an invalid value")
    if args.max_candidate_mappings > 64:
        raise ValueError("max_candidate_mappings must not exceed the 64-mapping diagnostic cap")
    if args.max_nodes < 24 or args.max_nodes % 2 or args.min_halfwidth > 1.:
        raise ValueError("max_nodes must be even and >=24; min_halfwidth must be <=1")
    if not 0 <= args.scale_bits <= 64:
        raise ValueError("scale_bits must be between 0 and 64")
    if any(not 2.3e-16 < value < 1. for value in (args.ftol, args.xtol, args.gtol)):
        raise ValueError("Refinement tolerances must exceed machine epsilon and be smaller than one")
    task_path = Path(args.tasks).resolve()
    scene_ids = read_tasks(task_path)
    if args.artificial and args.manifest:
        raise ValueError("Artificial and manifest-backed tasks are separate audit modes")
    if args.manifest:
        with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
            manifest = {row["opaque_id"]: row for row in csv.DictReader(handle)}
        if any(scene not in manifest or manifest[scene]["split"] != "dev" for scene in scene_ids):
            raise ValueError("Only registered development scenes may be audited")
    output = prepare_output(Path(args.output))
    args.output = str(output)
    started = time.monotonic()
    task_hash = sha256_file(task_path)
    source_files = _solver_sources()
    source_hash = canonical_hash(source_files)
    script_hash = sha256_file(Path(__file__))
    verifier_hash = sha256_file(Path(assignment_dp.__code__.co_filename))
    input_hashes = {
        scene: sha256_file(Path(args.public_root) / "solver_input" / f"{scene}.jsonl")
        for scene in scene_ids
    }
    manifest_hash = sha256_file(Path(args.manifest)) if args.manifest else None
    metadata = {
        "schema_version": "tca-center-candidate-diagnostic-v1",
        "status": "running",
        "recorded_at": local_time(),
        "script_sha256": script_hash,
        "assignment_verifier_sha256": verifier_hash,
        "task_sha256": task_hash,
        "manifest_sha256": manifest_hash,
        "input_hashes": input_hashes,
        "source_hash": source_hash,
        "source_files": source_files,
        "arguments": vars(args),
        "arguments_hash": canonical_hash(vars(args)),
        "python": platform.python_version(),
        "packages": {package: importlib.metadata.version(package)
                     for package in ("numpy", "scipy", "opencv-python-headless", "threadpoolctl")},
        "execution_mode": "staged diagnostic: frozen tree, center proposals, fixed-incumbent replay",
    }
    _write_json(output / "run_meta.json", metadata)
    results = []
    current_scene = None
    try:
        for scene in scene_ids:
            current_scene = scene
            metadata["current_scene"] = scene
            _write_json(output / "run_meta.json", metadata)
            result = _audit_scene(scene, args=args, task_sha256=task_hash)
            if result["input_sha256"] != input_hashes[scene]:
                raise ValueError("Public input differs from initial manifest")
            _write_json(output / scene / "candidate_audit.json", result)
            _write_json(output / scene / "candidate_audit_progress.json", {
                "schema_version": "tca-center-candidate-diagnostic-progress-v1",
                "state": "completed",
                "scene_id": scene,
                "candidate_fits": result["candidate_fits"],
                "competition_diagnostics": result["competition_diagnostics"],
            })
            results.append(result)
            print(json.dumps({
                "scene_id": scene,
                "state": result["state"],
                "candidate_fits": result["candidate_fit_count"],
                "upper_bounds": result["feasible_upper_bound_count"],
                "competition_cells": result["competition_checked_cells"],
                "elapsed_s": result["candidate_elapsed_s"],
            }, ensure_ascii=False), flush=True)
        current_scene = None
        if source_files != _solver_sources():
            raise ValueError("Solver source changed during candidate diagnostic")
        if sha256_file(task_path) != task_hash or sha256_file(Path(__file__)) != script_hash:
            raise ValueError("Tasks or audit script changed during candidate diagnostic")
        if sha256_file(Path(assignment_dp.__code__.co_filename)) != verifier_hash:
            raise ValueError("Independent verifier changed during candidate diagnostic")
        if args.manifest and sha256_file(Path(args.manifest)) != manifest_hash:
            raise ValueError("Dev manifest changed during candidate diagnostic")
        if any(sha256_file(Path(args.public_root) / "solver_input" / f"{scene}.jsonl") != digest
               for scene, digest in input_hashes.items()):
            raise ValueError("Public inputs changed during candidate diagnostic")
    except Exception as exc:
        failure = {
            "schema_version": "tca-center-candidate-diagnostic-v1",
            "status": "failed",
            "recorded_at": local_time(),
            "failed_scene": current_scene,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "completed_scene_ids": [result["scene_id"] for result in results],
            "results": results,
        }
        _write_json(output / "audit_failure.json", failure)
        _write_json(output / "run_meta.json", {
            **metadata,
            "status": "failed",
            "failure_sha256": sha256_file(output / "audit_failure.json"),
        })
        raise
    report = {
        "schema_version": "tca-center-candidate-diagnostic-v1",
        "status": "completed",
        "recorded_at": local_time(),
        "task_sha256": task_hash,
        "source_hash": source_hash,
        "source_files": source_files,
        "script_sha256": script_hash,
        "assignment_verifier_sha256": verifier_hash,
        "manifest_sha256": manifest_hash,
        "input_hashes": input_hashes,
        "scene_count": len(results),
        "elapsed_s": time.monotonic() - started,
        "parameters": {
            "max_nodes": args.max_nodes,
            "coverage_seconds": args.coverage_seconds,
            "candidate_seconds": args.candidate_seconds,
            "min_halfwidth": args.min_halfwidth,
            "max_candidate_mappings": args.max_candidate_mappings,
            "five_point_subsets": args.five_point_subsets,
            "max_nfev": args.max_nfev,
            "seed": args.seed,
            "v_floor": args.v_floor,
            "scale_bits": args.scale_bits,
            "normalization_tolerance": args.normalization_tolerance,
            "ftol": args.ftol, "xtol": args.xtol, "gtol": args.gtol,
            "seed_family": "shared_mapping_fit_v1",
        },
        "parameters_hash": canonical_hash({
            "max_nodes": args.max_nodes,
            "coverage_seconds": args.coverage_seconds,
            "candidate_seconds": args.candidate_seconds,
            "min_halfwidth": args.min_halfwidth,
            "max_candidate_mappings": args.max_candidate_mappings,
            "five_point_subsets": args.five_point_subsets,
            "max_nfev": args.max_nfev,
            "seed": args.seed,
            "v_floor": args.v_floor,
            "scale_bits": args.scale_bits,
            "normalization_tolerance": args.normalization_tolerance,
            "ftol": args.ftol, "xtol": args.xtol, "gtol": args.gtol,
            "seed_family": "shared_mapping_fit_v1",
        }),
        "truth_read": False,
        "candidate_replay": "fresh public input objective and oriented-ray depth check",
        "competition_assignment_dp_verified": True if any(
            scene["competition_diagnostics"] for scene in results
        ) and all(
            row["ordinary_dp_verified"] and row["competing_dp_verified"]
            for scene in results for row in scene["competition_diagnostics"]
        ) else None,
        "prototype_float64": True,
        "interval_certified": False,
        "formal_bound_validity_established": False,
        "confirmed_match": False,
        "pruned_count": 0,
        "proven_count": 0,
        "budget_scope": (
            "soft deadlines apply to coverage node operations and candidate refinement; "
            "center proposals, fresh replay, competition DP, and artifact I/O are outside those deadlines"
        ),
        "execution_mode": metadata["execution_mode"],
        "production_mapping_generator_implemented": False,
        "results": results,
    }
    _write_json(output / "audit.json", report)
    _write_json(output / "run_meta.json", {**metadata, "status": "completed",
                                          "audit_sha256": sha256_file(output / "audit.json")})
    print(json.dumps({
        "status": report["status"],
        "scene_count": report["scene_count"],
        "candidate_upper_bounds": sum(row["feasible_upper_bound_count"] for row in results),
        "competition_cells": sum(row["competition_checked_cells"] for row in results),
        "competition_assignment_dp_verified": report["competition_assignment_dp_verified"],
        "interval_certified": report["interval_certified"],
        "elapsed_s": report["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
