"""Resumable, non-pruning TCA numeric exploration with a complete cell ledger."""

from __future__ import annotations

import heapq
import json
import math
import time
from pathlib import Path

import numpy as np

from dualstar.runner import _solver_sources
from dualstar.schema import TrackletBatch
from dualstar.search.assignment import integer_assignment, lower_cost_float, quantize_lower_costs
from dualstar.search.b1 import combined_cost_lower
from dualstar.search.pose_charts import PoseCell, root_cells, split_cell
from dualstar.utils import canonical_hash, local_time, read_json, sha256_file, write_json


_SCHEMA = "tca-numeric-coverage-v1"


def _cell_from_node(node: dict) -> PoseCell:
    return PoseCell(
        node["rotation_chart"], node["translation_axis"], node["translation_sign"],
        np.asarray(node["lower"], dtype=np.float64), np.asarray(node["upper"], dtype=np.float64),
        node["depth"], node["parent_id"], node["cell_id"],
    )


def _node(cell: PoseCell) -> dict:
    return {
        "cell_id": cell.cell_id,
        "parent_id": cell.parent_id,
        "depth": cell.depth,
        "rotation_chart": cell.rotation_chart,
        "translation_axis": cell.translation_axis,
        "translation_sign": cell.translation_sign,
        "lower": cell.lower.tolist(),
        "upper": cell.upper.tolist(),
        "status": "active",
        "children": [],
        "lower_all_integer": 0,
        "lower_all_float": 0.,
        "b0_positive_edges": None,
        "b1_positive_edges": None,
        "combined_positive_edges": None,
        "precision_mode": "prototype_float64",
        "bound_status": "not_evaluated",
        "interval_certified": False,
    }


def _evaluate_node(batch: TrackletBatch, node: dict, *, v_floor: float, scale_bits: int) -> tuple[float, float]:
    if node["bound_status"] == "numerical_bound_only":
        return 0., 0.
    cell = _cell_from_node(node)
    started = time.monotonic()
    bounds = combined_cost_lower(batch, cell, v_floor=v_floor)
    bound_seconds = time.monotonic() - started
    quantized = quantize_lower_costs(bounds.edge_lower, scale_bits=scale_bits)
    started = time.monotonic()
    assignment = integer_assignment(quantized)
    assignment_seconds = time.monotonic() - started
    if not assignment.feasible or not assignment.dual_verified:
        raise AssertionError("Complete finite lower-cost matrix must have a verified assignment")
    node.update(
        lower_all_integer=assignment.integer_cost,
        lower_all_float=lower_cost_float(assignment.integer_cost, scale_bits=scale_bits),
        b0_positive_edges=int(np.count_nonzero(bounds.b0.edge_lower)),
        b1_positive_edges=int(np.count_nonzero(bounds.b1.edge_lower)),
        combined_positive_edges=int(np.count_nonzero(bounds.edge_lower)),
        assignment_dual_verified=True,
        assignment_mapping=list(assignment.mapping),
        precision_mode="prototype_float64",
        bound_status="numerical_bound_only",
        interval_certified=False,
    )
    return bound_seconds, assignment_seconds


def verify_coverage(nodes: dict[str, dict]) -> dict:
    """Verify the exact chart/split tree; numerical lower values prove nothing."""
    if not nodes:
        raise ValueError("Coverage ledger cannot be empty")
    if len(nodes) != len(set(nodes)):
        raise ValueError("Duplicate cell IDs")
    roots = root_cells()
    expected_roots = {cell.cell_id: cell for cell in roots}
    actual_roots = {cell_id: _cell_from_node(node) for cell_id, node in nodes.items()
                    if node["parent_id"] is None}
    if set(actual_roots) != set(expected_roots):
        raise ValueError("Ledger does not contain exactly the 24 registered roots")
    if any(
        (actual_roots[cell_id].rotation_chart, actual_roots[cell_id].translation_axis,
         actual_roots[cell_id].translation_sign) !=
        (expected.rotation_chart, expected.translation_axis, expected.translation_sign)
        or actual_roots[cell_id].depth != 0
        or not np.array_equal(actual_roots[cell_id].lower, expected.lower)
        or not np.array_equal(actual_roots[cell_id].upper, expected.upper)
        for cell_id, expected in expected_roots.items()
    ):
        raise ValueError("A root chart or endpoint differs from the fixed domain")

    referenced = set()
    for cell_id, node in nodes.items():
        if node["cell_id"] != cell_id:
            raise ValueError("Cell map key differs from stored cell_id")
        if node["status"] not in {"active", "unresolved", "split"}:
            raise ValueError("Numerical exploration cannot mark cells proven or pruned")
        if node["precision_mode"] != "prototype_float64" or node["interval_certified"] is not False:
            raise ValueError("Cell status overstates its numeric precision")
        lower_integer, lower_float = node["lower_all_integer"], node["lower_all_float"]
        if type(lower_integer) is not int or lower_integer < 0 or type(lower_float) not in (int, float) or not math.isfinite(lower_float) or lower_float < 0:
            raise ValueError("Invalid numeric lower value")
        if node["bound_status"] == "not_evaluated":
            if node["status"] != "active" or lower_integer != 0 or lower_float != 0.:
                raise ValueError("An unevaluated cell must remain active with the zero lower value")
        elif node["bound_status"] == "numerical_bound_only":
            if node.get("assignment_dual_verified") is not True:
                raise ValueError("Cell assignment lacks its exact integer dual check")
            mapping = node.get("assignment_mapping")
            if (not isinstance(mapping, list) or len(mapping) < 1
                    or any(type(column) is not int for column in mapping)
                    or sorted(mapping) != list(range(len(mapping)))):
                raise ValueError("Cell assignment mapping is not a square permutation")
        else:
            raise ValueError("Invalid cell bound status")
        if node["status"] == "split":
            child_ids = node["children"]
            if len(child_ids) != 2 or len(set(child_ids)) != 2:
                raise ValueError("A split cell must reference two different children")
            parent = _cell_from_node(node)
            dimension = int(np.argmax(parent.upper-parent.lower))
            midpoint = float(parent.lower[dimension] + (parent.upper[dimension]-parent.lower[dimension])*.5)
            if not parent.lower[dimension] < midpoint < parent.upper[dimension]:
                raise ValueError("Unsplitable cell was marked as split")
            # Verify endpoints directly, without asking the producer's split
            # routine to reproduce its own decision.
            for side, child_id in enumerate(child_ids):
                if child_id not in nodes or child_id in referenced:
                    raise ValueError("Split references a missing or multiply referenced child")
                referenced.add(child_id)
                child = nodes[child_id]
                if child["parent_id"] != cell_id:
                    raise ValueError("Child parent link is inconsistent")
                stored = _cell_from_node(child)
                expected_lower, expected_upper = parent.lower.copy(), parent.upper.copy()
                if side == 0:
                    expected_upper[dimension] = midpoint
                else:
                    expected_lower[dimension] = midpoint
                expected_id = f"{cell_id}d{dimension}{side}"
                if (stored.rotation_chart, stored.translation_axis, stored.translation_sign,
                    stored.depth, stored.cell_id) != (
                    parent.rotation_chart, parent.translation_axis, parent.translation_sign,
                    parent.depth+1, expected_id
                ) or not np.array_equal(stored.lower, expected_lower) or not np.array_equal(stored.upper, expected_upper):
                    raise ValueError("Children do not exactly cover the parent longest-side split")
        elif node["children"]:
            raise ValueError("Leaf node cannot retain children")
    root_ids = set(expected_roots)
    if referenced & root_ids:
        raise ValueError("A root is referenced as a child")
    if set(nodes)-root_ids != referenced:
        raise ValueError("Ledger contains orphan or unreferenced cells")

    frontier = [cell_id for cell_id, node in nodes.items() if node["status"] in {"active", "unresolved"}]
    visited = set()
    stack = list(root_ids)
    while stack:
        cell_id = stack.pop()
        if cell_id in visited:
            raise ValueError("Coverage tree contains a cycle or duplicate path")
        visited.add(cell_id)
        node = nodes[cell_id]
        if node["status"] == "split":
            stack.extend(node["children"])
    if visited != set(nodes) or len(frontier) == 0:
        raise ValueError("Cell tree is disconnected or has no covering frontier")
    return {
        "coverage_tree_verified": True,
        "coverage_frontier_ids": sorted(frontier),
        "frontier_count": len(frontier),
        "active_count": sum(nodes[cell_id]["status"] == "active" for cell_id in frontier),
        "unresolved_count": sum(nodes[cell_id]["status"] == "unresolved" for cell_id in frontier),
        "split_count": sum(node["status"] == "split" for node in nodes.values()),
        "root_count": len(root_ids),
        "node_count": len(nodes),
        "pruned_count": 0,
        "proven_count": 0,
        "interval_certified": False,
        "precision_mode": "prototype_float64",
    }


def _write_ledger(path: Path, nodes: dict[str, dict]) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        for cell_id in sorted(nodes):
            handle.write(json.dumps(nodes[cell_id], ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _priority(node: dict) -> tuple[int, bool, int, str]:
    return (node["lower_all_integer"], node["bound_status"] != "not_evaluated",
            node["depth"], node["cell_id"])


def explore_numeric(
    batch: TrackletBatch,
    output: Path,
    *,
    min_halfwidth: float = 2.**-8,
    max_nodes: int = 120,
    max_seconds: float = 60.,
    v_floor: float = 1e-24,
    scale_bits: int = 32,
    task_sha256: str = "in_memory_diagnostic",
    resume: bool = False,
    checkpoint_every: int = 32,
) -> dict:
    """Explore the TCA cells without pruning; interruption leaves full coverage.

    The assignment lower bound only determines best-first queue order. This
    routine never uses float64 bounds to prune, certify or accept a mapping.
    """
    batch.require_core(k_supported=(1, 2, 3))
    output = Path(output)
    if not math.isfinite(min_halfwidth) or not 0. <= min_halfwidth <= 1.:
        raise ValueError("min_halfwidth must be finite and in [0,1]")
    if type(max_nodes) is not int or max_nodes < 24:
        raise ValueError("max_nodes must allow evaluation of all 24 roots")
    if not math.isfinite(max_seconds) or max_seconds <= 0.:
        raise ValueError("max_seconds must be finite and positive")
    if not math.isfinite(v_floor) or v_floor <= 0.:
        raise ValueError("v_floor must be finite and positive")
    if type(scale_bits) is not int or not 0 <= scale_bits <= 64:
        raise ValueError("scale_bits must be an integer in [0,64]")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")

    source_files = _solver_sources()
    source_hash = canonical_hash(source_files)
    semantic = {
        "schema_version": _SCHEMA,
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "task_sha256": task_sha256,
        "source_hash": source_hash,
        "bound_version": "b0+b1-prototype-float64",
        "min_halfwidth": float(min_halfwidth),
        "v_floor": float(v_floor),
        "scale_bits": scale_bits,
        "split_rule": "longest_normalized_side_lowest_dimension_tie",
        "queue_rule": "integer_L_all_then_evaluation_flag_then_depth_then_cell_id",
        "pruning": False,
    }
    semantic_hash = canonical_hash(semantic)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.json"
    ledger_path = output / "cells.jsonl"
    started = time.monotonic()
    bound_seconds = assignment_seconds = 0.
    operations_since_checkpoint = 0

    if resume:
        if not checkpoint_path.is_file():
            raise ValueError("Cannot resume without checkpoint.json")
        checkpoint = read_json(checkpoint_path)
        previous_summary_path = output / "summary.json"
        if previous_summary_path.is_file():
            previous_summary = read_json(previous_summary_path)
            if (not ledger_path.is_file()
                    or previous_summary.get("cell_ledger_sha256") != sha256_file(ledger_path)
                    or previous_summary.get("semantic_hash") != semantic_hash):
                raise ValueError("Resume rejected: published ledger or previous summary changed")
        if checkpoint.get("schema_version") != _SCHEMA or checkpoint.get("semantic_hash") != semantic_hash or checkpoint.get("semantic") != semantic:
            raise ValueError("Resume rejected: semantic identity/source/input changed")
        if canonical_hash(checkpoint.get("source_files")) != source_hash:
            raise ValueError("Resume rejected: frozen source manifest changed")
        nodes = checkpoint["nodes"]
        if checkpoint.get("nodes_hash") != canonical_hash(nodes):
            raise ValueError("Resume rejected: checkpoint node contents changed")
        coverage = verify_coverage(nodes)
        if (checkpoint.get("coverage_tree_verified") is not True
                or coverage["node_count"] != checkpoint.get("node_count")
                or coverage["coverage_frontier_ids"] != checkpoint.get("coverage_frontier_ids")):
            raise ValueError("Resume rejected: checkpoint coverage metadata mismatch")
    else:
        if any(output.iterdir()):
            raise ValueError("Output directory must be new or empty")
        nodes = {cell.cell_id: _node(cell) for cell in root_cells()}
        coverage = verify_coverage(nodes)

    def save_checkpoint():
        current = verify_coverage(nodes)
        write_json(checkpoint_path, {
            "schema_version": _SCHEMA,
            "recorded_at": local_time(),
            "semantic": semantic,
            "semantic_hash": semantic_hash,
            "source_files": source_files,
            "nodes": nodes,
            "nodes_hash": canonical_hash(nodes),
            "node_count": len(nodes),
            "coverage_tree_verified": current["coverage_tree_verified"],
            "coverage_frontier_ids": current["coverage_frontier_ids"],
            "precision_mode": "prototype_float64",
            "interval_certified": False,
        })

    save_checkpoint()
    queue = []
    for cell_id, node in nodes.items():
        if node["status"] == "active":
            heapq.heappush(queue, _priority(node))
    expansions = 0
    stop_reason = "frontier_exhausted"
    while queue:
        if time.monotonic() - started >= max_seconds:
            stop_reason = "time_limit"
            break
        _, _, _, cell_id = heapq.heappop(queue)
        node = nodes[cell_id]
        if node["status"] != "active":
            continue
        if node["bound_status"] == "not_evaluated":
            db, da = _evaluate_node(batch, node, v_floor=v_floor, scale_bits=scale_bits)
            bound_seconds += db
            assignment_seconds += da
            operations_since_checkpoint += 1
            heapq.heappush(queue, _priority(node))
            if operations_since_checkpoint >= checkpoint_every:
                save_checkpoint()
                operations_since_checkpoint = 0
            continue
        cell = _cell_from_node(node)
        if float(np.max(cell.halfwidth)) <= min_halfwidth:
            node["status"] = "unresolved"
            operations_since_checkpoint += 1
            if operations_since_checkpoint >= checkpoint_every:
                save_checkpoint()
                operations_since_checkpoint = 0
            continue
        if len(nodes) + 2 > max_nodes:
            stop_reason = "node_limit"
            break
        children = split_cell(cell)
        if children is None:
            node["status"] = "unresolved"
            node["unresolved_reason"] = "floating_midpoint_not_distinguishable"
            operations_since_checkpoint += 1
            if operations_since_checkpoint >= checkpoint_every:
                save_checkpoint()
                operations_since_checkpoint = 0
            continue
        child_nodes = [_node(child) for child in children]
        child_costs = [
            _evaluate_node(batch, child_node, v_floor=v_floor, scale_bits=scale_bits)
            for child_node in child_nodes
        ]
        node["status"] = "split"
        node["children"] = [child["cell_id"] for child in child_nodes]
        for child_node, (child_bound_s, child_assignment_s) in zip(child_nodes, child_costs):
            nodes[child_node["cell_id"]] = child_node
            bound_seconds += child_bound_s
            assignment_seconds += child_assignment_s
            child_cell = _cell_from_node(child_node)
            if float(np.max(child_cell.halfwidth)) <= min_halfwidth:
                child_node["status"] = "unresolved"
            else:
                heapq.heappush(queue, _priority(child_node))
        expansions += 1
        operations_since_checkpoint += 1
        if operations_since_checkpoint >= checkpoint_every:
            save_checkpoint()
            operations_since_checkpoint = 0
    if operations_since_checkpoint or not resume:
        save_checkpoint()
    coverage = verify_coverage(nodes)
    if coverage["active_count"] == 0 and coverage["unresolved_count"] > 0:
        stop_reason = "frontier_exhausted_unresolved"
    _write_ledger(ledger_path, nodes)
    frontier = [nodes[cell_id] for cell_id in coverage["coverage_frontier_ids"]]
    active_lowers = [node["lower_all_float"] for node in frontier if node["status"] == "active"]
    elapsed = time.monotonic() - started
    summary = {
        "schema_version": _SCHEMA,
        "recorded_at": local_time(),
        "state": "bounded_incomplete" if coverage["active_count"] else "unresolved_only",
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "semantic_hash": semantic_hash,
        "source_hash": source_hash,
        "task_sha256": task_sha256,
        "node_limit": max_nodes,
        "max_seconds_per_call": max_seconds,
        "budget_scope": "Soft loop deadline checked between atomic node operations; final checkpoint/ledger serialization is additional. Not the resource-isolated production runner.",
        "evaluated_nodes": sum(node["bound_status"] == "numerical_bound_only" for node in nodes.values()),
        "unevaluated_nodes": sum(node["bound_status"] == "not_evaluated" for node in nodes.values()),
        "stop_reason": stop_reason,
        "expansions_this_call": expansions,
        "active_frontier_count": coverage["active_count"],
        "unresolved_frontier_count": coverage["unresolved_count"],
        "minimum_active_L_all": min(active_lowers) if active_lowers else None,
        "bound_seconds_this_call": bound_seconds,
        "assignment_seconds_this_call": assignment_seconds,
        "elapsed_seconds_this_call": elapsed,
        "coverage_tree_verified": coverage["coverage_tree_verified"],
        "coverage_frontier_ids": coverage["coverage_frontier_ids"],
        "split_count": coverage["split_count"],
        "pruned_count": 0,
        "proven_count": 0,
        "precision_mode": "prototype_float64",
        "bound_status": "numerical_bound_only",
        "interval_certified": False,
        "confirmed_match": False,
        "candidate_mapping": None,
        "cell_ledger": str(ledger_path),
        "cell_ledger_sha256": sha256_file(ledger_path),
        "checkpoint": str(checkpoint_path),
        **{key: value for key, value in coverage.items()
           if key not in {"coverage_frontier_ids", "coverage_tree_verified"}},
    }
    write_json(output / "summary.json", summary)
    return summary
