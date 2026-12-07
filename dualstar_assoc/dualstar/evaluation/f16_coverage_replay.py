"""Reconstruct the entire artificial F16 partition without the producer."""

from __future__ import annotations

from collections import deque
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from dualstar.f16_coverage_contract import make_contract
from dualstar.utils import canonical_hash, sha256_file


def read_record(path: Path) -> dict:
    def object_hook(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate JSON key in F16 coverage record")
        return value

    def reject_nonfinite(value):
        raise ValueError(f"Non-finite JSON value in coverage record: {value}")

    try:
        record = json.loads(path.read_bytes(), object_pairs_hook=object_hook, parse_constant=reject_nonfinite)
    except FileNotFoundError as exc:
        raise ValueError(f"Missing F16 coverage record: {path.name}") from exc
    if type(record) is not dict:
        raise ValueError("F16 coverage record must be an object")
    return record


def _reconstruct(contract: dict, count: int) -> tuple[dict, dict | None]:
    # Keep the reconstruction in geometric coordinates, separate from the
    # producer's serialized-node arithmetic and frontier selection.
    roots = [(f"R{i:02}", ((Fraction(-1), Fraction(1)),) * 3,
              tuple(axis + sign for axis, sign in zip("xyz", signs, strict=True)), 0)
             for i, signs in enumerate(product("-+", repeat=3))]
    queue = deque(roots)
    nodes = {}
    midpoints = {}
    split_order = []

    def midpoint(v, w):
        edge = sorted((v, w))
        key = "m_" + canonical_hash(edge)
        midpoints[key] = edge
        return key

    def record(cell, kids=(), axis=None):
        key, box, triangle, _ = cell
        nodes[key] = {
            "rotation_lower": [[lo.numerator, lo.denominator] for lo, _ in box],
            "rotation_upper": [[hi.numerator, hi.denominator] for _, hi in box],
            "translation_vertices": list(triangle),
            "children": [kid[0] for kid in kids],
            "split_axis": axis,
        }

    for step in range(count):
        cell = queue.popleft()
        parent, box, triangle, depth = cell
        axis = None
        if depth % 2:
            a, b, c = triangle
            d, e, f = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            geometry = [(box, t) for t in ((a, d, f), (d, b, e), (f, e, c), (d, e, f))]
        else:
            spans = [hi - lo for lo, hi in box]
            axis = spans.index(max(spans))
            lo, hi = box[axis]
            mid = lo + spans[axis] / 2
            geometry = [(box[:axis] + (limits,) + box[axis + 1:], triangle)
                        for limits in ((lo, mid), (mid, hi))]
        if step + len(queue) + 1 + len(geometry) > contract["node_budget"]:
            raise ValueError("Replay exceeds cumulative node budget")
        kids = [(f"{parent}/{index}", bounds, rays, depth + 1)
                for index, (bounds, rays) in enumerate(geometry)]
        record(cell, kids, axis)
        split_order.append(parent)
        queue.extend(kids)

    for leaf in queue:
        record(leaf)
    next_cell = queue[0]
    child_count = 4 if next_cell[3] % 2 else 2
    next_operation = None
    if count < contract["operation_budget"] and len(nodes) + child_count <= contract["node_budget"]:
        next_operation = {"ordinal": count + 1, "parent_id": next_cell[0]}
    return {
        "contract": contract,
        "split_order": split_order,
        "nodes": nodes,
        "midpoints": midpoints,
        "frontier_ids": sorted(leaf[0] for leaf in queue),
    }, next_operation


def verify_partition(ledger: dict, *, expected_contract: dict | None = None) -> tuple[dict, dict | None]:
    """Rebuild the deterministic prefix and return its summary and next legal split."""
    if type(ledger) is not dict or type(ledger.get("contract")) is not dict:
        raise ValueError("Malformed coverage ledger")
    registered = ledger["contract"]
    contract = make_contract(registered.get("input_sha256"), registered.get("operation_budget"),
                             registered.get("node_budget"))
    if canonical_hash(registered) != canonical_hash(contract):
        raise ValueError("Coverage data, schema or source contract mismatch")
    if expected_contract is not None and canonical_hash(contract) != canonical_hash(expected_contract):
        raise ValueError("Coverage input or cumulative budget changed")
    order = ledger.get("split_order")
    if (type(order) is not list or len(order) > contract["operation_budget"]
            or 8 + 2 * len(order) > contract["node_budget"]):
        raise ValueError("Invalid cumulative split count")
    expected, next_operation = _reconstruct(contract, len(order))
    if canonical_hash(ledger) != canonical_hash(expected):
        raise ValueError("F16 ledger differs from independent domain reconstruction")
    nodes = expected["nodes"]
    frontier = expected["frontier_ids"]
    rotation_count = sum(nodes[key]["split_axis"] is not None for key in order)
    return {
        "root_count": 8,
        "node_count": len(nodes),
        "frontier_count": len(frontier),
        "frontier_sha256": canonical_hash(frontier),
        "max_depth": max(key.count("/") for key in frontier),
        "operations_completed": len(order),
        "rotation_splits": rotation_count,
        "sphere_splits": len(order) - rotation_count,
        "sphere_midpoints": len(expected["midpoints"]),
    }, next_operation


def verify_checkpoint(output: Path, *, expected_contract: dict | None = None) -> tuple[dict, dict]:
    """Check the disk state and any published ledger before use or further writes."""
    output = Path(output)
    state = read_record(output / "checkpoint.json")
    checkpoint_hash = state.pop("checkpoint_sha256", None)
    if set(state) != {"coverage", "reservation", "published_sha256"} or checkpoint_hash != canonical_hash(state):
        raise ValueError("F16 checkpoint hash or fields mismatch")
    ledger = state["coverage"]
    summary, next_operation = verify_partition(ledger, expected_contract=expected_contract)
    reservation = state["reservation"]
    published = state["published_sha256"]
    if reservation is not None and (next_operation is None or published is not None
                                    or canonical_hash(reservation) != canonical_hash(next_operation)):
        raise ValueError("F16 reservation is not the next split within budget")
    if published is not None:
        path = output / "coverage_ledger.json"
        if (not path.is_file() or sha256_file(path) != published
                or canonical_hash(read_record(path)) != canonical_hash(ledger)):
            raise ValueError("Published F16 coverage ledger differs from checkpoint")
    summary.update(next_operation=next_operation, reservation=reservation, ledger_sha256=published)
    return state, summary


def verify_published(output: Path, *, expected_contract: dict | None = None) -> dict:
    _, summary = verify_checkpoint(output, expected_contract=expected_contract)
    if summary["ledger_sha256"] is None:
        raise ValueError("The F16 checkpoint has no published coverage ledger")
    return summary
