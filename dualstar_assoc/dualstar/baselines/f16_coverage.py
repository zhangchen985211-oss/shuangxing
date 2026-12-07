"""Artificial, deterministic F16 product-domain coverage bookkeeping.

This first-stage prototype records exact partition structure only. It performs
no matching, bounds, pruning, pose search, or identity decisions.
"""

from __future__ import annotations

import fcntl
from fractions import Fraction
import json
import os
from pathlib import Path
from typing import Callable

from dualstar.f16_coverage_contract import make_contract
from dualstar.utils import canonical_hash, sha256_file


def _fraction(pair) -> Fraction:
    if (type(pair) is not list or len(pair) != 2
            or any(type(value) is not int for value in pair) or pair[1] <= 0):
        raise ValueError("Invalid rational rotation endpoint")
    value = Fraction(*pair)
    if [value.numerator, value.denominator] != pair:
        raise ValueError("Noncanonical rational rotation endpoint")
    return value


def _pair(value: Fraction) -> list[int]:
    value = Fraction(value)
    return [value.numerator, value.denominator]


def _root(index: int) -> dict:
    signs = tuple("-+"[(index >> bit) & 1] for bit in (2, 1, 0))
    return {
        "rotation_lower": [[-1, 1]] * 3,
        "rotation_upper": [[1, 1]] * 3,
        "translation_vertices": [axis + sign for axis, sign in zip("xyz", signs, strict=True)],
        "children": [],
        "split_axis": None,
    }


def _root_id(index: int) -> str:
    return f"R{index:02}"


def _cell_priority(cell_id: str) -> tuple:
    root, *tail = cell_id.split("/")
    return len(tail), int(root[1:]), tuple(map(int, tail))


def _frontier(ledger: dict) -> list[str]:
    return sorted((key for key, node in ledger["nodes"].items() if not node["children"]),
                  key=_cell_priority)


def _midpoint(ledger: dict, left: str, right: str) -> str:
    edge = sorted((left, right))
    key = "m_" + canonical_hash(edge)
    existing = ledger["midpoints"].setdefault(key, edge)
    if existing != edge:
        raise ValueError("Shared spherical midpoint has conflicting endpoints")
    return key


def _split(ledger: dict, cell_id: str) -> None:
    nodes = ledger["nodes"]
    parent = nodes[cell_id]
    depth = cell_id.count("/")
    lower = tuple(_fraction(pair) for pair in parent["rotation_lower"])
    upper = tuple(_fraction(pair) for pair in parent["rotation_upper"])
    axis = None
    geometry = []
    if depth % 2 == 0:
        widths = tuple(hi - lo for lo, hi in zip(lower, upper, strict=True))
        axis = max(range(3), key=lambda coordinate: (widths[coordinate], -coordinate))
        if widths[axis] <= 0:
            raise ValueError("Cannot split a zero-width rotation box")
        middle = (lower[axis] + upper[axis]) / 2
        for bounds in ((lower[axis], middle), (middle, upper[axis])):
            child_lower, child_upper = list(lower), list(upper)
            child_lower[axis], child_upper[axis] = bounds
            geometry.append(([_pair(item) for item in child_lower],
                             [_pair(item) for item in child_upper],
                             parent["translation_vertices"]))
    else:
        a, b, c = parent["translation_vertices"]
        ab, bc, ca = (_midpoint(ledger, a, b), _midpoint(ledger, b, c),
                      _midpoint(ledger, c, a))
        for triangle in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            geometry.append((parent["rotation_lower"], parent["rotation_upper"], list(triangle)))

    children = []
    for index, (child_lower, child_upper, vertices) in enumerate(geometry):
        child_id = f"{cell_id}/{index}"
        children.append(child_id)
        nodes[child_id] = {
            "rotation_lower": child_lower,
            "rotation_upper": child_upper,
            "translation_vertices": vertices,
            "children": [],
            "split_axis": None,
        }
    parent["children"] = children
    parent["split_axis"] = axis
    ledger["split_order"].append(cell_id)
    ledger["frontier_ids"] = sorted(_frontier(ledger))


def _ledger(contract: dict) -> dict:
    roots = {_root_id(index): _root(index) for index in range(8)}
    return {
        "contract": contract,
        "split_order": [],
        "nodes": roots,
        "midpoints": {},
        "frontier_ids": sorted(roots),
    }


def _atomic_write(path: Path, value: dict, directory_fd: int) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    os.fsync(directory_fd)


def _save(path: Path, state: dict, directory_fd: int) -> None:
    _atomic_write(path, {**state, "checkpoint_sha256": canonical_hash(state)}, directory_fd)


def _next_operation(ledger: dict, contract: dict) -> dict | None:
    order = ledger["split_order"]
    if len(order) >= contract["operation_budget"]:
        return None
    frontier = _frontier(ledger)
    if not frontier:
        return None
    parent_id = frontier[0]
    children = 4 if parent_id.count("/") % 2 else 2
    if len(ledger["nodes"]) + children > contract["node_budget"]:
        return None
    return {"ordinal": len(order) + 1, "parent_id": parent_id}


def _commit(state: dict, operation: dict) -> None:
    ledger = state["coverage"]
    expected = _next_operation(ledger, ledger["contract"])
    if expected is None or canonical_hash(operation) != canonical_hash(expected):
        raise ValueError("Reserved F16 split is not the next operation within budget")
    _split(ledger, expected["parent_id"])
    state["reservation"] = None
    state["published_sha256"] = None


def _run_coverage_session(
    output: Path,
    *,
    check_checkpoint: Callable[[Path, dict], dict],
    check_partition: Callable[[dict, dict], tuple[dict, dict | None]],
    input_sha256: str,
    operation_budget: int = 32,
    node_budget: int = 512,
    run_steps: int | None = None,
    resume: bool = False,
    _fault_hook: Callable[[str, int], None] | None = None,
) -> dict:
    """Advance the artificial ledger under frozen, cumulative split/node caps.

    A resumed reservation counts toward this invocation's run_steps when it is
    committed. With zero steps, an outstanding reservation remains pending.
    """
    if run_steps is not None and (type(run_steps) is not int or run_steps < 0):
        raise ValueError("run_steps must be a nonnegative integer")
    contract = make_contract(input_sha256, operation_budget, node_budget)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("An F16 coverage writer already holds this output directory") from exc
        return _run_locked(output, directory_fd, contract, run_steps, resume, _fault_hook,
                           check_checkpoint, check_partition)
    finally:
        os.close(directory_fd)


def _run_locked(output, directory_fd, contract, run_steps, resume, fault_hook,
                check_checkpoint, check_partition) -> dict:
    checkpoint_path = output / "checkpoint.json"
    ledger_path = output / "coverage_ledger.json"
    if resume:
        state = check_checkpoint(output, contract)
    else:
        if any(output.iterdir()):
            raise ValueError("New F16 coverage output directory must be empty")
        state = {"coverage": _ledger(contract), "reservation": None, "published_sha256": None}
        _save(checkpoint_path, state, directory_fd)

    coverage = state["coverage"]
    order = coverage["split_order"]
    limit = contract["operation_budget"]
    if run_steps is not None:
        limit = min(limit, len(order) + run_steps)
    while len(order) < limit:
        operation = state["reservation"] or _next_operation(coverage, contract)
        if operation is None:
            break
        if state["reservation"] is None:
            state.update(reservation=operation, published_sha256=None)
            _save(checkpoint_path, state, directory_fd)
            if fault_hook is not None:
                fault_hook("after_reservation", operation["ordinal"])
        _commit(state, operation)
        _save(checkpoint_path, state, directory_fd)
        if fault_hook is not None:
            fault_hook("after_split_commit", operation["ordinal"])

    summary, next_operation = check_partition(coverage, contract)
    if state["reservation"] is not None:
        return {**summary, "status": "pending", "stop_reason": "invocation_slice", "ledger_sha256": None}
    if state["published_sha256"] is None:
        _atomic_write(ledger_path, coverage, directory_fd)
        if fault_hook is not None:
            fault_hook("after_ledger_write", len(order))
        state["published_sha256"] = sha256_file(ledger_path)
        _save(checkpoint_path, state, directory_fd)
    if len(order) == contract["operation_budget"]:
        limit_reason = "operation_budget"
    elif next_operation is None:
        limit_reason = "node_budget"
    else:
        limit_reason = "invocation_slice"
    return {
        **summary,
        "status": "published",
        "stop_reason": limit_reason,
        "ledger_sha256": state["published_sha256"],
    }
