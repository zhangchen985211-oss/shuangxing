"""Independent replay of the baseline and joint candidate-only coverage arms.

Only evaluator modules are imported. Historical numeric bounds identify the
route, while every returned local lower bound is rebuilt from the public input.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import time

from .assignment_verifier import assignment_dp
from .exact_bound_replay import _binary_fraction, _cell_fractions
from .exact_candidate_replay import propose_quaternion, replay_candidate
from .exact_coverage_replay import (
    DyadicPublicScene, _permutation, canonical_hash, replay_leaf_bound, sha256_file,
    strict_json_bytes, verify_coverage_metadata, verify_coverage_tree,
)
from .exact_joint_bound import JointCellIdentity, replay_joint_cell
from .joint_zero_witness import JointCornerScene


METHOD_SESSION_VERSION = "tca-method-coverage-search-v1"
BOUND_METHODS = ("b0_b1_v1", "joint_b1_v2")
_SESSION_SCHEMA = "tca-persistent-numeric-search-v1"
_PUBLICATIONS = {"summary.json", "cells.jsonl", "candidates.json"}
_REQUIRED_ARTIFACTS = _PUBLICATIONS | {"checkpoint.json"}
_OPERATION_KINDS = {"node_step", "initial_ranking", "initial_fit", "center_fit"}
_GEOMETRY_KEYS = ("rotation_chart", "translation_axis", "translation_sign", "lower", "upper")
_FALSE_FLAGS = {"interval_certified": False, "coverage_closed": False,
                "confirmed_match": False, "pruning": False}


def _artifact_path(run_dir: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("Registered artifact must have a relative file name")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or relative == Path("."):
        raise ValueError("Registered artifact path must be relative to the scene directory")
    path = run_dir / relative
    if not path.resolve().is_relative_to(run_dir.resolve()):
        raise ValueError("Registered artifact resolves outside the scene directory")
    return path


def _verify_artifacts(run_dir: Path, hashes: dict) -> None:
    for name, digest in hashes.items():
        path = _artifact_path(run_dir, name)
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Frozen route artifact hash mismatch: {name}")


def _read_artifact(run_dir: Path, name: str, hashes: dict):
    path = _artifact_path(run_dir, name)
    if not path.is_file():
        raise ValueError(f"Missing frozen route artifact: {name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[name]:
        raise ValueError(f"Frozen route artifact hash mismatch: {name}")
    # Parse the same snapshot whose bytes were hashed, not a second file read.
    if name == "cells.jsonl":
        rows = [strict_json_bytes(line) for line in raw.splitlines()]
        if any(not isinstance(row, dict) or not isinstance(row.get("cell_id"), str) for row in rows):
            raise ValueError("Published ledger must contain JSON objects with cell IDs")
        return rows
    return strict_json_bytes(raw)


def _verify_method_nodes(nodes: dict, expected_method: str) -> None:
    for node in nodes.values():
        if node.get("bound_status") == "numerical_bound_only" and (
            node.get("bound_method") != expected_method
            or node.get("bound_revision") != METHOD_SESSION_VERSION
        ):
            raise ValueError("Evaluated cell has a different bound method or revision")


def _mapping_ids(candidate: dict, n: int) -> None:
    pairs = candidate.get("mapping_ids")
    if (not isinstance(pairs, list) or len(pairs) != n
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) is not int or value < 0 for value in pair) for pair in pairs)):
        raise ValueError("Candidate must contain complete explicit integer ID pairs")
    ids_a = [pair[0] for pair in pairs]
    ids_b = sorted(pair[1] for pair in pairs)
    if (ids_a != sorted(set(ids_a)) or len(set(ids_b)) != n
            or [ids_b.index(pair[1]) for pair in pairs] != candidate["mapping_columns"]):
        raise ValueError("Candidate IDs and column permutation disagree")


def _verify_interruption(event: dict, candidates: list, version: int, last_attempt: int) -> int:
    if (set(event) != {"kind", "operation_kind", "attempt_id", "reserved_seconds"}
            or event["operation_kind"] not in _OPERATION_KINDS):
        raise ValueError("Invalid interrupted operation record")
    reservation = _binary_fraction(event["reserved_seconds"], "Interrupted reserved seconds")
    if reservation < 0:
        raise ValueError("Interrupted reservation must be nonnegative")
    attempt = event["attempt_id"]
    if event["operation_kind"] in {"initial_fit", "center_fit"}:
        if type(attempt) is not int or not last_attempt < attempt < len(candidates):
            raise ValueError("Interrupted fit references a missing, stale or repeated attempt")
        candidate = candidates[attempt]
        if (candidate.get("status") != "interrupted"
                or candidate.get("source_incumbent_version") != version
                or (event["operation_kind"] == "initial_fit") != (candidate.get("source_cell_id") is None)):
            raise ValueError("Interrupted fit disagrees with its candidate or incumbent version")
        return attempt
    if attempt is not None:
        raise ValueError("Interrupted non-fit operation must not reference a candidate")
    return last_attempt


def _verify_incumbent_history(candidates: list, events: list, n: int) -> tuple:
    """Find every strict improvement in attempt order then check the event log."""
    if not isinstance(candidates, list) or not isinstance(events, list):
        raise ValueError("Candidate attempts and events must be lists")
    attempted, old_incumbents, updates = set(), [], []
    incumbent, feasible_count = None, 0
    for attempt, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError("Candidate attempt must be an object")
        mapping = _permutation(candidate.get("mapping_columns"), n, "Candidate mapping")
        source_version = candidate.get("source_incumbent_version")
        if (type(candidate.get("attempt_id")) is not int or candidate["attempt_id"] != attempt
                or mapping in attempted or type(source_version) is not int or source_version != len(updates)
                or candidate.get("status") not in {"interrupted", "failed", "no_pose", "infeasible_pose", "feasible"}):
            raise ValueError("Candidate attempt identity, status or source version is invalid")
        attempted.add(mapping)
        _mapping_ids(candidate, n)
        if candidate["status"] != "feasible":
            continue
        fresh = candidate.get("fresh_input_replay")
        upper = candidate.get("upper_J")
        if (not isinstance(fresh, dict) or fresh.get("status") != "passed"
                or _binary_fraction(upper, "Candidate objective") < 0):
            raise ValueError("Feasible candidate lacks a successful fresh-input upper bound")
        feasible_count += 1
        if incumbent is None or upper < incumbent["upper_J"]:
            old_incumbents.append(incumbent)
            incumbent = {"attempt_id": attempt, "mapping_columns": list(mapping), "upper_J": upper}
            updates.append({"kind": "incumbent_update", "attempt_id": attempt, "mapping_changed": True,
                            "incumbent_version": len(old_incumbents), "upper_J": upper})

    version, last_attempt = 0, -1
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Route event must be an object")
        if event.get("kind") == "interrupted_operation":
            last_attempt = _verify_interruption(event, candidates, version, last_attempt)
            continue
        if (version == len(updates) or canonical_hash(event) != canonical_hash(updates[version])
                or event["attempt_id"] <= last_attempt):
            raise ValueError("Incumbent update event chain is inconsistent or non-improving")
        version += 1
        last_attempt = event["attempt_id"]
    if version != len(updates):
        raise ValueError("Incumbent update event chain is incomplete")
    return incumbent, old_incumbents, feasible_count


def verify_method_route(run_dir: Path, *, expected_input_sha256: str,
                        expected_source_hash: str, expected_artifact_hashes: dict,
                        expected_method: str, expected_task_sha256: str | None = None,
                        expected_config: dict | None = None) -> dict:
    """Bind a method route and reconstruct its complete incumbent/epoch history.

    ``expected_config``, when supplied, is the complete registered ``asdict``
    configuration. No solver configuration class or session state is imported.
    A final route without an incumbent raises ``ValueError``.
    """
    if expected_method not in BOUND_METHODS:
        raise ValueError("Unknown expected bound method")
    run_dir = Path(run_dir)
    if not isinstance(expected_artifact_hashes, dict) or not _REQUIRED_ARTIFACTS <= expected_artifact_hashes.keys():
        raise ValueError("Registration must bind all four route checkpoint/publication artifacts")
    hashes = dict(expected_artifact_hashes)
    checkpoint = _read_artifact(run_dir, "checkpoint.json", hashes)
    summary = _read_artifact(run_dir, "summary.json", hashes)
    state, semantic = checkpoint["state"], checkpoint["semantic"]
    config = semantic.get("config")
    if (not isinstance(config, dict) or config.get("bound_method") != expected_method
            or config.get("method_session_version") != METHOD_SESSION_VERSION):
        raise ValueError("Frozen route method/config semantic version mismatch")
    if expected_config is not None and canonical_hash(config) != canonical_hash(expected_config):
        raise ValueError("Frozen route config differs from the complete registered configuration")
    if any(record.get("schema_version") != _SESSION_SCHEMA for record in (checkpoint, semantic, summary)):
        raise ValueError("Frozen route checkpoint/semantic/summary schema mismatch")
    if (canonical_hash(state) != checkpoint.get("state_hash")
            or canonical_hash(semantic) != checkpoint.get("semantic_hash")
            or canonical_hash(checkpoint["source_files"]) != expected_source_hash
            or semantic.get("source_hash") != expected_source_hash
            or summary.get("source_hash") != expected_source_hash
            or semantic.get("input_hash") != expected_input_sha256
            or summary.get("input_hash") != expected_input_sha256
            or summary.get("semantic_hash") != checkpoint["semantic_hash"]):
        raise ValueError("Frozen checkpoint hash, source closure or input identity mismatch")
    if (summary.get("task_sha256") != semantic.get("task_sha256")
            or (expected_task_sha256 is not None and semantic.get("task_sha256") != expected_task_sha256)):
        raise ValueError("Frozen route task identity mismatch")
    if (semantic.get("pruning") is not False or semantic.get("confirmation_policy") != "candidate_only"
            or summary.get("confirmation_policy") != "candidate_only"
            or summary.get("confirmed_match") is not False or summary.get("interval_certified") is not False
            or summary.get("pruned_count") != 0 or summary.get("proven_count") != 0
            or any(summary.get(key, False) is not False for key in
                   ("pruning", "coverage_closed", "formal_bound_validity_established"))):
        raise ValueError("Frozen numeric route overstates proof or confirmation")
    scale_bits = config.get("scale_bits")
    if (type(scale_bits) is not int or not 0 <= scale_bits <= 64
            or _binary_fraction(config.get("v_floor"), "Variance floor") <= 0):
        raise ValueError("Invalid route quantization scale or variance floor")

    publications = state.get("published_artifacts")
    if not isinstance(publications, dict) or not _PUBLICATIONS <= publications.keys():
        raise ValueError("Checkpoint must bind every published ledger and summary")
    for name, digest in publications.items():
        if name not in hashes or digest != hashes[name]:
            raise ValueError("Frozen publication differs from its registered checkpoint digest")
    for field, name in (("cell_ledger_sha256", "cells.jsonl"), ("candidate_ledger_sha256", "candidates.json")):
        if summary.get(field) != hashes[name]:
            raise ValueError("Published summary ledger digest mismatch")
    ledger = _read_artifact(run_dir, "cells.jsonl", hashes)
    by_id = {row["cell_id"]: row for row in ledger}
    candidates = _read_artifact(run_dir, "candidates.json", hashes)
    if (len(by_id) != len(ledger) or canonical_hash(by_id) != canonical_hash(state["nodes"])
            or canonical_hash(candidates) != canonical_hash(state["candidates"])):
        raise ValueError("Published node/candidate ledger differs from checkpoint state")
    n, version = state.get("n"), state.get("incumbent_version")
    if type(n) is not int or not 5 <= n <= 8:
        raise ValueError("Frozen checkpoint has an invalid core track count")
    if type(version) is not int or version < 1 or state.get("incumbent") is None:
        raise ValueError("Frozen route has no final incumbent")
    if (state.get("pending_operation") is not None or summary.get("incumbent") != state["incumbent"]
            or type(summary.get("incumbent_version")) is not int
            or summary["incumbent_version"] != version):
        raise ValueError("Frozen route incumbent/version or pending operation is inconsistent")
    incumbent, old_incumbents, feasible_count = _verify_incumbent_history(candidates, state.get("events"), n)
    if len(old_incumbents) != version or canonical_hash(incumbent) != canonical_hash(state["incumbent"]):
        raise ValueError("Final incumbent differs from reconstructed event chain")
    if (canonical_hash(summary.get("incumbent_updates")) != canonical_hash(state["events"])
            or summary.get("candidate_fits") != len(candidates)
            or summary.get("feasible_upper_bounds") != feasible_count):
        raise ValueError("Published event/attempt counts disagree")

    archives = state.get("archives")
    if not isinstance(archives, list) or len(archives) != version:
        raise ValueError("Incumbent version sequence has missing archived trees")
    archived_results, epoch_nodes, archive_names = [], [], set()
    for old_version, (record, old_incumbent) in enumerate(zip(archives, old_incumbents, strict=True)):
        name = record["file"]
        if not isinstance(name, str):
            raise ValueError("Archive must have a relative file name")
        relative = Path(name)
        if (len(relative.parts) < 2 or relative.parts[0] != "epochs" or name in archive_names
                or name not in hashes or record.get("sha256") != hashes[name]
                or type(record.get("incumbent_version")) is not int or record["incumbent_version"] != old_version):
            raise ValueError("Archive path/version or registered digest mismatch")
        archive_names.add(name)
        archive = _read_artifact(run_dir, name, hashes)
        if (type(archive.get("incumbent_version")) is not int or archive["incumbent_version"] != old_version
                or canonical_hash(archive.get("incumbent")) != canonical_hash(old_incumbent)):
            raise ValueError("Archived incumbent differs from the event chain")
        old_mapping = None if old_incumbent is None else tuple(old_incumbent["mapping_columns"])
        tree = verify_coverage_tree(archive["nodes"], expected_version=old_version,
                                    incumbent_mapping=old_mapping, expected_n=n)
        _verify_method_nodes(archive["nodes"], expected_method)
        verify_coverage_metadata(archive["coverage"], tree)
        verify_coverage_metadata(record["coverage"], tree)
        epoch_nodes.append(archive["nodes"])
        archived_results.append({"incumbent_version": old_version, "file": name,
                                 "sha256": record["sha256"], "tree": tree})
    current_mapping = tuple(incumbent["mapping_columns"])
    current = verify_coverage_tree(state["nodes"], expected_version=version,
                                   incumbent_mapping=current_mapping, expected_n=n)
    _verify_method_nodes(state["nodes"], expected_method)
    verify_coverage_metadata(summary, current)
    epoch_nodes.append(state["nodes"])
    for candidate in candidates:
        source = candidate.get("source_cell_id")
        if source is not None and source not in epoch_nodes[candidate["source_incumbent_version"]]:
            raise ValueError("Candidate references a missing source cell in its incumbent epoch")
    total_nodes = sum(len(nodes) for nodes in epoch_nodes)
    if (summary.get("archived_epochs") != archives or type(state.get("total_created_nodes")) is not int
            or state["total_created_nodes"] != total_nodes or summary.get("total_created_nodes") != total_nodes):
        raise ValueError("Current and archived total node count does not reconcile")
    if "max_nodes" in config and total_nodes > config["max_nodes"]:
        raise ValueError("Cumulative created nodes exceed the registered budget")
    if "max_new_mapping_refines" in config and len(candidates) > config["max_new_mapping_refines"]:
        raise ValueError("Candidate attempts exceed the registered budget")
    selected = candidates[incumbent["attempt_id"]]
    if summary.get("pose") != selected.get("pose") or summary.get("predicted_mapping") != selected["mapping_ids"]:
        raise ValueError("Published final pose/IDs differ from the incumbent")
    _verify_artifacts(run_dir, hashes)
    return {"checkpoint": checkpoint, "summary": summary, "current_tree": current,
            "archived_trees": archived_results, "all_epoch_tree_count": len(epoch_nodes),
            "all_epoch_node_count": total_nodes, "incumbent_mapping": current_mapping,
            "incumbent_candidate": selected, "bound_method": expected_method,
            "method_session_version": METHOD_SESSION_VERSION,
            "interrupted_operation_count": sum(e["kind"] == "interrupted_operation" for e in state["events"])}


def _fraction_record(value: Fraction) -> dict:
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def _leaf_identity(cell: dict, incumbent_mapping, *, bound_method, v_floor, scale_bits,
                   sqrt_bits, expected_input_sha256) -> dict:
    if bound_method not in BOUND_METHODS:
        raise ValueError("Unknown bound method")
    if type(scale_bits) is not int or not 0 <= scale_bits <= 64:
        raise ValueError("scale_bits must be an integer in [0,64]")
    if type(sqrt_bits) is not int or not 64 <= sqrt_bits <= 4096:
        raise ValueError("sqrt_bits must be an integer in [64,4096]")
    floor = _binary_fraction(v_floor, "v_floor")
    if floor <= 0:
        raise ValueError("v_floor must be positive")
    _cell_fractions(cell)
    version = cell.get("incumbent_version")
    if not isinstance(cell.get("cell_id"), str) or type(version) is not int or version < 1:
        raise ValueError("Replay cell must have an ID and a positive incumbent version")
    if (cell.get("bound_status") == "numerical_bound_only"
            and (cell.get("bound_method") != bound_method or cell.get("bound_revision") != METHOD_SESSION_VERSION)):
        raise ValueError("Replay cell bound method or revision mismatch")
    mapping = _permutation(list(incumbent_mapping), len(incumbent_mapping), "Replay incumbent mapping")
    geometry = {key: cell[key] for key in _GEOMETRY_KEYS}
    return {"cell_id": cell["cell_id"], "cell": geometry,
            "cell_geometry_sha256": canonical_hash(geometry), "incumbent_version": version,
            "incumbent_mapping_columns": list(mapping), "input_sha256": expected_input_sha256,
            "bound_method": bound_method, "bound_revision": METHOD_SESSION_VERSION,
            "v_floor_exact": _fraction_record(floor), "scale_bits": scale_bits, "sqrt_bits": sqrt_bits}


def replay_method_leaf(scene: JointCornerScene | DyadicPublicScene, public_path: Path,
                       cell: dict, incumbent_mapping, *, bound_method: str, v_floor: float,
                       scale_bits: int, sqrt_bits: int, expected_input_sha256: str) -> dict:
    """Replay one box against its final incumbent, with a conservative arithmetic fallback."""
    identity = _leaf_identity(cell, incumbent_mapping, bound_method=bound_method, v_floor=v_floor,
                              scale_bits=scale_bits, sqrt_bits=sqrt_bits,
                              expected_input_sha256=expected_input_sha256)
    public_path = Path(public_path)
    if (not isinstance(scene, DyadicPublicScene) or scene.scene["input_sha256"] != expected_input_sha256
            or public_path.resolve() != scene.path.resolve() or len(incumbent_mapping) != scene.scene["n"]
            or sha256_file(public_path) != expected_input_sha256):
        raise ValueError("Leaf public input/hash/mapping differs from the validated scene")
    if bound_method == "joint_b1_v2" and not isinstance(scene, JointCornerScene):
        raise ValueError("Joint leaf replay requires a JointCornerScene")
    complete = True
    try:
        if bound_method == "b0_b1_v1":
            result = replay_leaf_bound(
                scene, public_path, cell, tuple(incumbent_mapping), scale_bits=scale_bits,
                v_floor=v_floor, sqrt_bits=sqrt_bits, expected_input_sha256=expected_input_sha256)
            ordinary, competition = result["ordinary_lower_integer"], result["competition_lower_integer"]
            method = result["method"]
            evidence = {key: result[key] for key in ("zero_corner_witness", "exact") if key in result}
        else:
            witness = scene.zero_witness(cell, incumbent_mapping, v_floor=v_floor, scale_bits=scale_bits)
            evidence = {"zero_corner_witness": witness}
            if witness["local_competition_exact_zero"]:
                ordinary, competition = 0, 0
                method = "exact_dyadic_joint_zero_corner_v1"
            else:
                chart, axis, sign, lower, upper = _cell_fractions(cell)
                expected_identity = JointCellIdentity(expected_input_sha256, chart, axis, sign,
                                                       lower, upper, _binary_fraction(v_floor, "v_floor"), sqrt_bits)
                exact = replay_joint_cell(public_path, cell, v_floor=v_floor, sqrt_bits=sqrt_bits,
                                           expected_input_sha256=expected_input_sha256,
                                           expected_identity=expected_identity)
                if exact.identity != expected_identity:
                    raise ValueError("Joint replay returned a different input/cell/floor/precision identity")
                edges = exact.edge_lower
                if (len(edges) != scene.scene["n"] or any(len(row) != scene.scene["n"] for row in edges)
                        or any(isinstance(value, bool) or not isinstance(value, (int, Fraction)) or value < 0
                               for row in edges for value in row)):
                    raise ValueError("Joint replay returned an invalid rational edge matrix")
                costs = [[int(value * (1 << scale_bits)) for value in row] for row in edges]
                all_assignment = assignment_dp(costs)
                competing_assignment = assignment_dp(costs, exclude_mapping=tuple(incumbent_mapping))
                if not all_assignment["feasible"] or not competing_assignment["feasible"]:
                    raise ValueError("Complete finite joint matrix has no assignment")
                ordinary, competition = all_assignment["integer_cost"], competing_assignment["integer_cost"]
                method = "joint_b1_exact_cell_v2"
                evidence["exact"] = {"identity": exact.identity.record(), "joint_edge_integer": costs,
                                     "edge_lower_exact": [[_fraction_record(Fraction(v)) for v in row] for row in edges],
                                     "ordinary": all_assignment, "competition": competing_assignment}
    except ArithmeticError as exc:
        ordinary, competition = 0, 0
        method, complete = "conservative_arithmetic_zero", False
        evidence = {"reason": str(exc), "error_type": type(exc).__name__}
    if sha256_file(public_path) != expected_input_sha256:
        raise ValueError("Public input changed during method leaf replay")
    if type(ordinary) is not int or type(competition) is not int or not 0 <= ordinary <= competition:
        raise ValueError("Invalid exact ordinary/competition lower bound")
    route_lower = cell.get("lower_comp_integer")
    return {**identity, "method": method, "ordinary_lower_integer": ordinary,
            "competition_lower_integer": competition, "evidence": evidence, "replay_complete": complete,
            "route_numeric_competition_lower_integer": route_lower,
            "safe_minus_route_numeric_competition_integer": None if route_lower is None else competition-route_lower,
            "confirmation_policy": "candidate_only", **_FALSE_FLAGS}


def replay_method_coverage(public_path: Path, run_dir: Path, *, expected_input_sha256: str,
                           expected_source_hash: str, expected_artifact_hashes: dict,
                           expected_method: str, expected_task_sha256: str | None = None,
                           expected_config: dict | None = None, deadline: float | None = None,
                           sqrt_bits: int = 192) -> dict:
    """Return JSON-serializable route, root, leaf and candidate evidence without writes.

    ``deadline`` is an absolute monotonic timestamp checked around each replay.
    Roots and final leaves always have records, including zero-valued unfinished
    records. ``methods`` counts final-leaf methods and ``root_methods`` counts
    root methods. A missing feasible candidate leaves the exact gap as ``None``.
    """
    started = time.monotonic()
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                                 or not math.isfinite(deadline)):
        raise ValueError("deadline must be a finite absolute monotonic timestamp")
    if type(sqrt_bits) is not int or not 64 <= sqrt_bits <= 4096:
        raise ValueError("sqrt_bits must be an integer in [64,4096]")
    public_path, run_dir = Path(public_path), Path(run_dir)
    hashes = dict(expected_artifact_hashes)
    route = verify_method_route(
        run_dir, expected_input_sha256=expected_input_sha256, expected_source_hash=expected_source_hash,
        expected_artifact_hashes=hashes, expected_method=expected_method,
        expected_task_sha256=expected_task_sha256, expected_config=expected_config)
    if sha256_file(public_path) != expected_input_sha256:
        raise ValueError("Public input hash differs from the frozen route input")
    state, config = route["checkpoint"]["state"], route["checkpoint"]["semantic"]["config"]
    mapping, candidate = route["incumbent_mapping"], route["incumbent_candidate"]
    version = state["incumbent_version"]
    expired = deadline is not None and time.monotonic() >= deadline
    candidate_identity = {"candidate_sha256": canonical_hash(candidate), "attempt_id": candidate["attempt_id"],
                          "incumbent_version": version, "input_sha256": expected_input_sha256}
    candidate_result = {"status": "deadline_unprocessed", "objective_upper_bound_proved": False,
                        "positive_depth_proved": False, "feasible_upper_bound_proved": False,
                        "replay_complete": False, **candidate_identity, **_FALSE_FLAGS}
    if not expired:
        try:
            pose = candidate["pose"]
            quaternion = propose_quaternion(pose["R"])
            exact = replay_candidate(public_path, candidate["mapping_ids"], quaternion, pose["t"],
                                     v_floor=config["v_floor"], sqrt_bits=sqrt_bits,
                                     retry_sqrt_bits=max(384, sqrt_bits),
                                     expected_input_sha256=expected_input_sha256)
            if (exact["input_sha256"] != expected_input_sha256 or exact["n"] != state["n"]
                    or exact["mapping_columns"] != list(mapping) or exact["mapping_ids"] != candidate["mapping_ids"]):
                raise ValueError("Exact candidate replay differs from the final incumbent identity")
            candidate_result = {**exact, **candidate_identity, "replay_complete": True}
        except ArithmeticError as exc:
            candidate_result.update(status="NUMERICAL_UNCERTAIN", reason=str(exc), error_type=type(exc).__name__)
        expired = deadline is not None and time.monotonic() >= deadline
        if expired:
            candidate_result.update(status="deadline_exceeded", replay_complete=False,
                                    objective_upper_bound_proved=False, positive_depth_proved=False,
                                    feasible_upper_bound_proved=False)
    candidate_feasible = (candidate_result["status"] == "passed" and candidate_result["replay_complete"]
                          and candidate_result["objective_upper_bound_proved"] is True
                          and candidate_result["positive_depth_proved"] is True
                          and candidate_result["feasible_upper_bound_proved"] is True)
    scene = None
    identity_args = dict(bound_method=expected_method, v_floor=config["v_floor"],
                         scale_bits=config["scale_bits"], sqrt_bits=sqrt_bits,
                         expected_input_sha256=expected_input_sha256)
    root_ids = sorted(key for key, cell in state["nodes"].items() if cell["parent_id"] is None)
    leaf_ids = route["current_tree"]["coverage_frontier_ids"]
    root_records, leaf_records, cache = [], [], {}
    for ids, records in ((root_ids, root_records), (leaf_ids, leaf_records)):
        for cell_id in ids:
            cell = state["nodes"][cell_id]
            expired = expired or (deadline is not None and time.monotonic() >= deadline)
            replay_seconds, cache_reused = 0., False
            if not expired and scene is None:
                scene = (JointCornerScene(public_path, expected_input_sha256=expected_input_sha256)
                         if expected_method == "joint_b1_v2" else
                         DyadicPublicScene(public_path, expected_input_sha256=expected_input_sha256, sqrt_bits=sqrt_bits))
                if scene.scene["n"] != state["n"]:
                    raise ValueError("Public input track count differs from the route")
                expected_ids = [[a, scene.scene["ids_b"][j]] for a, j in zip(scene.scene["ids_a"], mapping, strict=True)]
                if candidate["mapping_ids"] != expected_ids:
                    raise ValueError("Final incumbent ID pairs differ from the public input")
                expired = deadline is not None and time.monotonic() >= deadline
            if not expired:
                if cell_id in cache:
                    record = cache[cell_id]
                    cache_reused = True
                else:
                    cell_started = time.monotonic()
                    record = replay_method_leaf(scene, public_path, cell, mapping, **identity_args)
                    replay_seconds = time.monotonic() - cell_started
                    cache[cell_id] = record
                expired = deadline is not None and time.monotonic() >= deadline
            if expired:
                record = {**_leaf_identity(cell, mapping, **identity_args), "method": "deadline_unprocessed_zero",
                          "ordinary_lower_integer": 0, "competition_lower_integer": 0,
                          "evidence": {"reason": "monotonic_deadline_reached"}, "replay_complete": False,
                          "confirmation_policy": "candidate_only", **_FALSE_FLAGS}
            records.append({**record, "replay_seconds": replay_seconds, "cache_reused": cache_reused})
    _verify_artifacts(run_dir, hashes)
    if sha256_file(public_path) != expected_input_sha256:
        raise ValueError("Public input changed during method coverage replay")
    expired = expired or (deadline is not None and time.monotonic() >= deadline)
    unprocessed_leaves = [record["cell_id"] for record in leaf_records if not record["replay_complete"]]
    unprocessed_roots = [record["cell_id"] for record in root_records if not record["replay_complete"]]
    minimum = min(record["competition_lower_integer"] for record in leaf_records)
    if expired:
        minimum = 0
    gap = None
    if candidate_feasible:
        upper = candidate_result["J_interval"]["upper"]
        upper_exact = Fraction(int(upper["numerator"]), int(upper["denominator"]))
        if upper_exact < 0:
            raise ValueError("Exact candidate objective upper bound must be nonnegative")
        gap = _fraction_record(Fraction(minimum, 1 << config["scale_bits"])-upper_exact)
    metadata = {key: route[key] for key in ("summary", "current_tree", "archived_trees", "all_epoch_tree_count",
                                          "all_epoch_node_count", "interrupted_operation_count")}
    return {"schema_version": "tca-method-coverage-replay-v1", "input_sha256": expected_input_sha256,
            "source_hash": expected_source_hash, "bound_method": expected_method,
            "method_session_version": METHOD_SESSION_VERSION, "config": config,
            "task_sha256": route["checkpoint"]["semantic"].get("task_sha256"),
            "route": metadata, "incumbent_version": version, "incumbent_mapping_columns": list(mapping),
            "root_records": root_records, "leaf_records": leaf_records, "candidate_replay": candidate_result,
            "methods": dict(Counter(record["method"] for record in leaf_records)),
            "root_methods": dict(Counter(record["method"] for record in root_records)),
            "root_count": len(root_records), "leaf_count": len(leaf_records),
            "replayed_root_count": len(root_records)-len(unprocessed_roots),
            "replayed_leaf_count": len(leaf_records)-len(unprocessed_leaves),
            "minimum_competition_lower_integer": minimum,
            "minimum_competition_lower_exact": _fraction_record(Fraction(minimum, 1 << config["scale_bits"])),
            "competition_gap_lower_exact": gap, "feasible_upper_bound_proved": candidate_feasible,
            "coverage_replay_complete": not expired and not unprocessed_leaves and not unprocessed_roots and candidate_feasible,
            "leaf_replay_complete": not unprocessed_leaves and not expired,
            "unprocessed_leaf_ids": unprocessed_leaves, "unprocessed_root_ids": unprocessed_roots,
            "deadline": deadline, "deadline_reached": expired, "elapsed_seconds": time.monotonic()-started,
            "confirmation_policy": "candidate_only", **_FALSE_FLAGS}
