from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dualstar.evaluation import joint_coverage_replay as replay
from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.evaluation.exact_coverage_replay import (
    DyadicPublicScene, canonical_hash, sha256_file, verify_coverage_tree,
)
from dualstar.evaluation.exact_joint_bound import replay_joint_cell
from dualstar.evaluation.joint_zero_witness import JointCornerScene


METHOD = "joint_b1_v2"
VERSION = "tca-method-coverage-search-v1"
SCHEMA = "tca-persistent-numeric-search-v1"
MAPPING = tuple(range(5))


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")


def _public(path, kind="feasible", k=2):
    rows = []
    for epoch in range(k):
        for camera, offset in (("A", 0), ("B", 100)):
            for index in range(5):
                if kind == "competition_only":
                    u = (-1)**epoch * (index-2)/8
                    vector = [0., u, 1.] if camera == "A" else [1., .5+u, 1.]
                    scale = round(2**40 / math.sqrt(sum(v*v for v in vector))) / 2**40
                    vector = [v*scale for v in vector]
                elif kind == "zero_fallback":
                    vector = [0., 0., 1.]
                else:
                    vector = [0., 1., 0.] if camera == "A" else [1., 0., 0.]
                rows.append({"epoch": epoch, "camera": camera, "tracklet": offset+index,
                             "bearing": vector, "sigma_rad": .1, "frame_time_s": float(epoch)})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _roots(version, mapping=None, method=METHOD):
    nodes = {}
    for rotation in range(4):
        for axis in range(3):
            for sign in (-1, 1):
                cell_id = f"r{rotation}_t{axis}_{sign:+d}"
                node = {"cell_id": cell_id, "parent_id": None, "depth": 0,
                        "rotation_chart": rotation, "translation_axis": axis, "translation_sign": sign,
                        "lower": [-1.]*5, "upper": [1.]*5, "children": [], "status": "active",
                        "incumbent_version": version, "competition_incumbent_version": None,
                        "lower_all_integer": 0, "lower_comp_integer": None, "competing_mapping": None,
                        "bound_status": "not_evaluated", "precision_mode": "prototype_float64",
                        "interval_certified": False}
                if mapping is not None:
                    node.update(bound_status="numerical_bound_only", bound_method=method, bound_revision=VERSION,
                                competition_incumbent_version=version, lower_comp_integer=0,
                                competing_mapping=[1, 0, 2, 3, 4])
                nodes[cell_id] = node
    return nodes


def _split(nodes, root_id="r0_t0_-1"):
    parent = nodes[root_id]
    parent.update(status="split", children=[root_id+"d00", root_id+"d01"])
    for side, cell_id in enumerate(parent["children"]):
        child = deepcopy(parent)
        child.update(cell_id=cell_id, parent_id=root_id, depth=1, children=[], status="active")
        child["upper" if side == 0 else "lower"][0] = 0.
        if side == 0:
            child.update(bound_status="not_evaluated", lower_all_integer=0, lower_comp_integer=None,
                         competing_mapping=None, competition_incumbent_version=None)
            child.pop("bound_method")
            child.pop("bound_revision")
        else:
            child["status"] = "unresolved"
        nodes[cell_id] = child


def _save(case):
    checkpoint = case.checkpoint
    state, semantic = checkpoint["state"], checkpoint["semantic"]
    for record, archive in zip(state["archives"], case.archives, strict=True):
        _write_json(case.run_dir / record["file"], archive)
        record["sha256"] = sha256_file(case.run_dir / record["file"])
    (case.run_dir / "cells.jsonl").write_text("".join(json.dumps(row) + "\n" for row in state["nodes"].values()))
    _write_json(case.run_dir / "candidates.json", state["candidates"])
    case.summary.update(semantic_hash=canonical_hash(semantic), archived_epochs=deepcopy(state["archives"]),
                        incumbent_updates=deepcopy(state["events"]), candidate_fits=len(state["candidates"]),
                        feasible_upper_bounds=sum(c["status"] == "feasible" for c in state["candidates"]),
                        cell_ledger_sha256=sha256_file(case.run_dir / "cells.jsonl"),
                        candidate_ledger_sha256=sha256_file(case.run_dir / "candidates.json"))
    _write_json(case.run_dir / "summary.json", case.summary)
    state["published_artifacts"] = {name: sha256_file(case.run_dir / name) for name in
                                    ("cells.jsonl", "candidates.json", "summary.json")}
    checkpoint.update(state_hash=canonical_hash(state), semantic_hash=canonical_hash(semantic))
    _write_json(case.run_dir / "checkpoint.json", checkpoint)
    case.hashes = {name: sha256_file(case.run_dir / name) for name in
                   ("cells.jsonl", "candidates.json", "summary.json", "checkpoint.json")}
    case.hashes.update({record["file"]: record["sha256"] for record in state["archives"]})


def _route(tmp_path, method=METHOD):
    public = _public(tmp_path / "public.jsonl")
    run_dir = tmp_path / "route"
    run_dir.mkdir()
    input_hash = sha256_file(public)
    source_files = {"search/joint_session.py": hashlib.sha256(b"synthetic frozen closure").hexdigest()}
    source_hash = canonical_hash(source_files)
    config = {"max_seconds": 60., "max_nodes": 256, "min_halfwidth": 2.**-8,
              "max_new_mapping_refines": 64, "initial_mapping_limit": 8, "initial_budget_fraction": .20,
              "refine_depth_stride": 5, "seed": 20261117, "five_point_subsets": 1, "max_nfev": 200,
              "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10, "v_floor": 1e-24, "scale_bits": 32,
              "normalization_tolerance": 1e-8, "max_rss_mib": 2048, "checkpoint_every": 16,
              "zero_bound_depth_stride": 0, "bound_method": method, "method_session_version": VERSION}
    pose = {"R": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], "t": [.6, -.8, 0.]}
    candidate = {"attempt_id": 0, "mapping_columns": list(MAPPING),
                 "mapping_ids": [[i, 100+i] for i in range(5)], "status": "feasible",
                 "upper_J": 1., "J": 1., "q": 0., "pose": pose,
                 "source_incumbent_version": 0, "source_cell_id": None,
                 "fresh_input_replay": {"status": "passed"}}
    incumbent = {key: candidate[key] for key in ("attempt_id", "mapping_columns", "upper_J")}
    archive_nodes = _roots(0, method=method)
    archive_coverage = verify_coverage_tree(archive_nodes, expected_version=0, incumbent_mapping=None, expected_n=5)
    archive = {"incumbent_version": 0, "incumbent": None, "nodes": archive_nodes, "coverage": archive_coverage}
    nodes = _roots(1, MAPPING, method)
    _split(nodes)
    coverage = verify_coverage_tree(nodes, expected_version=1, incumbent_mapping=MAPPING, expected_n=5)
    state = {"n": 5, "nodes": nodes, "incumbent": incumbent, "incumbent_version": 1,
             "candidates": [candidate], "archives": [{"file": "epochs/0000.json", "sha256": "filled",
                                                       "incumbent_version": 0, "coverage": archive_coverage}],
             "events": [{"kind": "incumbent_update", "attempt_id": 0, "incumbent_version": 1,
                         "mapping_changed": True, "upper_J": 1.}],
             "pending_operation": None, "total_created_nodes": 50, "published_artifacts": {}}
    semantic = {"schema_version": SCHEMA, "input_hash": input_hash, "source_hash": source_hash,
                "task_sha256": "registered-task", "config": config, "pruning": False,
                "confirmation_policy": "candidate_only"}
    summary = {**coverage, "schema_version": SCHEMA, "input_hash": input_hash, "source_hash": source_hash,
               "task_sha256": "registered-task", "incumbent": incumbent, "incumbent_version": 1,
               "pose": pose, "predicted_mapping": candidate["mapping_ids"], "total_created_nodes": 50,
               "confirmation_policy": "candidate_only", "confirmed_match": False}
    checkpoint = {"schema_version": SCHEMA, "state": state, "semantic": semantic, "source_files": source_files}
    case = SimpleNamespace(public=public, run_dir=run_dir, method=method, input_hash=input_hash,
                           source_hash=source_hash, config=deepcopy(config), checkpoint=checkpoint,
                           summary=summary, archives=[archive])
    _save(case)
    return case


def _kwargs(case):
    return {"expected_input_sha256": case.input_hash, "expected_source_hash": case.source_hash,
            "expected_artifact_hashes": case.hashes, "expected_method": case.method,
            "expected_task_sha256": "registered-task", "expected_config": case.config}


def _local_cell():
    return {"cell_id": "local", "incumbent_version": 1, "rotation_chart": 0,
            "translation_axis": 0, "translation_sign": 1,
            "lower": [-1/64, -1/64, -1/64, 0., -1/64],
            "upper": [1/64, 1/64, 1/64, 1., 1/64]}


def _leaf(scene, path, cell, method=METHOD, **changes):
    kwargs = {"bound_method": method, "v_floor": 1e-24, "scale_bits": 32, "sqrt_bits": 192,
              "expected_input_sha256": sha256_file(path)}
    kwargs.update(changes)
    return replay.replay_method_leaf(scene, path, cell, MAPPING, **kwargs)


@pytest.mark.parametrize("method", replay.BOUND_METHODS)
def test_verifies_both_methods_and_every_epoch_with_an_unevaluated_leaf(tmp_path, method):
    case = _route(tmp_path, method)
    result = replay.verify_method_route(case.run_dir, **_kwargs(case))
    assert result["current_tree"]["root_count"] == 24
    assert result["current_tree"]["frontier_count"] == 25
    assert result["all_epoch_tree_count"] == 2 and result["all_epoch_node_count"] == 50
    assert result["incumbent_mapping"] == MAPPING
    assert result["archived_trees"][0]["tree"]["node_count"] == 24


@pytest.mark.parametrize("change", ["method", "version", "schema", "input", "source", "task", "config", "config_type", "config_extra"])
def test_rejects_mismatched_registered_identity_and_full_config(tmp_path, change):
    case = _route(tmp_path)
    kwargs = _kwargs(case)
    if change == "method":
        kwargs["expected_method"] = "b0_b1_v1"
    elif change == "version":
        case.checkpoint["semantic"]["config"]["method_session_version"] = "old-version"
        _save(case)
    elif change == "schema":
        case.checkpoint["semantic"]["schema_version"] = "other-schema"
        _save(case)
    elif change == "config":
        kwargs["expected_config"] = {**case.config, "v_floor": 1e-12}
    elif change == "config_type":
        kwargs["expected_config"] = {**case.config, "scale_bits": 32.}
    elif change == "config_extra":
        kwargs["expected_config"] = {**case.config, "extra": 1}
    else:
        kwargs[{"input": "expected_input_sha256", "source": "expected_source_hash", "task": "expected_task_sha256"}[change]] = "mismatch"
    kwargs["expected_artifact_hashes"] = case.hashes
    with pytest.raises(ValueError):
        replay.verify_method_route(case.run_dir, **kwargs)


@pytest.mark.parametrize("change", ["root", "leaf", "old_incumbent", "method", "revision", "archive_root", "archive_method", "total", "candidate_ids", "chain"])
def test_rejects_rehashed_structural_and_incumbent_tampering(tmp_path, change):
    case = _route(tmp_path)
    state = case.checkpoint["state"]
    if change == "root":
        del state["nodes"]["r1_t0_-1"]
    elif change == "leaf":
        del state["nodes"]["r0_t0_-1d00"]
    elif change == "old_incumbent":
        state["nodes"]["r0_t0_-1d01"]["competition_incumbent_version"] = 0
    elif change == "method":
        state["nodes"]["r0_t0_-1"]["bound_method"] = "b0_b1_v1"
    elif change == "revision":
        state["nodes"]["r0_t0_-1"]["bound_revision"] = "old"
    elif change == "archive_root":
        del case.archives[0]["nodes"]["r1_t0_-1"]
    elif change == "archive_method":
        node = case.archives[0]["nodes"]["r1_t0_-1"]
        node.update(bound_status="numerical_bound_only", bound_method="b0_b1_v1", bound_revision=VERSION)
    elif change == "total":
        state["total_created_nodes"] -= 2
    elif change == "candidate_ids":
        state["candidates"][0]["mapping_ids"][0][1] = 101
    else:
        state["events"].clear()
    _save(case)
    with pytest.raises(ValueError):
        replay.verify_method_route(case.run_dir, **_kwargs(case))


@pytest.mark.parametrize("change", ["publication", "archive_registration", "publication_registration", "duplicate_json", "pending", "no_incumbent"])
def test_requires_strict_publications_archives_and_a_final_incumbent(tmp_path, change):
    case = _route(tmp_path)
    if change == "publication":
        (case.run_dir / "cells.jsonl").write_text("{}\n")
    elif change == "archive_registration":
        case.hashes.pop("epochs/0000.json")
    elif change == "publication_registration":
        case.hashes.pop("candidates.json")
    elif change == "duplicate_json":
        path = case.run_dir / "summary.json"
        path.write_text('{"schema_version":"a","schema_version":"b"}\n')
        case.hashes["summary.json"] = sha256_file(path)
    elif change == "pending":
        case.checkpoint["state"]["pending_operation"] = {"kind": "node_step"}
        _save(case)
    else:
        case.checkpoint["state"].update(incumbent=None, incumbent_version=0)
        _save(case)
    with pytest.raises(ValueError):
        replay.verify_method_route(case.run_dir, **_kwargs(case))


def _add_interrupted_fit(case):
    state = case.checkpoint["state"]
    mapping = [1, 0, 2, 3, 4]
    state["candidates"].append({"attempt_id": 1, "mapping_columns": mapping,
                                "mapping_ids": [[i, 100+j] for i, j in enumerate(mapping)],
                                "status": "interrupted", "source_incumbent_version": 1,
                                "source_cell_id": "r0_t0_-1", "fresh_input_replay": None})
    state["events"].append({"kind": "interrupted_operation", "operation_kind": "center_fit",
                            "attempt_id": 1, "reserved_seconds": 2.})


def test_accepts_valid_normalized_interruptions_and_keeps_the_incumbent_chain(tmp_path):
    case = _route(tmp_path)
    events = case.checkpoint["state"]["events"]
    events.insert(0, {"kind": "interrupted_operation", "operation_kind": "initial_ranking",
                      "attempt_id": None, "reserved_seconds": .1})
    events.append({"kind": "interrupted_operation", "operation_kind": "node_step",
                   "attempt_id": None, "reserved_seconds": .2})
    _add_interrupted_fit(case)
    _save(case)
    route = replay.verify_method_route(case.run_dir, **_kwargs(case))
    assert route["interrupted_operation_count"] == 3
    assert route["incumbent_candidate"]["attempt_id"] == 0
    assert route["all_epoch_tree_count"] == 2
    events.pop(1)
    _save(case)
    with pytest.raises(ValueError, match="version|event chain"):
        replay.verify_method_route(case.run_dir, **_kwargs(case))


@pytest.mark.parametrize("change", ["kind", "reservation", "attempt", "epoch", "status", "hidden_update", "duplicate"])
def test_rejects_malformed_interruption_without_hiding_incumbent_updates(tmp_path, change):
    case = _route(tmp_path)
    _add_interrupted_fit(case)
    state = case.checkpoint["state"]
    event = state["events"][-1]
    if change == "kind":
        event["operation_kind"] = "unknown"
    elif change == "reservation":
        event["reserved_seconds"] = -1.
    elif change == "attempt":
        event["attempt_id"] = 100
    elif change == "epoch":
        state["candidates"][1]["source_incumbent_version"] = 0
    elif change == "status":
        state["candidates"][1]["status"] = "failed"
    elif change == "hidden_update":
        event["upper_J"] = 0.
    else:
        state["events"].append(deepcopy(event))
    _save(case)
    with pytest.raises(ValueError):
        replay.verify_method_route(case.run_dir, **_kwargs(case))


@pytest.mark.parametrize("k", [2, 3])
def test_normalized_joint_zero_witness_records_the_exact_leaf_identity(tmp_path, k):
    path = _public(tmp_path / "zero.jsonl", "zero_fallback", k)
    scene = JointCornerScene(path, expected_input_sha256=sha256_file(path))
    cell = _local_cell()
    result = _leaf(scene, path, cell, v_floor=2., scale_bits=24)
    assert result["ordinary_lower_integer"] == result["competition_lower_integer"] == 0
    assert result["method"] == "exact_dyadic_joint_zero_corner_v1"
    assert result["cell_geometry_sha256"] == canonical_hash(result["cell"])
    assert result["incumbent_version"] == 1 and result["incumbent_mapping_columns"] == list(MAPPING)
    assert result["v_floor_exact"] == {"numerator": "2", "denominator": "1"}
    witness = result["evidence"]["zero_corner_witness"]
    assert witness["objective"] == "objective_v1_normalized_binary64_rays"
    assert witness["scale_bits"] == 24 and witness["input_sha256"] == sha256_file(path)
    assert len(witness["edge_witnesses"]["0,0"]["pairs"]) == k*(k-1)//2
    assert result["replay_complete"] and not result["confirmed_match"] and not result["pruning"]


def test_full_rational_joint_local_counterexample_has_positive_competition_and_zero_ordinary(tmp_path):
    path = _public(tmp_path / "competition.jsonl", "competition_only")
    digest = sha256_file(path)
    cell = _local_cell()
    old_scene = DyadicPublicScene(path, expected_input_sha256=digest)
    baseline = _leaf(old_scene, path, cell, "b0_b1_v1")
    scene = JointCornerScene(path, expected_input_sha256=digest)
    joint = _leaf(scene, path, cell)
    assert baseline["competition_lower_integer"] == 0
    assert joint["ordinary_lower_integer"] == 0 < joint["competition_lower_integer"]
    assert joint["method"] == "joint_b1_exact_cell_v2" and joint["replay_complete"]
    evidence = joint["evidence"]["exact"]
    competition = assignment_dp(evidence["joint_edge_integer"], exclude_mapping=MAPPING)
    assert competition["integer_cost"] == joint["competition_lower_integer"]
    assert competition["mapping"] != MAPPING
    assert evidence["identity"]["input_sha256"] == digest
    assert evidence["identity"]["lower_exact"][0] == "-1/64"
    assert not joint["coverage_closed"] and not joint["interval_certified"]
    json.dumps(joint, allow_nan=False)


@pytest.mark.parametrize("error", [ArithmeticError("arithmetic failed"), ValueError("identity mismatch")])
def test_only_arithmetic_failures_receive_a_conservative_zero(tmp_path, monkeypatch, error):
    path = _public(tmp_path / "public.jsonl")
    scene = JointCornerScene(path, expected_input_sha256=sha256_file(path))
    monkeypatch.setattr(scene, "zero_witness", lambda *a, **k: {"local_competition_exact_zero": False})

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(replay, "replay_joint_cell", fail)
    if isinstance(error, ValueError):
        with pytest.raises(ValueError, match="identity mismatch"):
            _leaf(scene, path, _local_cell())
    else:
        result = _leaf(scene, path, _local_cell())
        assert result["ordinary_lower_integer"] == result["competition_lower_integer"] == 0
        assert not result["replay_complete"] and result["evidence"]["reason"] == "arithmetic failed"


def test_arithmetic_failure_cannot_mask_a_changed_public_hash(tmp_path, monkeypatch):
    path = _public(tmp_path / "public.jsonl")
    digest = sha256_file(path)
    scene = JointCornerScene(path, expected_input_sha256=digest)

    def corrupt(*args, **kwargs):
        path.write_text(path.read_text() + "\n")
        raise ArithmeticError("arithmetic failed")

    monkeypatch.setattr(scene, "zero_witness", corrupt)
    with pytest.raises(ValueError, match="changed"):
        _leaf(scene, path, _local_cell(), expected_input_sha256=digest)


def test_joint_result_with_a_different_identity_cannot_be_used(tmp_path, monkeypatch):
    path = _public(tmp_path / "public.jsonl", "competition_only")
    digest = sha256_file(path)
    cell = _local_cell()
    scene = JointCornerScene(path, expected_input_sha256=digest)
    exact = replay_joint_cell(path, cell)
    wrong = replace(exact, identity=replace(exact.identity, v_floor=Fraction(2)))
    monkeypatch.setattr(replay, "replay_joint_cell", lambda *args, **kwargs: wrong)
    with pytest.raises(ValueError, match="identity"):
        _leaf(scene, path, cell)


@pytest.mark.parametrize("method", replay.BOUND_METHODS)
def test_coverage_replays_24_roots_every_final_leaf_and_the_final_candidate(tmp_path, method):
    case = _route(tmp_path, method)
    before = {str(p.relative_to(case.run_dir)): sha256_file(p) for p in case.run_dir.rglob("*") if p.is_file()}
    result = replay.replay_method_coverage(case.public, case.run_dir, **_kwargs(case))
    assert len(result["root_records"]) == 24 and len(result["leaf_records"]) == 25
    assert result["coverage_replay_complete"] and result["leaf_replay_complete"]
    assert result["candidate_replay"]["status"] == "passed" and result["feasible_upper_bound_proved"]
    assert result["candidate_replay"]["candidate_sha256"] == canonical_hash(case.checkpoint["state"]["candidates"][0])
    assert result["candidate_replay"]["depth_margin_binary64"] == 1e-9
    assert result["candidate_replay"]["parallax_sine_floor_binary64"] == 1e-10
    assert result["candidate_replay"]["incumbent_version"] == 1
    assert sum(result["methods"].values()) == 25 and sum(result["root_methods"].values()) == 24
    assert {r["cell_id"] for r in result["leaf_records"]} == set(case.summary["coverage_frontier_ids"])
    assert any(r["cell_id"] == "r0_t0_-1d00" and r["replay_complete"] for r in result["leaf_records"])
    assert all(not r["cache_reused"] and r["replay_seconds"] >= 0. for r in result["root_records"])
    cached = [r for r in result["leaf_records"] if r["cache_reused"]]
    assert len(cached) == 23 and all(r["replay_seconds"] == 0. for r in cached)
    assert result["competition_gap_lower_exact"] == {"numerator": "0", "denominator": "1"}
    assert result["minimum_competition_lower_integer"] == 0
    assert result["unprocessed_leaf_ids"] == [] and not result["deadline_reached"]
    assert result["confirmation_policy"] == "candidate_only"
    assert not result["confirmed_match"] and not result["coverage_closed"] and not result["pruning"]
    assert before == {str(p.relative_to(case.run_dir)): sha256_file(p) for p in case.run_dir.rglob("*") if p.is_file()}
    json.dumps(result, allow_nan=False)


def _fake_leaf(scene, public_path, cell, mapping, **kwargs):
    identity = replay._leaf_identity(cell, mapping, **kwargs)
    lower = {"r0_t0_-1": 2, "r0_t0_-1d00": 7, "r0_t0_-1d01": 9}.get(cell["cell_id"], 100)
    return {**identity, "method": "test_exact_bound", "ordinary_lower_integer": 0,
            "competition_lower_integer": lower, "replay_complete": True, "evidence": {}}


def test_global_lower_uses_all_final_incumbent_leaves_including_the_unevaluated_child(tmp_path, monkeypatch):
    case = _route(tmp_path)
    monkeypatch.setattr(replay, "replay_method_leaf", _fake_leaf)
    result = replay.replay_method_coverage(case.public, case.run_dir, **_kwargs(case))
    assert result["minimum_competition_lower_integer"] == 7
    assert result["competition_gap_lower_exact"] == {"numerator": "7", "denominator": str(2**32)}
    assert result["coverage_replay_complete"]
    assert not result["confirmed_match"] and not result["interval_certified"]


def test_expired_deadline_has_verifiable_zero_records_for_every_root_and_leaf(tmp_path, monkeypatch):
    case = _route(tmp_path)
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: 1.))

    def forbidden(*args, **kwargs):
        pytest.fail("Expired replay attempted expensive work")

    monkeypatch.setattr(replay, "replay_candidate", forbidden)
    monkeypatch.setattr(replay, "replay_method_leaf", forbidden)
    result = replay.replay_method_coverage(case.public, case.run_dir, deadline=1., **_kwargs(case))
    assert len(result["root_records"]) == 24 and len(result["leaf_records"]) == 25
    assert all(r["competition_lower_integer"] == 0 and not r["replay_complete"] for r in result["leaf_records"])
    assert all(r["replay_seconds"] == 0. and not r["cache_reused"] for r in result["root_records"] + result["leaf_records"])
    assert len(result["unprocessed_leaf_ids"]) == 25
    assert result["minimum_competition_lower_integer"] == 0
    assert result["competition_gap_lower_exact"] is None
    assert not result["coverage_replay_complete"] and not result["feasible_upper_bound_proved"]
    assert result["deadline_reached"] and result["deadline"] == 1.


def test_an_atomic_replay_overrun_cannot_publish_a_positive_global_gap(tmp_path, monkeypatch):
    case = _route(tmp_path)
    clock = [0.]
    calls = []
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def overrun(*args, **kwargs):
        calls.append(args[2]["cell_id"])
        record = _fake_leaf(*args, **kwargs)
        clock[0] = 2.
        return record

    monkeypatch.setattr(replay, "replay_method_leaf", overrun)
    result = replay.replay_method_coverage(case.public, case.run_dir, deadline=1., **_kwargs(case))
    assert len(calls) == 1 and result["deadline_reached"]
    assert result["root_records"][0]["replay_seconds"] == 2.
    assert result["candidate_replay"]["status"] == "passed"
    assert not result["coverage_replay_complete"] and result["minimum_competition_lower_integer"] == 0
    assert result["competition_gap_lower_exact"] == {"numerator": "0", "denominator": "1"}
    assert len(result["unprocessed_leaf_ids"]) == 25


def test_failed_candidate_depth_replay_keeps_coverage_unresolved(tmp_path, monkeypatch):
    case = _route(tmp_path)
    candidate_replay = replay.replay_candidate

    def fail_depth(*args, **kwargs):
        result = candidate_replay(*args, **kwargs)
        result.update(status="failed_positive_depth", positive_depth_proved=False, feasible_upper_bound_proved=False)
        return result

    monkeypatch.setattr(replay, "replay_candidate", fail_depth)
    result = replay.replay_method_coverage(case.public, case.run_dir, **_kwargs(case))
    assert result["leaf_replay_complete"] and not result["coverage_replay_complete"]
    assert not result["feasible_upper_bound_proved"] and result["competition_gap_lower_exact"] is None
    assert result["candidate_replay"]["status"] == "failed_positive_depth"


@pytest.mark.parametrize("target", ["public", "archive", "publication"])
def test_coverage_rechecks_all_input_and_artifact_hashes_after_replay(tmp_path, monkeypatch, target):
    case = _route(tmp_path)
    changed = [False]

    def mutate(*args, **kwargs):
        record = _fake_leaf(*args, **kwargs)
        if not changed[0]:
            path = {"public": case.public, "archive": case.run_dir / "epochs/0000.json",
                    "publication": case.run_dir / "candidates.json"}[target]
            path.write_bytes(path.read_bytes() + b"\n")
            changed[0] = True
        return record

    monkeypatch.setattr(replay, "replay_method_leaf", mutate)
    with pytest.raises(ValueError, match="hash|changed"):
        replay.replay_method_coverage(case.public, case.run_dir, **_kwargs(case))


def test_import_is_independent_of_solver_and_search_modules():
    package_root = Path(__file__).resolve().parents[1]
    code = ("import sys\n"
            f"sys.path.insert(0, {str(package_root)!r})\n"
            "import dualstar.evaluation.joint_coverage_replay\n"
            "assert not any(name.startswith(('dualstar.search', 'dualstar.runner', 'dualstar.geometry')) for name in sys.modules)\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
