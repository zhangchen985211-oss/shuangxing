from __future__ import annotations

from dataclasses import replace
import json
import time

import numpy as np
import pytest

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.search.assignment import quantize_lower_costs
from dualstar.search.b1 import combined_cost_lower
from dualstar.search.coverage import _cell_from_node
from dualstar.search.joint_b1 import joint_b1_cost_lower
from dualstar.search.joint_session import (
    BOUND_METHODS, METHOD_SESSION_VERSION, MethodSearchConfig, _MethodSession, search_method,
)
from dualstar.search.session import NumericSearchConfig, search_numeric, verify_session_state
from dualstar.utils import canonical_hash, read_json, write_json


def _public_file(path, k=2):
    rng = np.random.default_rng(9201)
    rows = []
    for epoch in range(k):
        for camera, base in (("A", 10), ("B", 200)):
            bearings = rng.normal(size=(5, 3))
            bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
            rows.extend({"epoch": epoch, "camera": camera, "tracklet": base+i,
                         "bearing": bearing.tolist(), "sigma_rad": 1e-3,
                         "frame_time_s": float(epoch)} for i, bearing in enumerate(bearings))
    path.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    return path


def _config(method="joint_b1_v2", **kwargs):
    return MethodSearchConfig(bound_method=method, initial_mapping_limit=0,
                              max_new_mapping_refines=0, max_nodes=40, **kwargs)


def _row(attempt=0, mapping=None, upper=100.):
    mapping = list(range(5)) if mapping is None else mapping
    return {"attempt_id": attempt, "mapping_columns": mapping, "upper_J": upper,
            "status": "feasible", "fresh_input_replay": {"status": "passed"},
            "mapping_ids": [[10+i, 200+j] for i, j in enumerate(mapping)],
            "pose": {"R": np.eye(3).tolist(), "t": [1., 0., 0.]}, "J": upper, "q": .2}


@pytest.mark.parametrize("method", BOUND_METHODS)
@pytest.mark.parametrize("k", (2, 3))
def test_method_evaluate_matches_frozen_edges_and_independent_assignment(tmp_path, method, k):
    config = MethodSearchConfig(bound_method=method, initial_mapping_limit=0)
    session = _MethodSession(_public_file(tmp_path/"scene.jsonl", k), tmp_path/"run", config, "task", False)
    session.state["candidates"].append(_row())
    session._adopt(session.state["candidates"][0])
    node = next(iter(session.state["nodes"].values()))
    node["lower"], node["upper"] = [-.01, -.02, -.03, .1, .2], [.01, .02, .03, .2, .3]
    bound = joint_b1_cost_lower if method == "joint_b1_v2" else combined_cost_lower
    expected = quantize_lower_costs(bound(session.batch, _cell_from_node(node)).edge_lower)
    session.evaluate(node)
    assert node["bound_method"] == method
    assert node["bound_revision"] == METHOD_SESSION_VERSION
    assert node["lower_all_integer"] == assignment_dp(expected)["integer_cost"]
    assert node["lower_comp_integer"] == assignment_dp(expected, exclude_mapping=range(5))["integer_cost"]
    assert node["competing_mapping"] != list(range(5))


@pytest.mark.parametrize("method", BOUND_METHODS)
def test_method_pause_resume_has_same_ledger_as_continuous(tmp_path, method):
    public = _public_file(tmp_path/"scene.jsonl")
    config = _config(method)
    search_method(public, tmp_path/"continuous", config=config)
    search_method(public, tmp_path/"resumed", config=config, stop_after_steps=25)
    before = read_json(tmp_path/"resumed/checkpoint.json")["state"]["elapsed_seconds"]
    final = search_method(public, tmp_path/"resumed", config=config, resume=True)
    left = read_json(tmp_path/"continuous/checkpoint.json")["state"]
    right = read_json(tmp_path/"resumed/checkpoint.json")["state"]
    for nodes in (left["nodes"], right["nodes"]):
        for node in nodes.values():
            for field in ("bound_seconds", "assignment_seconds", "competition_seconds", "proposal_seconds"):
                node.pop(field, None)
    assert left["nodes"] == right["nodes"]
    assert left["steps"] == right["steps"]
    assert right["elapsed_seconds"] > before
    assert final["total_created_nodes"] == 40
    assert final["stop_reason"] == "node_limit"
    assert not final["confirmed_match"]
    assert right["timing"]["queue"] > 0


@pytest.mark.parametrize("change", ("method", "floor", "task", "version", "node_method", "node_revision"))
def test_method_resume_rejects_semantic_and_node_changes(tmp_path, change):
    public = _public_file(tmp_path/"scene.jsonl")
    config = _config()
    output = tmp_path/"run"
    search_method(public, output, config=config, task_sha256="task", stop_after_steps=1)
    task = "task"
    if change == "method":
        config = replace(config, bound_method="b0_b1_v1")
    elif change == "floor":
        config = replace(config, v_floor=1e-20)
    elif change == "task":
        task = "other"
    elif change == "version":
        config = replace(config, method_session_version="other")
    else:
        checkpoint = read_json(output/"checkpoint.json")
        node = next(n for n in checkpoint["state"]["nodes"].values()
                    if n["bound_status"] == "numerical_bound_only")
        key = "bound_method" if change == "node_method" else "bound_revision"
        node[key] = "other"
        # Remove published artifacts and rehash to exercise semantic validation.
        for name in checkpoint["state"]["published_artifacts"]:
            (output/name).unlink()
        checkpoint["state"]["published_artifacts"] = {}
        checkpoint["state_hash"] = canonical_hash(checkpoint["state"])
        write_json(output/"checkpoint.json", checkpoint)
    with pytest.raises(ValueError):
        search_method(public, output, config=config, task_sha256=task, resume=True)


def test_method_session_cannot_resume_unversioned_numeric_checkpoint(tmp_path):
    public = _public_file(tmp_path/"scene.jsonl")
    config = NumericSearchConfig(initial_mapping_limit=0, max_new_mapping_refines=0)
    search_numeric(public, tmp_path/"run", config=config, stop_after_steps=1)
    with pytest.raises(ValueError, match="Resume rejected"):
        search_method(public, tmp_path/"run", config=_config(), resume=True)


@pytest.mark.parametrize("method", BOUND_METHODS)
def test_incumbent_update_resets_exclusions_and_preserves_cumulative_nodes(tmp_path, method):
    config = MethodSearchConfig(bound_method=method, initial_mapping_limit=0)
    session = _MethodSession(_public_file(tmp_path/"scene.jsonl"), tmp_path/"run", config, "task", False)
    first, second = _row(), _row(1, [1, 0, 2, 3, 4], 50.)
    session.state["candidates"].append(first)
    session._adopt(first)
    node = next(iter(session.state["nodes"].values()))
    session.evaluate(node)
    verify_session_state(session.state, config)
    session.state["candidates"].append(second)
    session._adopt(second)
    assert session.state["incumbent_version"] == 2
    assert session.state["total_created_nodes"] == 72
    assert len(session.state["archives"]) == 2
    assert all(n["competition_incumbent_version"] is None for n in session.state["nodes"].values())
    verify_session_state(session.state, config)


@pytest.mark.parametrize("method", BOUND_METHODS)
def test_half_split_recovers_atomic_tree_and_charges_reserved_time(tmp_path, method):
    public = _public_file(tmp_path/"scene.jsonl")
    config = _config(method, max_seconds=5.)
    session = _MethodSession(public, tmp_path/"run", config, "task", False)
    session.state["initialization"]["done"] = True
    session.save()
    session.reserve("node_step", session.deadline)
    # Simulate an interrupted mutation after one child was inserted in memory.
    root = next(iter(session.state["nodes"].values()))
    session.state["nodes"]["partial_child"] = {**root, "cell_id": "partial_child"}
    recovered = search_method(public, tmp_path/"run", config=config, task_sha256="task", resume=True)
    state = read_json(tmp_path/"run/checkpoint.json")["state"]
    assert len(state["nodes"]) == 24 and "partial_child" not in state["nodes"]
    assert state["elapsed_seconds"] >= config.max_seconds
    assert recovered["stop_reason"] == "time_limit"
    assert state["events"][-1]["kind"] == "interrupted_operation"
    assert not (tmp_path/"run/operation.json").exists()


def test_outer_stop_deadline_keeps_logical_interruption_reservation(tmp_path, monkeypatch):
    import dualstar.search.joint_session as module
    public = _public_file(tmp_path/"scene.jsonl")
    config = _config(max_seconds=10.)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("injected bound interruption")
    with monkeypatch.context() as patch:
        patch.setattr(module, "joint_b1_cost_lower", interrupt)
        with pytest.raises(KeyboardInterrupt):
            search_method(public, tmp_path/"run", config=config, stop_deadline=time.monotonic()+2.)
    result = search_method(public, tmp_path/"run", config=config, resume=True)
    assert result["elapsed_seconds_cumulative"] >= config.max_seconds
    assert result["stop_reason"] == "time_limit"


def test_numeric_joint_arithmetic_failure_retains_zero_and_marks_reason(tmp_path, monkeypatch):
    import dualstar.search.joint_session as module
    config = _config()
    session = _MethodSession(_public_file(tmp_path/"scene.jsonl"), tmp_path/"run", config, "task", False)
    def fail(*args, **kwargs):
        raise ArithmeticError("injected numeric overflow")
    monkeypatch.setattr(module, "joint_b1_cost_lower", fail)
    node = next(iter(session.state["nodes"].values()))
    session.evaluate(node)
    assert node["lower_all_integer"] == 0
    assert node["bound_method"] == config.bound_method
    assert node["numeric_zero_fallback_reason"] == "ArithmeticError: injected numeric overflow"
    verify_session_state(session.state, config)


def test_invalid_cell_identity_cannot_be_masked_as_numeric_fallback(tmp_path):
    config = _config()
    session = _MethodSession(_public_file(tmp_path/"scene.jsonl"), tmp_path/"run", config, "task", False)
    node = next(iter(session.state["nodes"].values()))
    node["translation_sign"] = 0
    with pytest.raises(ValueError, match="translation_sign"):
        session.evaluate(node)
    assert "numeric_zero_fallback_reason" not in node
