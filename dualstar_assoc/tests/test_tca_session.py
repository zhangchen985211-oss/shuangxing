from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dualstar.search.session import (
    NumericSearchConfig, _Session, _roots, search_numeric, verify_session_state,
)
from dualstar.utils import canonical_hash, read_json, write_json


def _public_file(path, *, k=2):
    rng = np.random.default_rng(9201)
    rows = []
    for camera, base in (("A", 10), ("B", 200)):
        for epoch in range(k):
            bearings = rng.normal(size=(5, 3))
            bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
            for index, bearing in enumerate(bearings):
                rows.append({
                    "epoch": epoch, "camera": camera, "tracklet": base+index,
                    "bearing": bearing.tolist(), "sigma_rad": 1e-3,
                    "frame_time_s": float(epoch),
                })
    path.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    return path


def _state():
    coverage = {"node_count": 24}
    mapping = list(range(5))
    candidate = {
        "attempt_id": 0, "mapping_columns": mapping, "status": "feasible",
        "fresh_input_replay": {"status": "passed"}, "upper_J": 1.5,
    }
    return {
        "n": 5, "nodes": _roots(1), "incumbent_version": 1,
        "incumbent": {"attempt_id": 0, "mapping_columns": mapping, "upper_J": 1.5},
        "candidates": [candidate], "archives": [{"coverage": coverage}],
        "elapsed_seconds": 0., "total_created_nodes": 48, "steps": 0,
        "zero_bound_depth_probe_count": 0,
        "initialization": {"ranked": 0, "fit_cursor": 0, "selected_mappings": [], "elapsed_seconds": 0.},
    }


def test_session_rejects_mixed_incumbent_epochs():
    config = NumericSearchConfig()
    state = _state()
    verify_session_state(state, config)
    first_root = next(iter(state["nodes"].values()))
    first_root["incumbent_version"] = 0
    with pytest.raises(ValueError, match="stale incumbent"):
        verify_session_state(state, config)


def test_zero_bound_depth_probe_is_periodic_and_stays_inside_best_priority_bucket():
    session = object.__new__(_Session)
    session.state = {"incumbent": {}, "steps": 6}
    session.config = NumericSearchConfig(zero_bound_depth_stride=8)
    nodes = [
        {"cell_id": "root", "depth": 0, "bound_status": "numerical_bound_only", "lower_comp_integer": 0},
        {"cell_id": "deep", "depth": 3, "bound_status": "numerical_bound_only", "lower_comp_integer": 0},
        {"cell_id": "positive", "depth": 9, "bound_status": "numerical_bound_only", "lower_comp_integer": 7},
    ]
    assert session.select_node(nodes) == (nodes[0], False)  # seventh selection: unchanged order
    session.state["steps"] = 7
    assert session.select_node(nodes) == (nodes[1], True)  # eighth selection: deeper tied zero cell

    unevaluated = {"cell_id": "unseen", "depth": 0, "bound_status": "not_evaluated", "lower_comp_integer": None}
    assert session.select_node([*nodes, unevaluated]) == (unevaluated, False)
    session.config = NumericSearchConfig()
    assert session.select_node(nodes) == (nodes[0], False)
    session.config = NumericSearchConfig(zero_bound_depth_stride=8)
    session.state["incumbent"] = None
    for node in nodes:
        node["lower_all_integer"] = node["lower_comp_integer"]
    assert session.select_node(nodes) == (nodes[0], False)


@pytest.mark.parametrize("steps", [-1, True, 1.5, None])
def test_session_rejects_invalid_cumulative_steps(steps):
    state = _state()
    state["steps"] = steps
    with pytest.raises(ValueError, match="cumulative search steps"):
        verify_session_state(state, NumericSearchConfig())


def test_session_rejects_out_of_cadence_depth_probe_count():
    state = _state()
    state.update(steps=15, zero_bound_depth_probe_count=2)
    with pytest.raises(ValueError, match="cumulative zero-bound depth-probe count"):
        verify_session_state(state, NumericSearchConfig(zero_bound_depth_stride=8))
    state["zero_bound_depth_probe_count"] = 1
    verify_session_state(state, NumericSearchConfig(zero_bound_depth_stride=8))
    with pytest.raises(ValueError, match="cumulative zero-bound depth-probe count"):
        verify_session_state(state, NumericSearchConfig())


@pytest.mark.parametrize("stride", [0, 8])
def test_depth_policy_resume_preserves_selection_sequence_and_independent_coverage(tmp_path, monkeypatch, stride):
    from dualstar.evaluation.exact_coverage_replay import verify_coverage_tree
    from dualstar.examples import create_artificial_example

    create_artificial_example(tmp_path/"fixture")
    public = tmp_path/"fixture/public/solver_input/artificial_permuted.jsonl"
    config = NumericSearchConfig(
        max_seconds=30., max_nodes=256, initial_mapping_limit=1,
        max_new_mapping_refines=1, five_point_subsets=0, max_nfev=20,
        zero_bound_depth_stride=stride,
    )
    sequences = {"whole": [], "resumed": []}
    original_step = _Session.step

    def observed_step(session, node):
        sequences[session.output.name].append((session.state["steps"], node["cell_id"]))
        return original_step(session, node)

    monkeypatch.setattr(_Session, "step", observed_step)
    whole = search_numeric(public, tmp_path/"whole", config=config, stop_after_steps=72)
    first = search_numeric(public, tmp_path/"resumed", config=config, stop_after_steps=31)
    assert first["stop_reason"] == "step_pause"
    resumed = search_numeric(public, tmp_path/"resumed", config=config, resume=True, stop_after_steps=41)
    assert whole["incumbent"] is not None and resumed["incumbent"] == whole["incumbent"]
    assert resumed["zero_bound_depth_probe_count"] == whole["zero_bound_depth_probe_count"]
    assert sequences["whole"] == sequences["resumed"]
    for name in ("whole", "resumed"):
        checkpoint = read_json(tmp_path/name/"checkpoint.json")
        state = checkpoint["state"]
        assert state["steps"] == 72
        assert state["zero_bound_depth_probe_count"] == (
            read_json(tmp_path/name/"summary.json")["zero_bound_depth_probe_count"])
        tree = verify_coverage_tree(state["nodes"], expected_version=state["incumbent_version"],
                                    incumbent_mapping=tuple(state["incumbent"]["mapping_columns"]),
                                    expected_n=5)
        assert tree["coverage_tree_verified"] and tree["root_count"] == 24
        assert not tree["pruned_count"] and not tree["proven_count"]
        assert checkpoint["semantic"]["config"]["zero_bound_depth_stride"] == stride
    with pytest.raises(ValueError, match="Resume rejected"):
        search_numeric(public, tmp_path/"resumed", config=replace(config, zero_bound_depth_stride=2), resume=True)


def test_session_rejects_a_better_different_mapping_without_restart():
    config = NumericSearchConfig()
    state = _state()
    state["candidates"].append({
        "attempt_id": 1, "mapping_columns": [1, 0, 2, 3, 4], "status": "feasible",
        "fresh_input_replay": {"status": "passed"}, "upper_J": 1.0,
    })
    with pytest.raises(ValueError, match="best replayed candidate"):
        verify_session_state(state, config)


def test_resumable_queue_preserves_tree_and_rejects_published_ledger_changes(tmp_path):
    public_file = _public_file(tmp_path/"scene.jsonl")
    output = tmp_path/"run"
    config = NumericSearchConfig(
        max_seconds=30., max_nodes=30, initial_budget_fraction=0.,
        initial_mapping_limit=0, max_new_mapping_refines=0,
    )
    first = search_numeric(public_file, output, config=config, stop_after_steps=25)
    assert first["stop_reason"] == "step_pause"
    assert first["node_count"] == 26
    assert not first["interval_certified"] and not first["confirmed_match"]

    resumed = search_numeric(public_file, output, config=config, resume=True, stop_after_steps=3)
    assert resumed["stop_reason"] == "step_pause"
    assert resumed["node_count"] == 28
    assert resumed["total_created_nodes"] == 28

    ledger = output/"cells.jsonl"
    ledger.write_text(ledger.read_text(encoding="utf-8")+"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="published artifact changed"):
        search_numeric(public_file, output, config=config, resume=True, stop_after_steps=1)


def test_mapping_change_restarts_roots_but_same_mapping_upper_improvement_keeps_tree(tmp_path):
    config = NumericSearchConfig(initial_mapping_limit=0)
    session = _Session(_public_file(tmp_path/"scene.jsonl"), tmp_path/"run", config, "tasks", False)
    row = {"attempt_id": 0, "mapping_columns": list(range(5)), "status": "feasible",
           "fresh_input_replay": {"status": "passed"}, "upper_J": 100.}
    session.state["candidates"].append(row)
    assert session._adopt(row)
    assert session.state["incumbent_version"] == 1
    node = next(iter(session.state["nodes"].values()))
    session.evaluate(node)
    verify_session_state(session.state, config)
    assert node["competition_incumbent_version"] == 1

    row["upper_J"] = 50.
    assert not session._adopt(row)
    assert session.state["incumbent_version"] == 1
    assert session.state["nodes"][node["cell_id"]] is node
    assert node["competition_incumbent_version"] == 1

    second = {**row, "attempt_id": 1, "mapping_columns": [1, 0, 2, 3, 4], "upper_J": 25.}
    session.state["candidates"].append(second)
    assert session._adopt(second)
    assert session.state["incumbent_version"] == 2
    assert len(session.state["nodes"]) == 24
    assert len(session.state["archives"]) == 2
    assert all(n["competition_incumbent_version"] is None for n in session.state["nodes"].values())
    assert len(session.state["candidates"]) == 2
    verify_session_state(session.state, config)


@pytest.mark.parametrize("change", ["input", "config", "task", "source", "candidate", "version"])
def test_resume_rejects_identity_and_candidate_epoch_changes(tmp_path, change, monkeypatch):
    import dualstar.search.session as module
    public_file = _public_file(tmp_path/"scene.jsonl")
    output = tmp_path/"run"
    config = NumericSearchConfig(initial_mapping_limit=0, max_new_mapping_refines=0)
    search_numeric(public_file, output, config=config, task_sha256="tasks", stop_after_steps=0)
    tasks = "tasks"
    if change == "input":
        public_file.write_text(public_file.read_text().replace('"camera":', '"camera" :'))
    elif change == "config":
        config = replace(config, seed=config.seed+1)
    elif change == "task":
        tasks = "other-tasks"
    elif change == "source":
        original = module._solver_sources
        monkeypatch.setattr(module, "_solver_sources", lambda: {**original(), "fake.py": "changed"})
    else:
        checkpoint = read_json(output/"checkpoint.json")
        if change == "candidate":
            checkpoint["state"]["candidates"].append({"mapping_columns": [0, 1, 2, 3, 4]})
        else:
            next(iter(checkpoint["state"]["nodes"].values()))["incumbent_version"] = 9
            checkpoint["state_hash"] = canonical_hash(checkpoint["state"])
        write_json(output/"checkpoint.json", checkpoint)
    with pytest.raises(ValueError):
        search_numeric(public_file, output, config=config, task_sha256=tasks, resume=True)


def test_interrupted_fit_keeps_attempt_and_charges_remaining_reserved_budget(tmp_path, monkeypatch):
    import dualstar.search.session as module
    public_file = _public_file(tmp_path/"scene.jsonl")
    output = tmp_path/"run"
    config = NumericSearchConfig(max_seconds=20., initial_mapping_limit=0, max_new_mapping_refines=1)
    session = _Session(public_file, output, config, "tasks", False)
    session.state["initialization"]["done"] = True
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("simulated worker interruption")
    monkeypatch.setattr(module, "fit_center_mapping", interrupt)
    with pytest.raises(KeyboardInterrupt):
        session.fit(tuple(range(5)), _cell(session), session.deadline)
    resumed = search_numeric(public_file, output, config=config, task_sha256="tasks", resume=True)
    state = read_json(output/"checkpoint.json")["state"]
    assert len(state["candidates"]) == 1
    assert state["candidates"][0]["status"] == "interrupted"
    assert state["elapsed_seconds"] >= config.max_seconds
    assert resumed["stop_reason"] == "time_limit"
    assert resumed["prediction_state"] == "undetermined"
    assert resumed["node_count"] == 24 and resumed["pruned_count"] == 0


def _cell(session):
    from dualstar.search.coverage import _cell_from_node
    return _cell_from_node(next(iter(session.state["nodes"].values())))


def test_failed_fresh_replay_never_becomes_an_upper_bound(tmp_path, monkeypatch):
    import dualstar.search.session as module
    public_file = _public_file(tmp_path/"scene.jsonl")
    config = NumericSearchConfig(initial_mapping_limit=0, max_new_mapping_refines=1)
    session = _Session(public_file, tmp_path/"run", config, "tasks", False)
    candidate = SimpleNamespace(
        feasible=True, objective=SimpleNamespace(J=1., q=.2),
        rotation=np.eye(3), translation=np.array([1., 0., 0.]), source="test")
    monkeypatch.setattr(module, "fit_center_mapping", lambda *a, **kw: (candidate, candidate, {"fits": 1}))
    def reject(*args, **kwargs):
        raise ValueError("Saved pose failed oriented-ray positive-depth replay")
    monkeypatch.setattr(module, "verify_candidate", reject)
    assert not session.fit(tuple(range(5)), _cell(session), session.deadline)
    assert session.state["incumbent"] is None
    assert session.state["candidates"][0]["fresh_input_replay"]["status"] == "failed"
    assert len(session.state["nodes"]) == 24
    verify_session_state(session.state, config)


@pytest.mark.parametrize("operation", ["bound", "proposal"])
def test_interrupted_cell_operations_do_not_regain_wall_budget(tmp_path, monkeypatch, operation):
    import dualstar.search.session as module
    public_file = _public_file(tmp_path/"scene.jsonl")
    config = NumericSearchConfig(max_seconds=10., initial_mapping_limit=0, max_new_mapping_refines=0)
    output = tmp_path/"run"
    if operation == "proposal":
        search_numeric(public_file, output, config=config, stop_after_steps=24)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("simulated interruption in " + operation)
    symbol = "combined_cost_lower" if operation == "bound" else "propose_center_mappings"
    with monkeypatch.context() as patch:
        patch.setattr(module, symbol, interrupt)
        with pytest.raises(KeyboardInterrupt):
            search_numeric(public_file, output, config=config, resume=operation == "proposal")
    result = search_numeric(public_file, output, config=config, resume=True)
    assert result["stop_reason"] == "time_limit"
    assert result["elapsed_seconds_cumulative"] >= config.max_seconds
    assert result["pruned_count"] == 0 and not result["confirmed_match"]


def test_periodic_checkpoint_commits_completed_steps_and_uses_write_ahead_journal(tmp_path, monkeypatch):
    import dualstar.search.session as module
    public_file = _public_file(tmp_path/"scene.jsonl")
    output = tmp_path/"run"
    config = NumericSearchConfig(max_seconds=15., max_nodes=40, checkpoint_every=8,
                                 initial_mapping_limit=0, max_new_mapping_refines=0)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("simulated interrupted node step")

    with monkeypatch.context() as patch:
        patch.setattr(module, "propose_center_mappings", interrupt)
        with pytest.raises(KeyboardInterrupt):
            search_numeric(public_file, output, config=config, stop_after_steps=25)

    checkpoint = read_json(output/"checkpoint.json")
    assert checkpoint["generation"] >= 4
    journal = read_json(output/"operation.json")
    assert journal["payload"]["checkpoint_generation"] == checkpoint["generation"]
    assert journal["payload"]["operation"]["kind"] == "node_step"
    before = checkpoint["state"]["elapsed_seconds"]
    recovered = search_numeric(public_file, output, config=config, resume=True)
    after = read_json(output/"checkpoint.json")["state"]["elapsed_seconds"]
    assert after >= config.max_seconds
    assert after >= before
    assert recovered["stop_reason"] == "time_limit"
    assert not (output/"operation.json").exists()


def test_no_new_mapping_fit_without_budget_for_complete_restart(tmp_path, monkeypatch):
    import dualstar.search.session as module
    public_file = _public_file(tmp_path/"scene.jsonl")
    config = NumericSearchConfig(max_nodes=46, initial_mapping_limit=0)
    session = _Session(public_file, tmp_path/"run", config, "tasks", False)
    def unexpected(*args, **kwargs):
        pytest.fail("A mapping fit was started without space for a complete new epoch")
    monkeypatch.setattr(module, "fit_center_mapping", unexpected)
    assert not session.fit(tuple(range(5)), _cell(session), session.deadline)
    assert not session.state["candidates"]
    assert session.state["total_created_nodes"] == 24


def test_unresolved_cells_remain_in_full_coverage_when_queue_is_empty(tmp_path):
    public_file = _public_file(tmp_path/"scene.jsonl")
    config = NumericSearchConfig(
        max_seconds=10., max_nodes=24, min_halfwidth=1., initial_mapping_limit=0,
        max_new_mapping_refines=0,
    )
    result = search_numeric(public_file, tmp_path/"run", config=config)
    assert result["active_count"] == 0
    assert result["unresolved_count"] == result["frontier_count"] == 24
    assert result["stop_reason"] == "frontier_exhausted_unresolved"
    assert result["state"] == "bounded_incomplete"
    assert not result["confirmed_match"]


def test_real_initial_fit_has_fresh_input_upper_bound_and_persistent_competition(tmp_path):
    from dualstar.examples import create_artificial_example
    fixture = create_artificial_example(tmp_path/"fixture")
    public_file = tmp_path/"fixture/public/solver_input/artificial_permuted.jsonl"
    output = tmp_path/"run"
    config = NumericSearchConfig(
        max_seconds=15., max_nodes=128, initial_mapping_limit=1,
        max_new_mapping_refines=1, five_point_subsets=0, max_nfev=20,
    )
    first = search_numeric(public_file, output, config=config, stop_after_steps=24)
    assert first["candidate_fits"] == 1
    assert first["feasible_upper_bounds"] == 1
    assert first["incumbent_version"] == 1
    assert first["competition_frontier_complete"]
    resumed = search_numeric(public_file, output, config=config, resume=True, stop_after_steps=1)
    assert resumed["candidate_fits"] == 1
    assert resumed["incumbent"] == first["incumbent"]
    assert resumed["elapsed_seconds_cumulative"] > first["elapsed_seconds_cumulative"]
    assert not resumed["confirmed_match"] and resumed["pruned_count"] == 0


@pytest.mark.parametrize("field,value", [("max_seconds", 0), ("max_nodes", 23),
    ("max_new_mapping_refines", 65), ("initial_mapping_limit", 9),
    ("initial_budget_fraction", .21), ("refine_depth_stride", 0),
    ("zero_bound_depth_stride", -1), ("zero_bound_depth_stride", 1),
    ("zero_bound_depth_stride", True), ("zero_bound_depth_stride", 2.5),
    ("scale_bits", 65), ("checkpoint_every", 0), ("min_halfwidth", float("nan"))])
def test_invalid_session_configuration_is_rejected(field, value):
    with pytest.raises(ValueError):
        replace(NumericSearchConfig(), **{field: value}).validate()


def test_session_rejects_single_epoch_core_input(tmp_path):
    from dualstar.schema import InputError

    public_file = _public_file(tmp_path/"single_epoch.jsonl", k=1)
    with pytest.raises(InputError, match="K_UNSUPPORTED"):
        search_numeric(public_file, tmp_path/"run", config=NumericSearchConfig())
