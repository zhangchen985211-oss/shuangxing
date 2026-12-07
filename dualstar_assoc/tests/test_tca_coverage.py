from __future__ import annotations

import json

import numpy as np
import pytest

from dualstar.schema import TrackletBatch
from dualstar.search.coverage import explore_numeric, verify_coverage


def _batch(seed=41, *, k=2, n=5):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, k, n, 3))
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    times = np.broadcast_to(np.arange(k, dtype=float)[:, None], (k, n)).copy()
    return TrackletBatch(
        "coverage-test", np.arange(k), times, times.copy(), np.arange(n), np.arange(n)+100,
        a, b, np.ones((k,n),bool), np.ones((k,n),bool),
        np.full((k,n),1e-3), np.full((k,n),1e-3), "coverage-test-input",
    )


def _read_nodes(path):
    return {row["cell_id"]: row for row in map(json.loads, path.read_text().splitlines())}


def test_time_interruption_keeps_all_unevaluated_roots_in_coverage(tmp_path):
    result = explore_numeric(_batch(), tmp_path/"run", max_nodes=24, max_seconds=1e-9)
    assert result["state"] == "bounded_incomplete"
    assert result["stop_reason"] == "time_limit"
    assert result["node_count"] == result["root_count"] == 24
    assert result["unevaluated_nodes"] == 24
    assert result["minimum_active_L_all"] == 0.
    assert result["coverage_tree_verified"]
    assert result["pruned_count"] == result["proven_count"] == 0
    assert not result["interval_certified"] and not result["confirmed_match"]
    nodes = _read_nodes(tmp_path/"run/cells.jsonl")
    assert {node["status"] for node in nodes.values()} == {"active"}
    assert all(node["bound_status"] == "not_evaluated" for node in nodes.values())


def test_budgeted_tree_covers_all_roots_and_splits_exactly(tmp_path):
    result = explore_numeric(_batch(), tmp_path/"run", min_halfwidth=.25, max_nodes=40,
                             max_seconds=60., checkpoint_every=1)
    assert result["state"] == "bounded_incomplete"
    assert result["stop_reason"] == "node_limit"
    assert result["node_count"] == result["evaluated_nodes"] == 40
    assert result["root_count"] == 24
    assert result["split_count"] == 8
    assert result["frontier_count"] == 32
    assert result["active_count"] == 32
    assert result["unresolved_count"] == 0
    nodes = _read_nodes(tmp_path/"run/cells.jsonl")
    coverage = verify_coverage(nodes)
    assert coverage["coverage_tree_verified"]
    assert coverage["pruned_count"] == coverage["proven_count"] == 0
    assert all(node["bound_status"] == "numerical_bound_only" for node in nodes.values())


def test_reaching_minimum_width_is_unresolved_and_never_claimed_as_proven(tmp_path):
    result = explore_numeric(_batch(), tmp_path/"run", min_halfwidth=1., max_nodes=24,
                             max_seconds=60.)
    assert result["state"] == "unresolved_only"
    assert result["stop_reason"] == "frontier_exhausted_unresolved"
    assert result["unresolved_count"] == result["frontier_count"] == 24
    assert result["active_count"] == 0
    assert result["pruned_count"] == result["proven_count"] == 0


def test_resume_expands_existing_tree_without_reusing_old_source_identity(tmp_path):
    run_a = tmp_path/"resumed"
    first = explore_numeric(_batch(), run_a, min_halfwidth=.125, max_nodes=40, checkpoint_every=1)
    assert first["stop_reason"] == "node_limit"
    resumed = explore_numeric(_batch(), run_a, min_halfwidth=.125, max_nodes=56,
                              resume=True, checkpoint_every=1)
    one_shot = explore_numeric(_batch(), tmp_path/"one-shot", min_halfwidth=.125,
                               max_nodes=56, checkpoint_every=1)
    assert resumed["node_count"] == one_shot["node_count"] == 56
    assert resumed["coverage_frontier_ids"] == one_shot["coverage_frontier_ids"]
    resumed_nodes = _read_nodes(run_a/"cells.jsonl")
    one_shot_nodes = _read_nodes(tmp_path/"one-shot/cells.jsonl")
    assert resumed_nodes == one_shot_nodes
    assert resumed["source_hash"] == one_shot["source_hash"]
    assert resumed["semantic_hash"] == one_shot["semantic_hash"]
    assert resumed["split_count"] == one_shot["split_count"] == 16


@pytest.mark.parametrize("change", ["node_hash", "input_hash", "source_manifest", "semantics"])
def test_resume_rejects_changed_or_tampered_checkpoint(tmp_path, change):
    run = tmp_path/"run"
    explore_numeric(_batch(), run, max_nodes=24, max_seconds=1e-9)
    checkpoint_path = run/"checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    if change == "node_hash":
        checkpoint["nodes"][next(iter(checkpoint["nodes"]))]["lower"][0] = .5
    elif change == "input_hash":
        checkpoint["semantic"]["input_hash"] = "changed"
    elif change == "source_manifest":
        checkpoint["source_files"]["fake.py"] = "0"*64
    else:
        checkpoint["semantic"]["min_halfwidth"] = .5
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(ValueError, match="Resume rejected"):
        explore_numeric(_batch(), run, max_nodes=40, resume=True)


def test_coverage_checker_rejects_dropped_or_malformed_children(tmp_path):
    run = tmp_path/"run"
    explore_numeric(_batch(), run, max_nodes=26, checkpoint_every=1)
    nodes = _read_nodes(run/"cells.jsonl")
    with pytest.raises(ValueError):
        verify_coverage({key:value for key,value in nodes.items() if key != nodes[next(k for k,v in nodes.items() if v["status"]=="split")]["children"][0]})
    damaged = json.loads(json.dumps(nodes))
    split_node = next(node for node in damaged.values() if node["status"] == "split")
    child = damaged[split_node["children"][0]]
    child["upper"][0] = child["upper"][0] + .01
    with pytest.raises(ValueError, match="Children do not exactly cover"):
        verify_coverage(damaged)
    unevaluated_split = json.loads(json.dumps(nodes))
    split_node = next(node for node in unevaluated_split.values() if node["status"] == "split")
    split_node["bound_status"] = "not_evaluated"
    split_node["lower_all_integer"] = 0
    split_node["lower_all_float"] = 0.
    split_node.pop("assignment_dual_verified", None)
    split_node.pop("assignment_mapping", None)
    with pytest.raises(ValueError, match="unevaluated cell must remain active"):
        verify_coverage(unevaluated_split)


def test_resume_rejects_modified_published_ledger(tmp_path):
    run = tmp_path/"run"
    explore_numeric(_batch(), run, max_nodes=24, max_seconds=1e-9)
    ledger = run/"cells.jsonl"
    ledger.write_text(ledger.read_text()+"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="published ledger"):
        explore_numeric(_batch(), run, max_nodes=40, resume=True)


def test_invalid_search_budgets_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="24 roots"):
        explore_numeric(_batch(), tmp_path/"small", max_nodes=23)
    with pytest.raises(ValueError, match="min_halfwidth"):
        explore_numeric(_batch(), tmp_path/"bad-width", min_halfwidth=2.)
