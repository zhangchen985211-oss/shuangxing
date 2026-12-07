from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
import importlib.util
from pathlib import Path

import pytest

from dualstar.evaluation.exact_candidate_replay import replay_candidate
from dualstar.search.joint_session import MethodSearchConfig
from dualstar.utils import read_json, write_json


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_tca_joint_coverage.py"
SPEC = importlib.util.spec_from_file_location("audit_tca_joint_coverage", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_generated_k3_has_exactly_supported_public_schema_and_feasible_pose(tmp_path):
    public = tmp_path/"artificial_motion_k3.jsonl"
    audit.write_jsonl(public, audit.generated_k3())
    rows = audit.read_jsonl(public)
    assert len(rows) == 30
    assert {r["epoch"] for r in rows} == {0, 1, 2}
    assert {r["camera"] for r in rows} == {"A", "B"}
    result = replay_candidate(public, [[10+i, 100+j] for i, j in enumerate((2, 4, 0, 3, 1))],
                              [1., 0., 0., 1.], [1.3, -.35, .6])
    assert result["positive_depth_proved"] is True
    assert result["feasible_upper_bound_proved"] is True
    assert audit.fraction(result["J_interval"]["upper"]) < Fraction(1, 10**18)


def test_arms_differ_only_in_registered_bound_method():
    baseline, joint = (asdict(MethodSearchConfig(bound_method=m, max_seconds=audit.WALL-audit.RESERVE,
                                               max_nodes=audit.NODE_LIMIT, seed=20261118)) for m in audit.METHODS)
    assert baseline.pop("bound_method") == "b0_b1_v1"
    assert joint.pop("bound_method") == "joint_b1_v2"
    assert baseline == joint
    assert baseline["max_nodes"] == 1024 and baseline["max_seconds"] == 50.
    assert baseline["zero_bound_depth_stride"] == 0


def test_metrics_for_unverified_timeout_keep_all_leaves_unresolved(tmp_path):
    path = tmp_path/"case"
    audit.write_jsonl(path/"search/cells.jsonl", [
        {"cell_id": "root", "depth": 0, "bound_status": "numerical_bound_only"},
        {"cell_id": "child0", "depth": 1, "bound_status": "not_evaluated"},
        {"cell_id": "child1", "depth": 1, "bound_status": "not_evaluated"},
    ])
    summary = {"coverage_frontier_ids": ["child0", "child1"], "incumbent_version": 2,
               "total_created_nodes": 72, "stop_reason": "step_pause", "steps_total": 25,
               "elapsed_seconds_cumulative": 2., "timing_seconds_cumulative": {"bound": .2},
               "archived_epochs": [{}, {}]}
    metrics = audit._metrics({}, summary, None, [], [], path)
    assert metrics["minimum_competition_lower"] == 0
    assert metrics["feasible_upper"] is None and metrics["exact_gap"] is None
    assert metrics["unresolved_leaf_ids"] == ["child0", "child1"]
    assert metrics["unevaluated_leaves"] == 2
    assert metrics["root_replays"] == metrics["leaf_replays"] == 0


def test_logical_resume_comparison_keeps_discrete_scientific_values(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "RUN", tmp_path)
    state = {"nodes": {"root": {"bound_seconds": .1, "assignment_seconds": .02, "lower_all_integer": 42}},
             "incumbent": {"mapping_columns": list(range(5)), "upper_J": 10.},
             "candidates": [{"attempt_id": 0, "mapping_columns": list(range(5)), "status": "feasible",
                             "fit_seconds": .3, "upper_J": 10., "fit_diagnostics": {"elapsed_s": .3}}],
             "steps": 24, "total_created_nodes": 48}
    checkpoint = tmp_path/"cases/continuous/search/checkpoint.json"
    write_json(checkpoint, {"state": state})
    before = audit.logical_search_digest("continuous")
    state["nodes"]["root"]["bound_seconds"] = .4
    state["candidates"][0]["fit_seconds"] = 2.
    state["candidates"][0]["fit_diagnostics"]["elapsed_s"] = 2.
    write_json(checkpoint, {"state": state})
    assert before == audit.logical_search_digest("continuous")
    state["nodes"]["root"]["lower_all_integer"] = 43
    write_json(checkpoint, {"state": state})
    assert before != audit.logical_search_digest("continuous")


def test_artifact_hashing_rejects_symlink_escape(tmp_path):
    (tmp_path/"alias").symlink_to("/etc/hosts")
    with pytest.raises(ValueError, match="symlink"):
        audit.artifacts(tmp_path)
