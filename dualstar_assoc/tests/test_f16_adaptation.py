"""Exact and conservative evidence checks for the F16 artificial comparison."""

from copy import deepcopy
from pathlib import Path

import pytest

from dualstar.baselines.f16_adaptation import propose_obstruction
from dualstar.baselines.f16_search import _cell_center, partition
from dualstar.evaluation.f16_adaptation_replay import _fit_graph, _obstruction, replay_adaptation
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.f16_adaptation_contract import comparison_contract, full_mappings, load_comparison, schedules
from dualstar.f16_search_contract import SearchCase, vector_record


@pytest.fixture(scope="module")
def cases():
    fixture = Path(__file__).resolve().parents[2] / "configs/f16_artificial_adaptation_v1.json"
    return load_comparison(read_record(fixture))


@pytest.mark.parametrize(("name", "q", "baseline", "pairs"), [
    ("rotated_full", (3, 1, 1, 1), (4, -2, 3), (2, 4, 0, 3, 1)),
    ("partial_only", (1, 0, 0, 0), (1, 1, 1), (2, 4, 0, 3)),
    ("ambiguous_full", (1, 0, 0, 0), (1, 1, 1), (2, 4, 0, 3, 1)),
    ("ambiguous_full", (1, 0, 0, 0), (1, 1, 1), (4, 2, 0, 3, 1)),
])
def test_construction_witnesses_are_independently_feasible(cases, name, q, baseline, pairs):
    case = cases[name]
    for k in case.epochs:
        for i, j in enumerate(pairs):
            u = case.bearing_a[k][i]
            assert verify_witness(u, case.bearing_b[k][j], q, baseline, case.epsilon_rad, u)


def test_fitted_witness_requires_each_epoch_at_its_recorded_pose(cases):
    case = cases["rotated_full"]
    row = {"cell_id": "fit-0", "quaternion_wxyz": vector_record((3, 1, 1, 1)),
           "baseline_a": vector_record((4, -2, 3)),
           "witnesses": [{"key": [k, 0, 2], "point_a": vector_record(case.bearing_a[k][0])} for k in case.epochs]}
    assert _fit_graph(case, row) == {(0, 2)}
    incomplete = {**row, "witnesses": row["witnesses"][:1]}
    assert not _fit_graph(case, incomplete)
    with pytest.raises(ValueError, match="common pose"):
        _fit_graph(case, {**row, "baseline_a": vector_record((-4, 2, -3))})


def test_obstruction_exact_inverse_tampering_and_strict_margin():
    # The nine selected rows are a permutation of the coordinate basis.
    axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    a = (axes,) * 3
    b = tuple((axis,) * 3 for axis in axes)
    case = SearchCase("word_basis", a, b, 3e-5, "all_epochs", 0, 0, 0)
    mapping = (0, 1, 2)
    proof = propose_obstruction(case, mapping)["certificate"]
    assert proof is not None
    _obstruction(case, mapping, proof)
    bad = deepcopy(proof)
    bad["inverse"][0][0] = [2, 1]
    with pytest.raises(ValueError, match="inverse disagrees"):
        _obstruction(case, mapping, bad)
    with pytest.raises(ValueError, match="strict contradiction"):
        _obstruction(SearchCase("word_basis", a, b, 0.25, "all_epochs", 0, 0, 0), mapping, proof)


def _blank_evidence(case, arm, cutoff=False):
    coverage = partition(case)
    contract = comparison_contract(case, arm, cutoff=cutoff)
    pose_ids, cell_ids = schedules(case, coverage, arm)
    midpoints, nodes = coverage["midpoints"], coverage["nodes"]
    poses = []
    for key in pose_ids:
        if key in nodes:
            q, _, vertices = _cell_center(nodes[key], midpoints)
            baseline = tuple(sum(values) for values in zip(*vertices, strict=True))
            poses.append({"cell_id": key, "quaternion_wxyz": vector_record(q),
                          "baseline_a": vector_record(baseline), "witnesses": []})
        else:
            poses.append({"cell_id": key, "unavailable": True})
    cells = [{"cell_id": key, "quaternion_wxyz": vector_record(_cell_center(nodes[key], midpoints)[0]),
              "exclusions": []} for key in cell_ids]
    attempts = [{"mapping": list(mapping), "certificate": None}
                for mapping in full_mappings(case)[:contract["obstruction_budget"]]]
    return {"coverage": coverage, "contract": contract, "poses": poses, "cells": cells, "obstructions": attempts}


def test_unproved_hypotheses_and_unchecked_cells_stay_possible(cases):
    case = cases["partial_only"]
    for cutoff, attempts in ((True, 12), (False, 120)):
        evidence = _blank_evidence(case, "joint_bound", cutoff)
        summary = replay_adaptation(case, evidence, "joint_bound", cutoff=cutoff)
        assert summary["obstruction_attempts"] == attempts
        assert summary["coverage"]["unchecked_cells"] == 40
        assert len(summary["possible_full_mappings"]) == 120
        assert summary["interval"] == [0, 5]
        assert summary["state"] == "undetermined"
        assert summary["full_mapping_scan_complete"] is not cutoff


@pytest.mark.parametrize(("problem", "error"), [
    ("missing_cell", "coverage does not reconstruct"),
    ("overrun", "registered prefix"),
    ("reorder", "canonical mapping prefix"),
    ("unavailable", "unavailable pose marker"),
])
def test_replay_rejects_invalid_coverage_schedule_or_mapping_prefix(cases, problem, error):
    case = cases["partial_only"]
    evidence = _blank_evidence(case, "joint_bound", True)
    if problem == "missing_cell":
        evidence["coverage"]["frontier_ids"].pop()
    elif problem == "overrun":
        evidence["obstructions"].append({"mapping": list(full_mappings(case)[12]), "certificate": None})
    elif problem == "reorder":
        evidence["obstructions"][0], evidence["obstructions"][1] = evidence["obstructions"][1], evidence["obstructions"][0]
    else:
        evidence["poses"][-1]["unavailable"] = False
    with pytest.raises(ValueError, match=error):
        replay_adaptation(case, evidence, "joint_bound", cutoff=True)
