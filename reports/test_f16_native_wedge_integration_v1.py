"""Regression and hostile-evidence checks for the artificial native F16 gate."""

from copy import deepcopy
from pathlib import Path

import pytest

from f16_native_wedge_integration_v1_produce import produce
from f16_native_wedge_integration_v1_replay import (
    ARMS,
    BOUNDARY_INDEX,
    SETUP,
    evaluate,
    load_cases,
    replay_case,
)


FIXTURE = Path(__file__).resolve().parents[1] / "configs/f16_wedge_product_boundary_20261122.json"


@pytest.fixture(scope="module")
def pair():
    return load_cases(FIXTURE), produce(FIXTURE)


def test_paired_arms_verify_local_bound_and_competition_state(pair):
    _, evidence = pair
    result = evaluate(FIXTURE, evidence)
    assert result["status"] == "passed_artificial_native_wedge_integration"

    strict = result["cases"]["strict_boundary"]
    assert strict["separator"]["boundary_probe"]["new_edges"] == []
    assert strict["separator_wedge"]["boundary_probe"]["new_edges"] == [[0, 0]]
    assert strict["separator_wedge"]["boundary_probe"]["upper"] == 1
    assert strict["separator_wedge"]["inherited_cells"] == 8
    assert strict["separator_wedge"]["followup_action"][1:] == ["R0", "T0"]
    assert strict["separator"]["followup_action"][1:] == ["R11100000000", "T3/0"]
    assert strict["separator_wedge"]["pre_probe_interval"] == [1, 2]

    retain = result["cases"]["retain_after_widening"]
    assert retain["separator_wedge"]["boundary_probe"]["widened_status"] == "intersect"
    assert retain["separator_wedge"]["boundary_probe"]["new_edges"] == []

    unresolved = result["cases"]["competition_unresolved"]
    assert unresolved["separator"]["identity"] == "unresolved"
    assert unresolved["separator_wedge"]["boundary_probe"]["forbidden_upper"] == [1, 1]
    assert unresolved["separator_wedge"]["identity"] == "unresolved"

    ambiguous = result["cases"]["competition_ambiguous"]
    assert ambiguous["separator"]["identity"] == "ambiguous"
    assert ambiguous["separator_wedge"]["identity"] == "ambiguous"
    assert ambiguous["separator_wedge"]["competition"]["upper"] == 2


@pytest.mark.parametrize("damage", ["weight", "edge", "warmup", "summary"])
def test_independent_replay_rejects_tampered_wedge_evidence(pair, damage):
    cases, evidence = pair
    damaged = deepcopy(evidence)
    record = damaged["cases"]["strict_boundary"]["separator_wedge"]
    if damage == "weight":
        probe = record["events"][BOUNDARY_INDEX]
        probe["wedge"][0]["weight"] = [0, 1]
    elif damage == "edge":
        probe = record["events"][BOUNDARY_INDEX]
        probe["wedge"][0]["edge"] = [0, 1]
    elif damage == "warmup":
        record["events"][0]["action"] = ["rotate", "R", None]
    else:
        record["summary"]["interval"][1] = 1
    with pytest.raises(ValueError):
        replay_case(cases["strict_boundary"], ARMS[1], record)
