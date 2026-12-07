"""Regression and hostile-evidence controls for the artificial wedge boundary."""

from copy import deepcopy
from pathlib import Path

import pytest

from f16_wedge_product_boundary_produce_20261122 import produce
from f16_wedge_product_boundary_replay_20261122 import (
    ROUTE, evaluate, load_cases, replay_prefix,
)


FIXTURE = Path(__file__).resolve().parents[1] / "configs/f16_wedge_product_boundary_20261122.json"


@pytest.fixture(scope="module")
def pair():
    return load_cases(FIXTURE), produce(FIXTURE)


def test_paired_wedge_replay_changes_only_the_expected_local_upper(pair):
    cases, evidence = pair
    rows = evaluate(cases, evidence)["cases"]
    strict = rows["strict_boundary"]
    assert strict["paired_probe"]["center_witnesses"] == [[0, 1], [1, 1]]
    assert strict["paired_probe"]["new_edges"] == [[0, 0]]
    assert len(strict["final_inherited_edges"]) == 8
    assert rows["retain_after_widening"]["paired_probe"]["widened_status_00"] == "intersect"
    assert rows["existing_separator_control"]["paired_probe"]["new_edges"] == []


@pytest.mark.parametrize("damage", ["nonseparating_weight", "witness_edge", "other_cell", "center_only"])
def test_invalid_or_relocated_wedge_evidence_is_rejected(pair, damage):
    cases, evidence = pair
    name = "retain_after_widening" if damage == "center_only" else "strict_boundary"
    events = deepcopy(evidence["events"][name])
    probe = events[len(ROUTE)]
    if damage == "nonseparating_weight":
        probe["wedge"][0]["weight"] = [0, 1]
    elif damage == "witness_edge":
        probe["wedge"][0]["edge"] = [0, 1]
    elif damage == "other_cell":
        probe["bound"]["cell_id"] += ":changed"
    else:
        probe["wedge"].insert(0, deepcopy(evidence["events"]["strict_boundary"][len(ROUTE)]["wedge"][0]))
    with pytest.raises(ValueError, match="(Wedge certificate|proof belongs)"):
        replay_prefix(cases[name], events, wedge=True)
