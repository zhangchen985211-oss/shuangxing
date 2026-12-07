from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import math

import pytest

from dualstar.evaluation.exact_coverage_replay import (
    read_jsonl,
    strict_json_bytes,
    verify_coverage_tree,
)


_VERSION = 4
_N = 3
_INCUMBENT = (0, 1, 2)
_COMPETING = [1, 0, 2]


def _root(rotation: int, axis: int, sign: int) -> dict:
    cell_id = f"r{rotation}_t{axis}_{sign:+d}"
    return {
        "cell_id": cell_id,
        "rotation_chart": rotation,
        "translation_axis": axis,
        "translation_sign": sign,
        "lower": [-1., -1., -1., -1., -1.],
        "upper": [1., 1., 1., 1., 1.],
        "parent_id": None,
        "depth": 0,
        "status": "active",
        "children": [],
        "incumbent_version": _VERSION,
        "competition_incumbent_version": _VERSION,
        "lower_all_integer": 0,
        "lower_comp_integer": 0,
        "competing_mapping": list(_COMPETING),
        "bound_status": "numerical_bound_only",
        "precision_mode": "prototype_float64",
        "interval_certified": False,
    }


def _longest_split(nodes: dict[str, dict], parent_id: str, *,
                   leaf_statuses=("active", "unresolved")) -> tuple[str, str]:
    parent = nodes[parent_id]
    lower = [Fraction.from_float(value) for value in parent["lower"]]
    upper = [Fraction.from_float(value) for value in parent["upper"]]
    widths = [high - low for low, high in zip(lower, upper)]
    dimension = max(range(5), key=widths.__getitem__)
    midpoint = lower[dimension] + widths[dimension] / 2
    children = []
    for side, status in enumerate(leaf_statuses):
        child_id = f"{parent_id}d{dimension}{side}"
        child_lower, child_upper = list(lower), list(upper)
        if side == 0:
            child_upper[dimension] = midpoint
        else:
            child_lower[dimension] = midpoint
        child = {
            **{key: parent[key] for key in (
                "rotation_chart", "translation_axis", "translation_sign",
                "incumbent_version", "precision_mode", "interval_certified",
            )},
            "cell_id": child_id,
            "lower": [float(value) for value in child_lower],
            "upper": [float(value) for value in child_upper],
            "parent_id": parent_id,
            "depth": parent["depth"] + 1,
            "status": status,
            "children": [],
            "competition_incumbent_version": _VERSION,
            "lower_all_integer": 0,
            "lower_comp_integer": 0,
            "competing_mapping": list(_COMPETING),
            "bound_status": "numerical_bound_only",
        }
        nodes[child_id] = child
        children.append(child_id)
    parent["status"] = "split"
    parent["children"] = children
    return tuple(children)


def _tree(*, split_roots=1, split_depth=1) -> dict[str, dict]:
    nodes = {
        f"r{rotation}_t{axis}_{sign:+d}": _root(rotation, axis, sign)
        for rotation in range(4) for axis in range(3) for sign in (-1, 1)
    }
    for root_id in sorted(nodes)[:split_roots]:
        parent_id = root_id
        for _ in range(split_depth):
            parent_id = _longest_split(nodes, parent_id)[0]
    return nodes


def _verify(nodes, *, incumbent_mapping=_INCUMBENT, expected_version=_VERSION):
    return verify_coverage_tree(
        nodes,
        expected_version=expected_version,
        incumbent_mapping=incumbent_mapping,
        expected_n=_N,
    )


def test_exact_tree_accepts_24_roots_and_mixed_active_unresolved_leaves():
    nodes = _tree(split_roots=2, split_depth=2)

    report = _verify(nodes)

    assert report["coverage_tree_verified"]
    assert report["root_count"] == 24
    assert report["node_count"] == len(nodes)
    assert report["split_count"] == 4
    assert report["frontier_count"] == 28
    assert report["active_count"] > 0
    assert report["unresolved_count"] > 0
    assert report["pruned_count"] == report["proven_count"] == 0
    assert report["interval_certified"] is False


def test_unevaluated_root_cover_without_an_incumbent_is_valid():
    nodes = _tree(split_roots=0)
    for node in nodes.values():
        node.update(incumbent_version=0, competition_incumbent_version=None,
                    lower_comp_integer=None, competing_mapping=None,
                    bound_status="not_evaluated")

    report = _verify(nodes, incumbent_mapping=None, expected_version=0)

    assert report["root_count"] == report["frontier_count"] == 24
    assert report["split_count"] == 0


@pytest.mark.parametrize("mutation", ["missing_root", "missing_child", "orphan"])
def test_tree_rejects_missing_or_unattached_cells(mutation):
    nodes = _tree()
    if mutation == "missing_root":
        del nodes["r3_t2_-1"]
    elif mutation == "missing_child":
        parent = next(node for node in nodes.values() if node["status"] == "split")
        del nodes[parent["children"][1]]
    else:
        root_id = next(key for key, node in sorted(nodes.items())
                       if node["parent_id"] is None and node["status"] == "active")
        detached = {root_id: deepcopy(nodes[root_id])}
        orphan_id = _longest_split(detached, root_id)[0]
        orphan = detached[orphan_id]
        orphan["status"] = "active"
        orphan["children"] = []
        nodes[orphan_id] = orphan

    with pytest.raises(ValueError):
        _verify(nodes)


def test_tree_rejects_duplicate_child_references_and_a_child_reused_by_two_parents():
    repeated = _tree()
    first_parent = next(node for node in repeated.values() if node["status"] == "split")
    first_parent["children"][1] = first_parent["children"][0]

    reused = _tree(split_roots=2)
    parents = [node for node in reused.values() if node["status"] == "split"]
    parents[1]["children"][0] = parents[0]["children"][0]

    for nodes in (repeated, reused):
        with pytest.raises(ValueError):
            _verify(nodes)


@pytest.mark.parametrize("mutation", ["stale_node", "stale_competition", "parent_mismatch", "cycle_edge"])
def test_tree_rejects_stale_versions_and_broken_parent_graph(mutation):
    nodes = _tree()
    parent = next(node for node in nodes.values() if node["status"] == "split")
    child = nodes[parent["children"][0]]
    if mutation == "stale_node":
        child["incumbent_version"] = _VERSION - 1
    elif mutation == "stale_competition":
        child["competition_incumbent_version"] = _VERSION - 1
    elif mutation == "parent_mismatch":
        child["parent_id"] = "r3_t2_+1"
    else:
        parent["children"][0] = parent["cell_id"]

    with pytest.raises(ValueError):
        _verify(nodes)


@pytest.mark.parametrize("bad_version", [True, 1.])
def test_competition_version_must_be_an_integer_even_when_numerically_equal(bad_version):
    nodes = _tree()
    for node in nodes.values():
        node["incumbent_version"] = 1
        node["competition_incumbent_version"] = 1
    nodes["r3_t2_+1"]["competition_incumbent_version"] = bad_version

    with pytest.raises(ValueError):
        _verify(nodes, expected_version=1)


@pytest.mark.parametrize("mutation", ["endpoint_ulp", "gap", "overlap"])
def test_tree_requires_exact_child_endpoints_without_gaps_or_overlaps(mutation):
    nodes = _tree()
    parent = next(node for node in nodes.values() if node["status"] == "split")
    left, right = (nodes[key] for key in parent["children"])
    split_dimension = int(parent["children"][0].rsplit("d", 1)[1][0])
    boundary = left["upper"][split_dimension]
    adjacent = math.nextafter(boundary, math.inf)

    if mutation == "endpoint_ulp":
        left["upper"][(split_dimension + 1) % 5] = math.nextafter(
            left["upper"][(split_dimension + 1) % 5], -math.inf
        )
    elif mutation == "gap":
        right["lower"][split_dimension] = adjacent
    else:
        left["upper"][split_dimension] = adjacent

    with pytest.raises(ValueError):
        _verify(nodes)


@pytest.mark.parametrize("status", ["pruned", "proven"])
def test_tree_never_accepts_false_pruned_or_proven_cells(status):
    nodes = _tree()
    nodes["r0_t0_-1"]["status"] = status

    with pytest.raises(ValueError, match="proven, pruned"):
        _verify(nodes)


def test_tree_rejects_children_on_a_leaf_and_malformed_competition_mapping():
    with_leaf_children = _tree()
    leaf = with_leaf_children["r3_t2_+1"]
    leaf["children"] = ["missing-child"]
    bad_competitor = _tree()
    bad_competitor["r3_t2_+1"]["competing_mapping"] = [0, 0, 2]

    for nodes in (with_leaf_children, bad_competitor):
        with pytest.raises(ValueError):
            _verify(nodes)


@pytest.mark.parametrize("bad_mapping", [(False, 1, 2), (0., 1., 2.), (0, 1)])
def test_tree_rejects_noninteger_or_incomplete_incumbent_mapping(bad_mapping):
    with pytest.raises(ValueError):
        _verify(_tree(), incumbent_mapping=bad_mapping)


@pytest.mark.parametrize("raw", [
    b'{"x":1,"x":2}',
    b'{"unknown":{"x":1,"x":2}}',
    b'{"x":NaN}',
    b'{"x":Infinity}',
    b'{"x":1e999}',
])
def test_strict_json_rejects_duplicate_keys_and_nonfinite_numbers(raw):
    with pytest.raises((ValueError, OverflowError)):
        strict_json_bytes(raw)


def test_read_jsonl_requires_nonblank_object_rows_and_uses_strict_json(tmp_path):
    valid = tmp_path / "valid.jsonl"
    valid.write_bytes(b'{"cell_id":"a"}\n{"cell_id":"b"}\n')
    assert read_jsonl(valid) == [{"cell_id": "a"}, {"cell_id": "b"}]

    invalid_contents = (
        b'{"cell_id":"a"}\n\n',
        b'{"cell_id":"a","cell_id":"b"}\n',
        b'{"unknown":{"value":1,"value":2}}\n',
        b'[]\n',
        b'{"bound":1e999}\n',
    )
    for index, contents in enumerate(invalid_contents):
        invalid = tmp_path / f"invalid-{index}.jsonl"
        invalid.write_bytes(contents)
        with pytest.raises(ValueError):
            read_jsonl(invalid)
