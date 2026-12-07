"""Safety and matched-budget controls for the artificial rotation experiment."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.f16_search_contract import vector_record
from f16_wide_rotation_audit_20261122 import (
    FIXTURE, ROOT, ROUTE, SPHERE, _accept_checked_pair, _boundary_witness, analyze, load_fixture, make_state,
)
from f16_wide_rotation_support_20261122 import center_box, evaluate_separator, projection_interval


@pytest.fixture(scope="module")
def fixture():
    return load_fixture(ROOT / FIXTURE)


def test_both_axis_turns_have_the_correct_projection_sign():
    for x, expected in ((F(-1, 2), -1), (F(0), 0), (F(1, 2), 1)):
        vector = vector_record((x, F(0), F(0)))
        node = {"rotation_lower": vector, "rotation_upper": vector}
        result = projection_interval(node, (0, 0, 1), (0, 1, 0))
        assert result.lower <= expected <= result.upper
        assert result.upper - result.lower < F(1, 2**80)


def test_off_axis_projection_contains_closed_box_corners_and_interior():
    box = ((F(3, 4), F(1)), (F(-1), F(-7, 8)), (F(7, 8), F(1)))
    node = {"rotation_lower": vector_record(lo for lo, _ in box),
            "rotation_upper": vector_record(hi for _, hi in box)}
    v, m = (-2, 5, 3), (3, 1, -2)
    cells = [np.linspace(float(a), float(b), 5) for a, b in box]
    pts = np.asarray(list(product(*cells)))
    observed = Rotation.from_rotvec(np.pi * pts).apply(m) @ v
    result = projection_interval(node, v, m)
    assert float(result.lower) <= np.min(observed)
    assert np.max(observed) <= float(result.upper)


def test_matched_budgets_change_local_only_and_preserve_all_descendants(fixture):
    result = analyze(*fixture)
    assert result["global_interval_before"] == result["global_interval_after"] == [1, 2]
    rows = result["parent_pairs"]
    assert [rows[str(cap)]["radius"]["local_upper"] for cap in (0, 24, 64)] == [2, 2, 1]
    assert [rows[str(cap)]["projection"]["local_upper"] for cap in (0, 24, 64)] == [2, 2, 1]
    for arm in ("radius", "projection"):
        certified = rows["64"][arm]
        assert certified["excluded_edges"] == [[0, 0], [1, 0]]
        edge = certified["edges"]["0,0"]
        assert edge["covered_leaves"] == edge["internal_splits"] + 1
        assert edge["checked_boxes"] == 2 * edge["internal_splits"] + 1
    assert len(result["inherited"]) == 8
    assert set(result["inherited"]) == {f"{ROUTE}{d}:{SPHERE}/{k}" for d in (0, 1) for k in range(4)}
    assert result["boundary_witness"]["replayed_finite_point"]


def test_finite_boundary_witness_rejects_relocated_center_certificate(fixture):
    case, normal = fixture
    state = make_state(case)
    _boundary_witness(state, normal)
    node = state.node(ROUTE, SPHERE)
    args = (state.midpoints, case.bearing_a[0][1], case.bearing_b[0][1], normal, case.epsilon_rad)
    assert evaluate_separator(center_box(node), *args, arm="projection", split_cap=0)["status"] == "excluded"
    assert evaluate_separator(node, *args, arm="projection", split_cap=64)["status"].startswith("retain_")
    with pytest.raises(ValueError, match="contradicts the boundary witness"):
        _accept_checked_pair(state, {"excluded_edges": [[1, 1]]})


def test_unproved_sphere_support_and_out_of_contract_caps_cannot_delete(fixture):
    case, normal = fixture
    state = make_state(case)
    node = state.node(ROUTE, "T7")
    args = (node, state.midpoints, case.bearing_a[0][0], case.bearing_b[0][0], normal, case.epsilon_rad)
    assert evaluate_separator(*args, arm="projection", split_cap=64)["status"] == "retain_sphere_support_uncertified"
    with pytest.raises(ValueError, match="split budget"):
        evaluate_separator(*args, arm="projection", split_cap=65)
