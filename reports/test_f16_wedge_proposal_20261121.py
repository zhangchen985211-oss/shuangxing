import pytest

from audit_f16_wedge_proposal_20261121 import (
    EPS_A,
    MARGIN_BITS,
    Q,
    U,
    V,
    _cones,
    _contact_vertices,
    _separator,
    _as_tuple,
    build_cases,
    evaluate_case,
    evaluate_controls,
    propose_normals,
)
from dualstar.baselines import f16_local as local
from dualstar.evaluation.f16_local_replay import verify_exclusion
from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects


def test_current_margin_proposal_is_exactly_the_production_proposal():
    for case in build_cases():
        cones = _cones(case)
        assert local._support_normals(cones) == propose_normals(cones, 30)


def test_registered_inputs_have_stable_bounded_counts():
    cases = build_cases()
    assert len(cases) == 115
    assert sum(case["family"] == "fixed_rotated_boundary_control" for case in cases) == 18
    assert sum(case["family"] == "fixed_seed_varied_views" for case in cases) == 96
    assert cases == build_cases()


def test_tighter_proposal_recovers_all_six_strict_thin_boundary_exclusions():
    thin = [case for case in build_cases() if case["cell_kind"] == "thin_outside"]
    assert len(thin) == 6
    for case in thin:
        result = evaluate_case(case)["proposal"]
        assert result["30"]["closed_halfspaces_intersect"]
        assert result["42"]["strict_separator_found"]
        assert result["42"]["independent_rational_replay"]


@pytest.mark.parametrize("margin_bits", MARGIN_BITS)
def test_exact_contact_is_retained_without_a_strict_separator(margin_bits):
    case = {"u": _as_tuple(U), "v": _as_tuple(V), "epsilon_a_rad": EPS_A,
            "epsilon_b_rad": 0.01}
    cones = _cones(case)
    normals = propose_normals(cones, margin_bits)
    _, vertices = _contact_vertices(*normals)
    assert wedge_triangle_intersects(normals, vertices)
    assert _separator(cones, vertices, normals) is None
    assert all(not verify_exclusion(U, V, Q, vertices, EPS_A, normal, epsilon_b_rad=0.01)
               for normal in normals)


def test_near_parallel_and_right_angle_fallbacks_remain_unknown():
    controls = evaluate_controls()
    statuses = {row["control_id"]: row.get("production_status") for row in controls}
    assert statuses["control_near_zero_disparity"] == "unknown"
    assert statuses["control_b_threshold_pi_over_2"] == "unknown"


def test_all_fixed_seed_varied_views_have_consistent_exact_oracle_and_replay():
    varied = [case for case in build_cases() if case["family"] == "fixed_seed_varied_views"]
    assert len(varied) == 96
    for case in varied:
        result = evaluate_case(case)["proposal"]
        for bits in MARGIN_BITS:
            assert result[str(bits)]["strict_separator_found"] == result[str(bits)]["independent_rational_replay"]
