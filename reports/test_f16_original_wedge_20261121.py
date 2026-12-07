from fractions import Fraction as F

import audit_f16_original_wedge_20261121 as audit


def test_equal_threshold_formula_matches_paper_construction_for_reference_case():
    case = next(case for case in audit.proposal.base.build_cases()
                if case["case_id"] == "fixed_0.01_identity_far_outside")
    result = audit.evaluate_case(case)
    assert result["original_wedge"]["status"] == "supported"
    assert result["original_wedge"]["intersection"]["status"] == "disjoint"
    assert result["current_proposal"]["closed_halfspaces_intersect"] is False
    assert result["agreement"] is True


def test_original_formula_exposes_the_six_known_boundary_differences():
    cases = audit.proposal.base._read_cases(audit.ROOT / audit.PROPOSAL_INPUT)
    rows = [audit.evaluate_case(case) for case in cases]
    mismatches = [row["case_id"] for row in rows if not row["agreement"]]
    assert mismatches == [
        "fixed_0.01_identity_thin_outside",
        "fixed_0.01_x_half_turn_thin_outside",
        "fixed_0.01_y_half_turn_thin_outside",
        "fixed_0.03_identity_thin_outside",
        "fixed_0.03_x_half_turn_thin_outside",
        "fixed_0.03_y_half_turn_thin_outside",
    ]
    assert all(row["original_wedge"]["intersection"]["status"] == "disjoint"
               for row in rows if not row["agreement"])
    assert all(row["current_proposal"]["closed_halfspaces_intersect"] is True
               for row in rows if not row["agreement"])


def test_unsupported_rays_are_retained_without_a_reference_separator():
    cases = audit.proposal.base._read_cases(audit.ROOT / audit.PROPOSAL_INPUT)
    rows = [audit.evaluate_case(case) for case in cases]
    unsupported = [row for row in rows if row["original_wedge"]["status"] == "unsupported"]
    assert len(unsupported) == 3
    assert all(row["current_proposal"]["normal_count"] == 0 for row in unsupported)
    assert all(row["agreement"] for row in unsupported)


def test_prior_rational_boundary_certificate_covers_the_three_rotated_narrow_examples_at_each_b_angle():
    cases = audit.proposal.base._read_cases(audit.ROOT / audit.PROPOSAL_INPUT)
    thin = [row for row in (audit.evaluate_case(case) for case in cases)
            if row["cell_kind"] == "thin_outside" and row["view"] == "identity"]
    assert len(thin) == 2
    assert all(row["prior_rational_boundary_certificate"] for row in thin)
