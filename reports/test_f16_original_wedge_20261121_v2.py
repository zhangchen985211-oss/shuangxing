import mpmath as mp

import audit_f16_original_wedge_20261121_v2 as audit


def test_equal_threshold_formula_matches_paper_directly():
    cases = audit.proposal.base._read_cases(audit.ROOT / audit.PROPOSAL_INPUT)
    checked = 0
    with mp.workdps(audit.MP_DPS):
        for case in cases:
            if case["epsilon_a_rad"] != case["epsilon_b_rad"]:
                continue
            generalized = audit._generalized_normals(case)
            direct = audit._paper_equal_normals(case)
            if generalized["status"] != "supported":
                continue
            assert direct["status"] == "supported"
            assert audit._normal_set_error(generalized["normals"], direct["normals"]) < mp.mpf("1e-90")
            checked += 1
    assert checked == 42


def test_closed_contact_is_not_reported_as_a_numerical_decision_failure():
    result = audit.classify(((mp.mpf("1"), mp.mpf("0"), mp.mpf("0")),),
                            ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    assert result["status"] == "intersect"
    assert result["boundary_contact"] is True
    assert result["near_boundary"] is False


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


def test_snapshot_worker_and_clean_replay(tmp_path):
    manifest = {
        **audit.PARENTS,
        **{name: audit.digest(audit.ROOT / name) for name in audit.SOURCES},
    }
    audit.proposal.base._copy_files(audit.ROOT, tmp_path, manifest)
    audit.prepare(tmp_path)
    audit.run(root=tmp_path)
    audit.run(compare=True, root=tmp_path)
    result = audit.read(tmp_path / audit.RUN / "analysis.json")
    assert result["status"] == "PASS_ORIGINAL_WEDGE_ANALYTIC_PREFLIGHT_V2"
    assert result["case_count"] == 115
    assert result["mismatch_count"] == 6
