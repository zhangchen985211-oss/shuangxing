from fractions import Fraction as F

import audit_f16_wedge_rotation_bridge_20261121 as bridge


def test_registered_product_roster_covers_pairs_angles_widths_and_sphere_roots():
    rows = bridge._fixture_rows()
    assert len(rows) == 256
    assert len({row["case_id"] for row in rows}) == 256
    assert {tuple(row["rotation_halfwidth"]) for row in rows} == {
        (1, 16), (1, 64), (1, 256), (1, 1024)
    }
    assert {row["translation_root"] for row in rows} == {f"R{i:02}" for i in range(8)}


def test_each_proposed_separator_replays_for_the_whole_nonzero_rotation_cell():
    ledger = bridge._ledger({})
    selected = [
        row for row in bridge._fixture_rows()
        if row["pair_index"] == 0 and row["epsilon_rad"] == 0.01
        and row["rotation_halfwidth"] == [1, 64]
    ]
    outcomes = [bridge.evaluate_case(row, ledger) for row in selected]
    assert len(outcomes) == 8
    assert sum(row["proposal_count"] for row in outcomes) > 0
    assert all(row["all_proposals_independently_accepted"] for row in outcomes)
    assert all(row["proposal_count"] == row["whole_product_cell_replay_count"] for row in outcomes)


def test_known_finite_witness_survives_all_adjacent_sphere_cells():
    control = bridge.evaluate_witness_control()
    assert control["finite_witness_independently_replayed"]
    assert control["all_witness_cells_retained"]
    assert [row["translation_root"] for row in control["adjacent_translation_roots"]] == [
        "R00", "R01", "R02", "R03"
    ]
    assert all(row["accepted_exclusions"] == 0 for row in control["adjacent_translation_roots"])


def test_fixture_rotation_cells_are_nonzero_and_inside_global_axis_angle_domain():
    for row in bridge._fixture_rows():
        width = F(*row["rotation_halfwidth"])
        assert 0 < width <= F(1, 16)
        assert -1 <= -width < width <= 1


def test_interval_bracket_matches_the_registered_fixed_pose_reference_roster():
    ledger = bridge._ledger({})
    rows = [row for row in bridge._fixture_rows() if row["rotation_halfwidth"] == [1, 1024]]
    outcomes = [bridge.evaluate_case(row, ledger) for row in rows]
    assert len(outcomes) == 64
    assert all(row["center_pose_paper_wedge_status"] == row["center_pose_interval_bracket_status"]
               for row in outcomes)


def test_frozen_snapshot_worker_and_replay(tmp_path):
    manifest = {
        **bridge.PARENTS,
        **{name: bridge.digest(bridge.ROOT / name) for name in bridge.SOURCES},
    }
    bridge.proposal.base._copy_files(bridge.ROOT, tmp_path, manifest)
    bridge.prepare(tmp_path)
    bridge.run(root=tmp_path)
    bridge.run(compare=True, root=tmp_path)
    result = bridge.read(tmp_path / bridge.RUN / "analysis.json")
    assert result["status"] == "PASS_F16_WEDGE_ROTATION_CELL_BRIDGE"
    assert result["product_cell_count"] == 256


def test_rational_fixed_pose_bracket_replays_all_115_prior_cases():
    result = bridge.evaluate_fixed_bracket_crosscheck(bridge.ROOT)
    assert result["all_cases_match_frozen_high_precision_reference"]
    assert result["status_counts"] == {
        "intersect": 57, "disjoint": 55, "unsupported": 3, "unresolved": 0
    }
