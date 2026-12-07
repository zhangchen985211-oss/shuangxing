"""Check the budget obstruction against frozen native v2 artifacts."""

from f16_native_rotation_budget_20261122 import audit


def test_frozen_v2_schedule_hits_the_full_graph_fallback():
    result = audit()
    assert len(result["cases"]) == 3
    for case in result["cases"].values():
        assert case["rotation_depths"] == [2]
        assert case["probes"] == 12
        assert case["halfwidth_upper_min_rad"] > 3
        assert case["verified_exclusions"] == 0
    assert result["project_observations_read"] is False
    assert result["solver_runs"] == 0


def test_longest_side_bisection_cannot_make_all_leaves_eligible_in_budget():
    result = audit()
    assert result["split_budget_including_sphere_splits"] == 24
    assert result["shallowest_rotation_leaf_depth_at_most"] == 4
    assert result["shallow_rotation_radius_lower_rad_display"] > 2
    assert [
        (gate["bound"], gate["minimum_depth_ignoring_center_error"],
         gate["minimum_rotation_splits_to_reach_depth_in_every_leaf"])
        for gate in result["necessary_depth_gates"]
    ] == [("separator/pi_over_two", 6, 63), ("interval_wedge/one_radian", 8, 255)]
