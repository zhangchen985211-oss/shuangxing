import json
from fractions import Fraction

from dualstar.evaluation.f16_cell_replay import rotation_margin

import f16_native_wedge_n5_comparison_20261122 as comparison


def test_frozen_n5_trace_has_no_new_wedge_edges_or_upper_bound_gain():
    result = comparison.evaluate()
    paired = result["paired_results"]
    assert result["status"] == "PASS_ARTIFICIAL_WEDGE_PAIRED_AUDIT_NO_ADDITIONAL_PRUNING"
    assert paired["probe_count"] == 65
    assert paired["wedge_supported_probe_count"] == 30
    assert paired["pair_status_counts"] == {
        "disjoint": 179,
        "intersect": 287,
        "unsupported": 284,
        "unsupported_rotation_radius": 875,
    }
    assert paired["wedge_disjoint_edge_decisions"] == 179
    assert paired["probes_with_wedge_disjoint_edges"] == 26
    assert paired["new_edge_exclusions"] == 0
    assert paired["matching_upper_improved_probes"] == 0
    assert paired["center_witness_conflicts"] == 0
    assert result["baseline_summary"]["interval"] == [5, 5]
    assert result["baseline_summary"]["identity"] == "unresolved"
    assert result["baseline_summary"]["confirmed_match"] is False


def test_negative_mix_handles_strict_signs_and_two_active_halfspaces():
    assert comparison._negative_mix((((2, 2), (-3, -3), (-5, -5)),
                                     ((-3, -3), (2, 2), (-5, -5)))) == Fraction(1, 2)
    # At the maximum's minimum (1/2), the first two generator dots meet at 0.
    # A closed boundary contact must never become a deletion.
    assert comparison._negative_mix((((2, 2), (-2, -2), (-5, -5)),
                                     ((-2, -2), (2, 2), (-5, -5)))) is None
    assert comparison._negative_mix((((-4, -1), (-2, -1), (-5, 0)),
                                     ((-2, 1), (-2, 1), (-5, 1)))) is None


def test_widened_wedge_does_not_reuse_the_fixed_center_decision():
    path = comparison.ROOT / "runs/20261121_f16_original_wedge_v2/public/cases.jsonl"
    with path.open(encoding="utf-8") as handle:
        row = next(row for line in handle if (row := json.loads(line))["case_id"]
                   == "fixed_0.01_identity_thin_outside")
    u, v = (tuple(map(Fraction, row[key])) for key in ("u", "v"))
    vertices = tuple(tuple(map(Fraction, ray)) for ray in row["vertices"])
    epsilon = Fraction(row["epsilon_a_rad"])

    def classify(halfwidth):
        cell = {"rotation_lower": [[-1, halfwidth]] * 3, "rotation_upper": [[1, halfwidth]] * 3}
        margin = rotation_margin(cell, (1, 0, 0, 0))
        relaxed = epsilon + margin.halfwidth_upper_rad + margin.center_error_upper_rad
        return comparison.bracket_wedge(u, v, vertices, epsilon, relaxed)

    assert comparison.bracket_wedge(u, v, vertices, epsilon, epsilon)["status"] == "disjoint"
    assert classify(2**30)["status"] == "intersect"
    narrow = classify(2**36)
    assert narrow["status"] == "disjoint"
    assert comparison._negative_mix(narrow["dot_grid_intervals"]) is not None
