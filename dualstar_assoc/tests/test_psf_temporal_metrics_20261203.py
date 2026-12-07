"""Entirely in-memory artificial temporal metrics tests; no project truth I/O."""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json
import math

import pytest

from v4_psf_temporal_metrics_20261203 import (
    POINT_MATCHING_RADIUS,
    _point_matches,
    score_case,
)


def _fixture(*, frame_ids=(0, 1, 2), identities=(11, 22)):
    """Construct public coordinates and independent label arrays from literals."""
    public = {
        "id": "artificial-temporal",
        "group": "synthetic-only",
        "selected_frames": [frame_ids[0], frame_ids[-1]],
    }
    for source in ("baseline", "refined"):
        public[f"{source}_frames"] = [
            {
                "frame": frame_id,
                "timestamp_s": float(frame_id),
                "peaks": [
                    {"location": {"u": float(slot * 10), "v": float(frame_id), "sigma": 0.1}}
                    for slot in range(len(identities))
                ],
            }
            for frame_id in frame_ids
        ]
    labels = {
        "truth_frames": [
            {
                "frame": frame_id,
                "points": [
                    {"identity": identity, "xy": [float(slot * 10), float(frame_id)]}
                    for slot, identity in enumerate(identities)
                ],
            }
            for frame_id in frame_ids
        ],
        "origins": {source: [list(identities) for _ in frame_ids] for source in ("baseline", "refined")},
        "required_identities": list(identities),
    }
    prediction = {
        "source": "baseline",
        "tracking": {
            "tracks": [
                {"track_id": f"track-{slot}", "stable": True, "observations": [[f, slot] for f in frame_ids]}
                for slot in range(len(identities))
            ],
            "events": [],
        },
    }
    return public, labels, prediction


def _assert_counts(actual, tp, fp, fn):
    assert actual == {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def _tracking(result):
    return {key: result[key] for key in (
        "eligible_tracks", "pure_complete_identity_ids",
        "impure_eligible_tracks", "identity_switches_eligible",
    )}


def test_perfect_case_is_json_compatible_and_does_not_mutate_inputs():
    inputs = _fixture()
    before = deepcopy(inputs)
    result = score_case(*inputs)
    assert inputs == before
    assert set(result) == {
        "point_counts", "association_counts", "eligible_tracks",
        "pure_complete_identity_ids", "impure_eligible_tracks",
        "identity_switches_eligible",
    }
    assert POINT_MATCHING_RADIUS == 0.35
    _assert_counts(result["point_counts"], 6, 0, 0)
    _assert_counts(result["association_counts"], 6, 0, 0)
    assert _tracking(result) == {
        "eligible_tracks": 2,
        "pure_complete_identity_ids": [11, 22],
        "impure_eligible_tracks": 0,
        "identity_switches_eligible": 0,
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_partial_points_are_scored_even_when_they_are_not_in_any_track():
    public, labels, prediction = _fixture()
    public["baseline_frames"][1]["peaks"][0]["location"]["u"] = 100.0
    prediction["tracking"]["tracks"] = []
    result = score_case(public, labels, prediction)
    _assert_counts(result["point_counts"], 5, 1, 1)
    _assert_counts(result["association_counts"], 0, 0, 6)
    assert result["eligible_tracks"] == 0


def test_unordered_peak_slots_follow_coordinates_and_source_origins():
    public, labels, prediction = _fixture()
    public["baseline_frames"][1]["peaks"].reverse()
    labels["origins"]["baseline"][1].reverse()
    for track in prediction["tracking"]["tracks"]:
        track["observations"][1][1] = 1 - track["observations"][1][1]
    result = score_case(public, labels, prediction)
    _assert_counts(result["point_counts"], 6, 0, 0)
    _assert_counts(result["association_counts"], 6, 0, 0)
    assert result["pure_complete_identity_ids"] == [11, 22]


def test_refined_origins_are_independent_of_baseline_and_of_point_matching():
    public, labels, prediction = _fixture()
    # Geometry stays perfect while refined's middle-frame origin assignment
    # differs. Reusing baseline origins would incorrectly report pure tracks.
    labels["origins"]["refined"][1] = [22, 11]
    baseline = score_case(public, labels, prediction)
    prediction["source"] = "refined"
    refined = score_case(public, labels, prediction)
    _assert_counts(baseline["point_counts"], 6, 0, 0)
    _assert_counts(refined["point_counts"], 6, 0, 0)
    _assert_counts(refined["association_counts"], 2, 4, 4)
    assert baseline["pure_complete_identity_ids"] == [11, 22]
    assert _tracking(refined) == {
        "eligible_tracks": 2,
        "pure_complete_identity_ids": [],
        "impure_eligible_tracks": 2,
        "identity_switches_eligible": 4,
    }


def test_refined_geometry_is_scored_from_refined_not_baseline():
    public, labels, prediction = _fixture()
    public["refined_frames"][0]["peaks"][0]["location"]["u"] = 1.0
    prediction["source"] = "refined"
    result = score_case(public, labels, prediction)
    _assert_counts(result["point_counts"], 5, 1, 1)
    _assert_counts(result["association_counts"], 6, 0, 0)
    assert result["pure_complete_identity_ids"] == [11, 22]


@pytest.mark.parametrize("middle,last,expected_switches", [(0, 1, 1), (1, 0, 2)])
def test_stable_endpoint_or_internal_identity_changes_are_impure(middle, last, expected_switches):
    public, labels, prediction = _fixture()
    prediction["tracking"]["tracks"] = [{
        "track_id": "mixed", "stable": True,
        "observations": [[0, 0], [1, middle], [2, last]],
    }]
    result = score_case(public, labels, prediction)
    assert _tracking(result) == {
        "eligible_tracks": 1,
        "pure_complete_identity_ids": [],
        "impure_eligible_tracks": 1,
        "identity_switches_eligible": expected_switches,
    }
    _assert_counts(result["association_counts"], 1, 2, 5)


@pytest.mark.parametrize("refs", [[[0, 0], [1, 0]], [[1, 0], [2, 0]]])
def test_missing_either_endpoint_excludes_track_but_keeps_its_association(refs):
    public, labels, prediction = _fixture()
    prediction["tracking"]["tracks"] = [{"track_id": "partial", "stable": True, "observations": refs}]
    result = score_case(public, labels, prediction)
    assert result["eligible_tracks"] == 0
    assert result["pure_complete_identity_ids"] == []
    _assert_counts(result["association_counts"], 1, 0, 5)


def test_unstable_track_counts_for_association_and_intermediate_gap_can_be_eligible():
    public, labels, prediction = _fixture()
    prediction["tracking"]["tracks"][0]["stable"] = False
    prediction["tracking"]["tracks"][1]["observations"] = [[0, 1], [2, 1]]
    result = score_case(public, labels, prediction)
    assert result["eligible_tracks"] == 1
    assert result["pure_complete_identity_ids"] == [22]
    _assert_counts(result["association_counts"], 4, 0, 2)


def test_null_clutter_never_makes_a_true_pair_or_a_pure_track():
    public, labels, prediction = _fixture()
    labels["origins"]["baseline"] = [[11, None], [None, None], [22, None]]
    result = score_case(public, labels, prediction)
    _assert_counts(result["association_counts"], 0, 6, 0)
    assert result["impure_eligible_tracks"] == 2
    assert result["identity_switches_eligible"] == 1
    assert result["pure_complete_identity_ids"] == []


def test_required_identities_only_filter_complete_credit_not_pair_recall():
    public, labels, prediction = _fixture()
    labels["required_identities"] = [11, 99]
    result = score_case(public, labels, prediction)
    assert result["eligible_tracks"] == 2
    assert result["pure_complete_identity_ids"] == [11]
    assert result["impure_eligible_tracks"] == 0
    _assert_counts(result["association_counts"], 6, 0, 0)


def test_split_tracks_leave_true_visible_pairs_as_false_negatives():
    public, labels, prediction = _fixture(identities=(11,))
    prediction["tracking"]["tracks"] = [
        {"track_id": 1, "stable": True, "observations": [[0, 0], [1, 0]]},
        {"track_id": 2, "stable": True, "observations": [[2, 0]]},
    ]
    _assert_counts(score_case(public, labels, prediction)["association_counts"], 1, 0, 2)


def test_explicit_noncontiguous_frame_ids_are_not_list_offsets():
    result = score_case(*_fixture(frame_ids=(4, 8, 12)))
    assert result["pure_complete_identity_ids"] == [11, 22]
    _assert_counts(result["association_counts"], 6, 0, 0)


def test_zero_denominators_are_json_null():
    result = score_case(*_fixture(identities=()))
    _assert_counts(result["point_counts"], 0, 0, 0)
    _assert_counts(result["association_counts"], 0, 0, 0)
    assert result["pure_complete_identity_ids"] == []
    assert "null" in json.dumps(result, allow_nan=False)


def test_empty_truth_and_nonempty_peaks_have_zero_precision_and_null_recall():
    public, labels, prediction = _fixture()
    for frame in labels["truth_frames"]:
        frame["points"] = []
    result = score_case(public, labels, prediction)
    _assert_counts(result["point_counts"], 0, 6, 0)


def test_empty_peaks_and_nonempty_truth_have_null_precision_and_zero_recall():
    public, labels, prediction = _fixture()
    for source in ("baseline", "refined"):
        for frame in public[f"{source}_frames"]:
            frame["peaks"] = []
        labels["origins"][source] = [[], [], []]
    prediction["tracking"]["tracks"] = []
    _assert_counts(score_case(public, labels, prediction)["point_counts"], 0, 0, 6)


def test_one_frame_endpoints_and_singletons_have_no_association_pairs():
    result = score_case(*_fixture(frame_ids=(7,), identities=(11,)))
    assert result["eligible_tracks"] == 1
    assert result["pure_complete_identity_ids"] == [11]
    _assert_counts(result["association_counts"], 0, 0, 0)


def test_radius_boundary_is_inclusive_without_accepting_outside_points():
    assert _point_matches([(0.35, 0.0)], [(0.0, 0.0)]) == [(0, 0)]
    assert _point_matches([(math.nextafter(0.35, math.inf), 0.0)], [(0.0, 0.0)]) == []


def test_matching_maximizes_cardinality_before_minimizing_distance():
    # Greedy nearest-first chooses peak 0 -> truth 0 and strands peak 1.
    assert set(_point_matches([(0.1, 0.0), (-0.2, 0.0)], [(0.0, 0.0), (0.4, 0.0)])) == {(0, 1), (1, 0)}


def test_maximum_matching_minimizes_distance_independent_of_truth_order():
    peaks = [(0.0, 0.0), (0.3, 0.0)]
    for truth in permutations([(0.01, 0.0), (0.29, 0.0)]):
        matches = _point_matches(peaks, list(truth))
        assert len(matches) == 2
        assert sum(math.dist(peaks[p], truth[t]) for p, t in matches) == pytest.approx(0.02)


def test_two_peaks_cannot_both_match_one_truth_point():
    public, labels, prediction = _fixture(frame_ids=(0,))
    public["baseline_frames"][0]["peaks"][1]["location"]["u"] = 0.1
    _assert_counts(score_case(public, labels, prediction)["point_counts"], 1, 1, 1)


@pytest.mark.parametrize("observations", [
    [[0, 0], [0, 0]],
    [[1, 0], [0, 0]],
    [[0, 0], [0, 1]],
    [[99, 0]],
    [[0, 99]],
    [[0, -1]],
    [[-1, 0]],
    [[True, 0]],
    [[0, False]],
    [[0.0, 0]],
    [[0, 0.0]],
    [[0]],
    [[0, 0, 0]],
    ["0,0"],
    None,
])
def test_invalid_missing_repeated_or_nonincreasing_refs_are_rejected(observations):
    public, labels, prediction = _fixture()
    prediction["tracking"]["tracks"] = [{"track_id": "bad", "stable": False, "observations": observations}]
    with pytest.raises(ValueError):
        score_case(public, labels, prediction)


def test_duplicate_across_tracks_is_rejected_even_when_track_is_unstable():
    public, labels, prediction = _fixture()
    prediction["tracking"]["tracks"].append({"track_id": "duplicate", "stable": False, "observations": [[1, 0]]})
    with pytest.raises(ValueError, match="duplicate observation reference"):
        score_case(public, labels, prediction)


@pytest.mark.parametrize("change", [
    lambda p, l, r: p.update(selected_frames=[0]),
    lambda p, l, r: p.update(selected_frames=[2, 0]),
    lambda p, l, r: p.update(selected_frames=[0, 99]),
    lambda p, l, r: p["refined_frames"].pop(),
    lambda p, l, r: p["refined_frames"][0]["peaks"].pop(),
    lambda p, l, r: p["baseline_frames"][1].update(frame=0),
    lambda p, l, r: p["baseline_frames"][0].update(timestamp_s=float("nan")),
    lambda p, l, r: p["baseline_frames"][0]["peaks"][0]["location"].update(u=float("inf")),
    lambda p, l, r: p["baseline_frames"][0]["peaks"][0]["location"].pop("v"),
    lambda p, l, r: l["truth_frames"].pop(),
    lambda p, l, r: l["truth_frames"][1].update(frame=0),
    lambda p, l, r: l["truth_frames"][0]["points"][0].update(xy=[0]),
    lambda p, l, r: l["truth_frames"][0]["points"][1].update(identity=11),
    lambda p, l, r: l["origins"]["refined"].pop(),
    lambda p, l, r: l["origins"]["refined"][0].pop(),
    lambda p, l, r: l["origins"]["refined"][0].__setitem__(0, "11"),
    lambda p, l, r: l["origins"]["baseline"][0].__setitem__(0, True),
    lambda p, l, r: l.update(required_identities=[11, 11]),
    lambda p, l, r: r.update(source="other"),
    lambda p, l, r: r["tracking"].update(tracks={}),
    lambda p, l, r: r["tracking"].update(events={}),
    lambda p, l, r: r["tracking"]["tracks"][0].update(stable=1),
    lambda p, l, r: r["tracking"]["tracks"][1].update(track_id="track-0"),
    lambda p, l, r: r["tracking"]["tracks"][0].pop("observations"),
])
def test_malformed_shapes_and_unused_stream_labels_are_not_silently_ignored(change):
    inputs = _fixture()
    change(*inputs)
    with pytest.raises(ValueError):
        score_case(*inputs)
