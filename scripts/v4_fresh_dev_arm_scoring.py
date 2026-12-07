"""Frozen scoring definitions for the fresh-development four-arm comparison."""

from copy import deepcopy

from dualstar.evaluation import v4_candidate_metrics as metrics

PRIMARY_EXPOSURES = (
    {"target_s": 44.0, "frame_a": 22, "frame_b": 22, "time_a_s": 44.0, "time_b_s": 44.0},
    {"target_s": 76.0, "frame_a": 38, "frame_b": 38, "time_a_s": 76.0, "time_b_s": 76.0},
)
THREE_EPOCH_EXPOSURES = (
    PRIMARY_EXPOSURES[0],
    {"target_s": 60.0, "frame_a": 30, "frame_b": 30, "time_a_s": 60.0, "time_b_s": 60.0},
    PRIMARY_EXPOSURES[1],
)


def configuration(arms):
    return {
        "protocol": deepcopy(metrics.evaluation_configuration()),
        "primary_k2": {
            "arms": list(arms),
            "selected_exposures": [dict(row) for row in PRIMARY_EXPOSURES],
            "expected_exposure_count": 2,
            "scene_denominator": "all_12_registered_families",
            "candidate_contributes_edges_only_when_terminal_is_candidate": True,
            "noncandidate_predictions": "no_edges",
            "screening_comparisons": ["L_vs_C", "R_vs_J", "R_vs_C"],
        },
        "conditional_k3": {
            "arms": list(arms),
            "selected_exposures": [dict(row) for row in THREE_EPOCH_EXPOSURES],
            "expected_exposure_count": 3,
            "scene_denominator": "common_public_frontend_complete_three_epoch_roster",
            "eligibility": [
                "all_four_arms_have_a_validated_public_tracking_receipt",
                "all_four_arm_tracking_receipts_are_identical",
                "K2_admission_succeeds_for_the_shared_tracking_receipt",
                "every_admitted_track_has_a_valid_unique_60s_observation_in_both_cameras",
            ],
            "eligibility_is_independent_of_predictions_truth_and_scores": True,
            "report_full_roster_eligibility_and_exclusion_counts": True,
            "score_all_four_arms_on_the_same_conditional_roster": True,
        },
        "inference_scope": "descriptive_screening_only_no_population_accuracy_or_significance_claim_from_12_families",
    }


def score_three_exposures(*, frames, tracks, selected_exposures, truth, threshold, admitted, prediction, frozen_ids):
    """Apply the existing identity and detection rules to three original exposures."""
    require = metrics._require
    require(set(truth) == {'A', 'B'} and truth['A'].target_ids == truth['B'].target_ids, 'Truth rosters differ')
    edges, present = metrics._evaluable_prediction(prediction, admitted)
    require(len(selected_exposures) == 3, 'Expected exactly three selected exposures')
    source, matched, valid, detections = metrics._frames_and_matches(frames, truth, threshold)
    selected = metrics._selected(source, selected_exposures)
    stable, track_rows, conflicts = {}, {}, {}
    for side in ('A', 'B'):
        stable[side], track_rows[side], conflicts[side] = metrics._label_tracks(
            tracks[side], matched[side], valid[side], selected[side])
    common = set.intersection(*(set(truth[side].geometry[i]) for side in ('A', 'B') for i in selected[side]))
    historical = set.intersection(*(set(truth[side].historical[i]) for side in ('A', 'B') for i in selected[side]))
    tp_ids, invalid, details = metrics._edges(edges, stable, common, frozen_ids)
    tp, fp, fn = len(tp_ids), len(edges) - len(tp_ids), len(common) - len(tp_ids)
    shared = common & set(stable['A'].values()) & set(stable['B'].values())
    passed = shared if admitted else set()
    tp_hist = len(historical & tp_ids)
    return {
        'scene_exact': bool(common and present and not invalid and fn == fp == 0),
        'prediction_present': present, 'admitted': admitted, 'declared_edges': len(edges),
        'detections': detections, 'tracks': track_rows, 'detection_reference_conflicts': conflicts,
        'window': 'defined', 'common_ids': sorted(common), 'historical_common_ids': sorted(historical),
        'empty_common_set': not common,
        'edges': {'TP': tp, 'FP': fp, 'FN': fn, 'precision': metrics._ratio(tp, tp + fp),
                  'recall': metrics._ratio(tp, tp + fn), 'TP_hist': tp_hist,
                  'recall_hist': metrics._ratio(tp_hist, len(historical)),
                  'mapping_invalid': invalid, 'details': details},
        'losses': {'front_end': len(common) - len(shared), 'admission': len(shared - passed),
                   'association_misses': len(passed) - tp, 'extra_edges': fp},
    }
