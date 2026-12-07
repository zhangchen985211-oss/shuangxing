import audit_v4_cu_f0_endpoint_competition_20261124 as audit


def test_endpoint_candidate_owned_by_neighbor_is_not_a_match_for_focus_target():
    frame = {"pre_nms_ge4": [{"seed_u": 4.0, "seed_v": 5.0, "score": 80.0}],
             "baseline_5": [{"score": 80.0, "flags": {"merged": False}}]}
    points = {1: (4.1, 5.0), 2: (4.8, 5.0)}
    detections = {0: (4.45, 5.0)}
    matches = {0: (2, 0.35)}

    row = audit._target_row(frame, 1, points, detections, matches, {1: 4000.0, 2: 4200.0})

    assert not row["baseline_matched"]
    assert row["nearest_other_target"] == 2
    assert row["eligible_detections_within_1_5_px"][0]["owner"] == 2


def test_control_summary_requires_all_endpoint_matches_and_reports_spacing():
    rows = [
        {"baseline_matched": True, "eligible_detections_within_1_5_px": [{"owner": 1}],
         "target_id": 1, "nearest_other_target": 2, "nearest_other_target_px": 6.0,
         "expected_e_on_sensor": 1000.0, "stage": None},
        {"baseline_matched": True, "eligible_detections_within_1_5_px": [{"owner": 2}],
         "target_id": 2, "nearest_other_target": 1, "nearest_other_target_px": 6.0,
         "expected_e_on_sensor": 1000.0, "stage": None},
    ]

    summary = audit._summary(rows)

    assert summary["matched"] == 2
    assert summary["with_no_eligible_detection"] == 0
    assert summary["neighbor_lt4px"] == 0
    assert summary["expected_e_lt20"] == 0
