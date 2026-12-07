import json
from pathlib import Path

import numpy as np
import pytest

from dualstar.evaluation.v4_candidate_metrics import EvaluationInvalid, evaluation_configuration, match_frame, score_scene, truth_camera


def case(ids_a=(1, 2, 3), ids_b=(3, 1, 2), *, edges=None, admit=True, paired=True, empty=False, nframes=4):
    xy = {1: (10., 20.), 2: (22., 30.), 3: (16., 40.)}
    time = np.linspace(44., 76., nframes)
    frames, tracks, truths = [], {}, {}
    for cam, ids in [("A", ids_a), ("B", ids_b)]:
        tx = time + (.01 if cam == "B" else 0.)
        columns = (1, 3, 2) if cam == "B" else (3, 2, 1)
        vis = np.ones((nframes, 3), dtype=bool)
        if empty and cam == "B":
            vis[-1, :] = False
        # ID 2 fails the historical subset at just one selected exposure, ID 3 by density everywhere.
        signal = np.full((nframes, 3), 30.)
        neighbor = np.full((nframes, 3), np.inf)
        if cam == "A":
            signal[-1, columns.index(2)] = 19.
        neighbor[:, columns.index(3)] = 3.
        truths[cam] = truth_camera({"target_id": columns, "time_s": tx, "visible_geometry": vis,
                                    "expected_e_on_sensor": signal, "nearest_visible_px": neighbor,
                                    "uv_px": np.tile([xy[c] for c in columns], (nframes, 1, 1))})
        anon = [i * 2 + (0 if cam == "A" else 10) for i in range(len(ids))]
        tracks[cam] = [{"track_id": tid, "stable": True, "observations": []} for tid in anon]
        for f, t in enumerate(tx):
            order = list(range(len(ids)))[::1 if f % 2 == 0 else -1]
            peaks = []
            for j, column in enumerate(order):
                u, v = xy[ids[column]]
                tracks[cam][column]["observations"].append([f, j])
                peaks.append({"score": 7., "status": "ok", "location": {"u": u, "v": v}})
            frames.append({"camera": cam, "frame": f, "timestamp_s": float(t), "peaks": peaks})
    pairs = [{"frame_a": i, "frame_b": i, "time_a_s": float(time[i]), "time_b_s": float(time[i] + .01),
              "target_s": float(time[i])} for i in (0, nframes - 1)] if paired else []
    prediction = None if edges is None else {"state": "candidate_only", "confirmation_policy": "candidate_only",
                                             "predicted_mapping": edges}
    return {"frames": frames, "tracks": tracks, "selected_exposures": pairs, "truth": truths, "threshold": 5.,
            "admitted": admit, "prediction": prediction,
            "frozen_ids": {c: {t["track_id"] for t in tr} for c, tr in tracks.items()}}


def counts(row):
    return tuple(row["edges"][k] for k in ("TP", "FP", "FN"))


def test_exact_row_ids_not_column_order_and_frozen_score_rules():
    protocol = Path(__file__).resolve().parents[2] / "docs/审查附件/eval_protocol.yaml"
    assert json.loads(protocol.read_text(encoding="utf-8")) == evaluation_configuration()
    row = score_scene(**case(edges=[[0, 12], [2, 14], [4, 10]]))
    assert counts(row) == (3, 0, 0) and row["scene_exact"]
    assert row["historical_common_ids"] == [1] and row["edges"]["TP_hist"] == 1
    assert row["detections"][0]["historical_count"] == 2 and row["detections"][0]["FP"] == 0
    assert all(v == 0 for v in row["losses"].values())


def test_shared_missing_detection_is_not_scene_exact():
    row = score_scene(**case((1, 2), (2, 1), edges=[[0, 12], [2, 10]]))
    assert counts(row) == (2, 0, 1) and row["edges"]["precision"] == 1. and not row["scene_exact"]
    assert row["losses"] == {"front_end": 1, "admission": 0, "association_misses": 0, "extra_edges": 0}


def test_equal_count_false_match_and_admission_losses():
    row = score_scene(**case((1, 2), (1, 3), edges=[[0, 10], [2, 12]]))
    assert counts(row) == (1, 1, 2) and not row["scene_exact"]
    assert row["losses"]["front_end"] == 2 and row["edges"]["details"][1]["fp_reason"] == "WRONG_IDENTITY"
    rejected = score_scene(**case((1, 2), (1, 3), admit=False))
    assert rejected["losses"] == {"front_end": 2, "admission": 1, "association_misses": 0, "extra_edges": 0}


def test_switches_missing_selected_and_shared_reference_are_ambiguous():
    src = case(edges=[[0, 12], [2, 14], [4, 10]])
    a0, a1, a2 = src["tracks"]["A"]
    a0["observations"][-1], a1["observations"][-1] = a1["observations"][-1], a0["observations"][-1]
    a2["observations"].pop()
    row = score_scene(**src)
    assert counts(row) == (0, 3, 3)
    assert row["tracks"]["A"][0]["id_switches"] == 1
    assert row["tracks"]["A"][2]["selected_unmatched_frames"] == [3]
    src["tracks"]["A"][1]["observations"][0] = a0["observations"][0]
    row = score_scene(**src)
    assert row["detection_reference_conflicts"]["A"][0]["track_ids"] == [0, 2]


def test_purity_boundary_and_unique_dominance_across_omissions():
    src = case(nframes=20, edges=[[0, 12]])
    a0, a1, _ = src["tracks"]["A"]
    a0["observations"][1], a1["observations"][1] = a1["observations"][1], a0["observations"][1]
    row = score_scene(**src)
    assert row["tracks"]["A"][0]["purity"] == .95 and row["tracks"]["A"][0]["stable_id"] == 1
    assert row["tracks"]["A"][0]["id_switches"] == 2
    a0["observations"].pop(2)
    row = score_scene(**src)
    assert row["tracks"]["A"][0]["purity"] == 18 / 19 and row["tracks"]["A"][0]["stable_id"] is None
    assert row["tracks"]["A"][0]["id_switches"] == 2


def test_detection_assignment_cardinality_cost_tie_and_boundary():
    # A greedy nearest-first assignment would miss ID 1.
    assert match_frame({7: (.5, 0.), 3: (2., 0.)}, {1: (0., 0.), 2: (1., 0.)}) == {3: (2, 1.), 7: (1, .5)}
    truth = {7: (0., 0.)}
    assert match_frame({8: (-1.5, 0.), 2: (1.5, 0.), 1: (np.nextafter(1.5, np.inf), 0.)}, truth) == {2: (7, 1.5)}
    assert match_frame({5: (.55, 0.), 1: (.7, 0.)}, truth) == {5: (7, .55)}
    assert match_frame({5: (0., 0.)}, {2: (0., 1.), 1: (1., 0.)}) == {5: (1, 1.)}


@pytest.mark.parametrize("edges,expected", [([[0, 12]], (1, 0, 2)),
                                             ([[0, 12], [2, 14], [4, 10], [0, 12]], (3, 1, 0)),
                                             ([[0, 12], [2, 14], [4, 10], [15, 19]], (3, 1, 0)),
                                             (None, (0, 0, 3))])
def test_missing_wrong_and_duplicate_edge_accounting(edges, expected):
    row = score_scene(**case(edges=edges))
    assert counts(row) == expected and not row["scene_exact"]
    assert row["edges"]["mapping_invalid"] == (expected[1] > 0)


@pytest.mark.parametrize("edges,expected", [(None, (0, 0, 0)), ([[0, 12]], (0, 1, 0))])
def test_empty_common_does_not_pass(edges, expected):
    row = score_scene(**case(edges=edges, empty=True))
    assert counts(row) == expected and row["empty_common_set"] and not row["scene_exact"]
    assert row["edges"]["recall"] is None


def test_missing_pair_or_interrupted_prediction_retains_scene():
    row = score_scene(**case(admit=False, paired=False))
    assert row["common_ids"] is None and row["window"] == "NA" and not row["scene_exact"]
    interrupted = score_scene(**case(admit=True))
    assert counts(interrupted) == (0, 0, 3) and not interrupted["scene_exact"]
    assert interrupted["losses"]["association_misses"] == 3


def test_integrity_mismatches_do_not_fall_back_to_empty_truth():
    with pytest.raises(EvaluationInvalid, match="without admission"):
        score_scene(**case(admit=False, edges=[]))
    src = case(edges=[])
    src["prediction"]["state"] = "confirmed_match"
    with pytest.raises(EvaluationInvalid, match="candidate state"):
        score_scene(**src)
    src = case()
    src["selected_exposures"][1]["time_b_s"] = 76.
    with pytest.raises(EvaluationInvalid, match="wrong exposure"):
        score_scene(**src)
    with pytest.raises(EvaluationInvalid, match="Non-finite pixel"):
        truth_camera({"target_id": [1], "time_s": [44.], "visible_geometry": [[True]], "uv_px": [[[np.nan, 0.]]],
                      "nearest_visible_px": [[np.inf]], "expected_e_on_sensor": [[20.]]})
