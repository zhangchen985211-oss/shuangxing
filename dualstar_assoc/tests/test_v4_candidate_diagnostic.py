from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import tangent_basis, unit_vector
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays


@pytest.fixture
def diag(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("diagnose_v4_candidate_train")


def test_track_handoff_missing_and_split_are_distinct(diag):
    case = {"pairs": [{"frame_a": i, "time_a_s": t} for i, t in ((22, 44.), (38, 76.))],
            "tracks": {"A": [{"track_id": 0, "stable": True, "observations": [[22, 0]],
                              "end_reason": "miss_limit", "max_consecutive_hits": 3},
                             {"track_id": 1, "stable": False, "observations": [[38, 0]]}]}}
    score = {"common_ids": [1, 2],
             "tracks": {"A": [{"track_id": 0, "front_end_stable": True, "stable_id": None,
                               "frame_labels": [{"frame": 22, "target_id": 1}]},
                              {"track_id": 1, "front_end_stable": False, "stable_id": None}]},
             "detections": [{"camera": "A", "frame": i, "timestamp_s": t, "TP": 1, "FP": 0, "FN": 1,
                             "matches": [{"target_id": 1, "detection": 0}]} for i, t in ((22, 44.), (38, 76.))]}
    raw = {"tracklet_ids_a": [0], "valid_a": [[True], [False]],
           "quality_flags": {"original_observations_a": [[{"frame": 22, "peak": 0}], [None]]}}
    stable, audit = diag._tracks(case, score, raw, "A")
    assert stable == {} and audit["complete_track_count"] == 0
    assert [r["reason"] for r in audit["missing_stable_common_ids"]] == [
        "SELECTED_MATCHES_SPLIT_ACROSS_TRACKS", "NO_MATCHED_DETECTION_AT_SELECTED_EXPOSURE"]
    assert audit["missing_stable_common_ids"][0]["selected"][1]["track_ids"] == [1]
    assert audit["missing_stable_common_ids"][0]["selected"][1]["stable_track_ids"] == []
    assert audit["incomplete_raw_tracks"][0]["selected"][1]["raw_peak"] is None


def test_correct_mapping_uses_anonymous_column_order(diag):
    batch = SimpleNamespace(ids_a=(1, 3, 6), ids_b=(2, 9, 4))
    stable = {"A": {1: 7, 3: 8, 6: 9}, "B": {2: 9, 9: 7, 4: 8}}
    assert diag._correct_columns(batch, stable) == [1, 2, 0]
    stable["B"][4] = 9
    assert diag._correct_columns(batch, stable) is None


@pytest.mark.parametrize(("correct", "expected"), [
    ([0, 2, 1], "NO_RETAINED_POSITIVE_DEPTH_WITNESS"),
    ([1, 0, 2], "LOST_ON_RETAINED_J"),
    ([2, 0, 1], "EXCLUDED_BY_LINEAR_RANK"),
])
def test_completed_beam_distinguishes_mapping_outcomes(diag, correct, expected):
    keys = [[0, 1, 2], [0, 2, 1], [1, 0, 2]]
    seeds = [{"mapping_columns": m, "rank_J": j} for j, m in enumerate(keys, 1)]
    fits = [{"mapping_columns": keys[i], "J": 3 + i, "depth": {"positive_depth": True},
             "source": "linear", "local_stop_success": True} for i in (0, 2)]
    pred = {"J": 3, "diagnostics": {"timed_out": False, "last_phase": "complete", "mappings_possible": 6,
            "mappings_ranked": 6, "mappings_started": 3, "mappings_completed": 3, "feasible_mappings": 2,
            "mapping_seeds": seeds, "candidates": fits}}
    calls = []

    def linear_cost():
        calls.append(correct)
        return 4.

    row = diag._ranking_audit(pred, correct, keys[0], 3, linear_cost)
    assert row["fate"] == expected
    assert calls == ([correct] if correct not in keys else [])
    assert row["cutoff_rank_J"] == 3


def test_relative_pose_coordinates_covariant_residuals_and_no_center_interpolation(diag):
    times = np.array([44., 60., 76.])
    ra = Rotation.from_rotvec(np.deg2rad([[5., 0., 0.]] * 3)).as_matrix()
    rb = Rotation.from_rotvec(np.deg2rad([[0., 0., 1.], [0., 0., 2.], [0., 0., 3.]])).as_matrix()
    ca = np.array([[1., 2., 0.]] * 3)
    cb = ca + np.array([[1.5, 0.2, 0.], [1.5, 0., 0.], [1.5, -0.2, 0.]])
    cameras = {"A": (times, ra, ca), "B": (times, rb, cb)}
    pairs = [{"frame_a": i, "frame_b": i, "time_a_s": times[i], "time_b_s": times[i]} for i in (0, 2)]
    selected, center, info = diag._pose_window(cameras, pairs, 60., 32.)
    assert info["max_pairwise_window_drift"]["rotation_deg"] == pytest.approx(2.)
    assert info["max_pairwise_window_drift"]["baseline_direction_deg"] > 1.
    xyz = np.array([[2., 4., 8.], [1.5, 3., 9.]])
    rays_a, rays_b = [], []
    for (r, t), i in zip(selected, (0, 2), strict=True):
        a, b = (xyz - ca[i]) @ ra[i].T, (xyz - cb[i]) @ rb[i].T
        assert np.allclose(a @ r.T + t, b)
        rays_a.extend(unit_vector(a))
        rays_b.extend(unit_vector(b[::-1]))

    def rays(b):
        return CovariantRays(b, tangent_basis(b), np.tile(1e-8 * np.eye(2), (len(b), 1, 1)))

    obs = CovariantPairs(rays(rays_a), rays(rays_b), (1, 0))
    assert diag._pose_residuals(obs, selected)["rms_whitened"] < 1e-10
    assert diag._pose_residuals(obs, [center, center])["rms_whitened"] > 1.
    cameras["B"] = (np.array([44., 59., 76.]), rb, cb)
    _, missing_center, info = diag._pose_window(cameras, pairs, 60., 32.)
    assert missing_center is None and info["center_pose_status"] == "no_exact_center_pair"
    assert info["selected_delta_from_center"] is None and info["exact_synchronous_window_times_s"] == [44., 76.]


def test_pose_truth_ignores_unneeded_fields_and_rejects_archive_changes(tmp_path, diag, monkeypatch):
    sid = "S0001"
    seq = tmp_path / sid
    (seq / "evaluation_only").mkdir(parents=True)
    monkeypatch.setattr(diag, "DATASET", tmp_path)
    files = {}
    for side in ("A", "B"):
        key = f"evaluation_only/{side}_truth.npz"
        path = seq / key
        np.savez(path, time_s=[60.], R_eci_to_camera=[np.eye(3)], observer_position_m=[[1., 0., 0.]],
                 unrelated=np.array([object()]))
        files[key] = {"bytes": path.stat().st_size, "sha256": diag.digest(path)}
    diag.write(seq / "complete.json", {"sequence_id": sid, "files": files})
    hashes = {"complete.json": diag.digest(seq / "complete.json"), **{k: v["sha256"] for k, v in files.items()}}
    assert diag._read_pose_truth(sid, hashes)["A"][0].tolist() == [60.]
    hashes["evaluation_only/A_truth.npz"] = "0" * 64
    monkeypatch.setattr(diag.np, "load", lambda *_a, **_kw: pytest.fail("Archive parsed before its hash was verified"))
    with pytest.raises(ValueError, match="Truth artifact differs"):
        diag._read_pose_truth(sid, hashes)


def test_changed_evaluation_is_rejected_before_truth(diag, monkeypatch):
    monkeypatch.setattr(diag, "_preflight", lambda *_: ({}, []))
    monkeypatch.setattr(diag, "digest", lambda *_: "tampered")
    monkeypatch.setattr(diag, "_read_pose_truth", lambda *_: pytest.fail("Truth accessed using changed evaluation"))
    with pytest.raises(ValueError, match="Evaluation receipt changed"):
        diag.diagnose()
