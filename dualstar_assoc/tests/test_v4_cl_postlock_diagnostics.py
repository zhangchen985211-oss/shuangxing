"""Guard label-switch counting and result publication in post-lock diagnostics."""

from types import SimpleNamespace

import pytest

import explore_v4_cl_beam_uniform_refit_20261124 as beam
from explore_v4_fresh_dev_cl_tracker_configs_20261124 import _target_replay
from v4_candidate_artifacts import digest, write


def _score(labels):
    return {"detections": [
        {"camera": "A", "frame": frame, "matches": [{"detection": 0, "target_id": target}]}
        for frame, target in labels
    ]}


def _track(frames):
    return {"observations": [[frame, 0] for frame in frames]}


def test_switch_count_compares_target_labels_across_different_frames():
    counts, unknown, switches, endpoint_mismatches = _target_replay(
        _score([(22, 7), (30, 7), (38, 7)]), "A", [_track([22, 30, 38])])
    assert dict(counts) == {7: 1}
    assert (unknown, switches, endpoint_mismatches) == (0, 0, 0)


def test_return_to_original_target_still_counts_two_switches():
    counts, unknown, switches, endpoint_mismatches = _target_replay(
        _score([(22, 7), (30, 3), (38, 7)]), "A", [_track([22, 30, 38])])
    assert dict(counts) == {7: 1}
    assert (unknown, switches, endpoint_mismatches) == (0, 2, 1)


def test_missing_endpoint_and_unknown_track_are_distinguishable():
    counts, unknown, switches, endpoint_mismatches = _target_replay(
        _score([(22, 7), (30, 7)]), "A", [_track([22, 30, 38]), _track([23])])
    assert dict(counts) == {7: 1}
    assert (unknown, switches, endpoint_mismatches) == (1, 0, 1)


def test_analysis_publishes_checkpoint_and_hashes_frozen_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(beam, "ROOT", tmp_path)
    monkeypatch.setattr(beam, "OUT", tmp_path / "output")
    (beam.OUT / "cases").mkdir(parents=True)
    evaluation = tmp_path / "frozen_evaluation.json"
    write(evaluation, {"primary": {"C": {"families": 32}}})
    monkeypatch.setattr(beam.fixed, "EVALUATION", evaluation)
    write(beam.OUT / "registration.json", {"case": "artificial"})
    result_folder = tmp_path / "runs/20261124_v4_fresh_dev_cl_arms_v1/C/S0001/payload"
    result_folder.mkdir(parents=True)
    write(result_folder / "result.json", {
        "prediction": {"diagnostics": {
            "candidates": [{"mapping_columns": [1, 0]}],
            "ranked_beam": [{"mapping_columns": [1, 0]}, {"mapping_columns": [0, 1]}],
        }},
    })
    monkeypatch.setattr(beam, "_inputs", lambda: (None, {"S0001": object()}, None))
    monkeypatch.setattr(beam, "_candidate_replay", lambda *args: {
        "state": "complete", "winner_mapping_columns": [0, 1], "winner_J": 1.0,
    })
    spec = {"cases": {"S0001": {"correct_mapping_columns": [0, 1], "kind": "in_beam_failure"}}}
    result = beam._analysis(spec)
    assert result["frozen_evaluation_sha256"] == digest(evaluation)
    assert result["complete_cases"] == result["total_cases"] == 1
    assert result["posthoc_exact_among_complete_cases"] == 1
    assert (beam.OUT / "cases/S0001.json").is_file()


def test_deadline_during_analysis_is_published_without_exact_claim(tmp_path, monkeypatch):
    monkeypatch.setattr(beam, "ROOT", tmp_path)
    monkeypatch.setattr(beam, "OUT", tmp_path / "output")
    (beam.OUT / "cases").mkdir(parents=True)
    evaluation = tmp_path / "frozen_evaluation.json"
    write(evaluation, {"primary": {"C": {}}})
    monkeypatch.setattr(beam.fixed, "EVALUATION", evaluation)
    write(beam.OUT / "registration.json", {})
    folder = tmp_path / "runs/20261124_v4_fresh_dev_cl_arms_v1/C/S0001/payload"
    folder.mkdir(parents=True)
    write(folder / "result.json", {"prediction": {"diagnostics": {"candidates": [{"mapping_columns": [1, 0]}]}}})
    monkeypatch.setattr(beam, "_inputs", lambda: (None, {"S0001": object()}, None))

    def timed_out(*args):
        raise beam.g0.DeadlineExceeded

    monkeypatch.setattr(beam, "_candidate_replay", timed_out)
    result = beam._analysis({"cases": {"S0001": {"correct_mapping_columns": [0, 1], "kind": "in_beam_failure"}}})
    assert result["complete_cases"] == 0
    assert result["total_cases"] == 1
    assert result["scenes"]["S0001"]["state"] == "deadline_exceeded"
    assert "posthoc_scene_exact" not in result["scenes"]["S0001"]


def test_verify_rejects_incomplete_scene_before_pose_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(beam, "OUT", tmp_path)
    (tmp_path / "cases").mkdir()
    write(tmp_path / "registration.json", {})
    evaluation = tmp_path / "evaluation.json"
    write(evaluation, {})
    monkeypatch.setattr(beam.fixed, "EVALUATION", evaluation)
    monkeypatch.setattr(beam, "_inputs", lambda: (None, {"S0001": SimpleNamespace()}, None))
    row = {"state": "deadline_exceeded"}
    write(tmp_path / "cases/S0001.json", row)
    result = {"registration_sha256": digest(tmp_path / "registration.json"),
              "frozen_evaluation_sha256": digest(evaluation), "scenes": {"S0001": row}}
    with pytest.raises(ValueError, match="Incomplete fixed-beam"):
        beam._verify({}, result)


def test_observation_coverage_rejects_unmatched_middle_observation():
    from audit_v4_cl_tracker_observation_coverage_20261124 import _unmatched_observations

    unmatched = _unmatched_observations(
        _score([(22, 7), (38, 7)]), "A", [_track([22, 30, 38])])
    assert unmatched == [[30, 0]]


def test_observation_coverage_accepts_fully_matched_track():
    from audit_v4_cl_tracker_observation_coverage_20261124 import _unmatched_observations

    assert _unmatched_observations(
        _score([(22, 7), (30, 7), (38, 7)]), "A", [_track([22, 30, 38])]) == []
