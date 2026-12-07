from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_v3_rebuild_v1_selective_dev_20261125 as runner
import v3_rebuild_v1_selective as policy
from v3_rebuild_v1_selective_worker import send


def candidate(rank: int, j: float) -> dict:
    return {"mapping_columns": [rank, 1 - rank, 2, 3, 4], "J": j,
            "pose": {"R": np.eye(3).tolist(), "t": [1., 0., 0.]}}


def test_registered_split_and_history_are_disjoint():
    registration = runner.registration()
    assert len(registration["parents"]) == 20
    assert len({row["signature"] for row in registration["parents"]}) == 20
    assert {row["split"] for row in registration["parents"]} == {"calibration", "evaluation"}
    assert sum(row["split"] == "calibration" for row in registration["parents"]) == 8
    assert sum(row["split"] == "evaluation" for row in registration["parents"]) == 12
    assert not ({row["signature"] for row in registration["parents"]} &
                set(registration["known_history"]["signatures"]))


def test_shared_multistart_has_exactly_twelve_poses():
    poses = policy.starts([candidate(0, 1.), candidate(1, 2.)])
    assert len(poses) == policy.START_COUNT
    assert all(rotation.shape == (3, 3) and translation.shape == (3,) for rotation, translation in poses)


def test_stable_rule_requires_full_competition_and_rejects_low_cost_challenger():
    top = [candidate(0, 1.), candidate(1, 3.)]
    attempts = []
    for start in range(policy.START_COUNT):
        attempts.extend([
            {"start": start, "rank": 0, "state": "complete", "J": 1., "positive_depth": True},
            {"start": start, "rank": 1, "state": "complete", "J": 3., "positive_depth": True},
        ])
    evidence = {"state": "complete", "attempts": attempts}
    features = policy.competition_features(top, evidence, candidates_complete=True, resources_ok=True)
    assert features["complete"]
    assert features["top1_wins"] == policy.START_COUNT
    assert "TOP1_STABLE" in features["flags"]
    assert policy.commits(features, {"mode": "stable", "gap_min": .1, "win_min": 1.})

    challenger = [dict(row) for row in attempts]
    challenger[-1]["J"] = .5
    challenged = policy.competition_features(top, {"state": "complete", "attempts": challenger},
                                              candidates_complete=True, resources_ok=True)
    assert challenged["challenger_ties_or_beats"]
    assert not policy.commits(challenged, {"mode": "stable", "gap_min": .1, "win_min": .75})


def test_no_second_candidate_is_resolved_but_not_a_unique_commit():
    features = policy.competition_features([candidate(0, 1.)],
                                           {"state": "no_second_candidate", "attempts": []},
                                           candidates_complete=True, resources_ok=True)
    assert features["complete"]
    assert "NO_COMPETITOR_FOUND" in features["flags"]
    assert not policy.commits(features, {"mode": "stable", "gap_min": .01, "win_min": .75})


def test_worker_json_serializes_nested_numpy_payload(capsys):
    send({"bool": np.bool_(False), "nested": (np.int64(2), np.array(3), np.array([.125, .5]), np.longdouble(.25))})
    result = json.loads(capsys.readouterr().out)
    assert result == {"bool": False, "nested": [2, 3, [.125, .5], .25]}
    assert result["bool"] is False


@pytest.mark.parametrize("kind, terminal", [("malformed", "worker_failed"), ("crash", "worker_failed"),
                                            ("timeout", "wall_timeout")])
def test_diagnostic_failure_keeps_candidates_and_is_never_retried(tmp_path, monkeypatch, kind, terminal):
    case = {"opaque_id": "0123456789abcdef", "parent_id": "p", "input_sha256": "input", "public_sha256": {}, "K": 2}
    top = [candidate(0, 1.), candidate(1, 2.)]
    packet = {"packet": "candidates", "scene_id": case["opaque_id"], "input_sha256": "input", "elapsed_s": 0.,
              "N": 5, "K": 2, "core_reasons": [], "solver": {"status": "complete", "top_candidates": top},
              "isolation": {"private_not_mounted": True, "public_read_only": True},
              "resources": {"as_bytes": runner.AS_BYTES, "numeric_threads": 1, "peak_rss_kib": 1}}
    candidate_bytes = runner.geom.canonical(packet)
    pool = {tuple(row["mapping_columns"]) for row in top}
    monkeypatch.setattr(runner.geom, "public_hashes", lambda _: {})
    monkeypatch.setattr(runner.geom, "feasible_j", lambda fit: fit["J"])
    monkeypatch.setattr(runner.completion, "check_completion", lambda *_: {
        "pool": pool, "complete": True, "timed_out": False,
        "fit": {tuple(row["mapping_columns"]): row for row in top}})
    monkeypatch.setattr(runner, "worker_command", lambda *_: ["dummy-worker"])
    invocations = []

    def fake_run(argv, **kwargs):
        invocations.append(argv)
        if kind == "timeout":
            raise subprocess.TimeoutExpired(argv, 29, output=candidate_bytes + b'{"packet":"compet')
        if kind == "crash":
            return subprocess.CompletedProcess(argv, 1, candidate_bytes, b"worker error")
        return subprocess.CompletedProcess(argv, 0, candidate_bytes + b"not-json\n", b"")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    path = tmp_path / "receipt.json"
    with pytest.raises(FileNotFoundError):
        runner.run_worker(tmp_path, case, path, "smoke", verify=True)
    assert not path.exists()
    receipt = runner.run_worker(tmp_path, case, path, "smoke", verify=False)
    assert receipt["output"]["terminal"] == terminal
    assert receipt["output"]["packets"] == {"candidates": packet}
    view = runner.validate_case(receipt, case, None)
    assert view["top"] == top
    assert set(view["pool"]) == pool
    assert "COMPETITION_UNRESOLVED" in view["features"]["flags"]
    assert not policy.commits(view["features"], policy.RULES[1])
    assert runner.run_worker(tmp_path, case, path, "smoke", verify=True) == receipt
    assert runner.run_worker(tmp_path, case, path, "smoke", verify=False) == receipt
    assert len(invocations) == 1

