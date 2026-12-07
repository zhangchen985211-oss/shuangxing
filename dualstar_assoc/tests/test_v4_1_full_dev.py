"""Synthetic tests: no legacy images, truth or predictions."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import run_v4_1_full_dev as run
from v4_1_dev_family import signature
from v4_1_full_dev_lineage import STREAMS, audit
from v4_candidate_artifacts import digest, write
sys.path.pop(0)


def row(fid, n, offset):
    state = lambda x: [float(x), 0., 0., 0., 7650., 0.]
    seeds = {name: 10_000 * (fid + 1) + i for i, name in enumerate(STREAMS)}
    return {"family_id": fid, "namespace": "artificial", "seeds": seeds, "base_seed": seeds["base"],
            "observer_states": {"A": state(offset - 1000.), "B": state(offset + 1000.)},
            **signature(state(offset), [state(offset + 100.*(i+1)) for i in range(n)])}


def changed_targets(lineage, targets):
    lineage.update(signature(lineage["reference_state"], targets))
    return lineage


@pytest.mark.parametrize(("distance", "speed", "detected"), [(0., 0., "exact"), (10., .01, "near"), (10.01, 0., None), (0., .0101, None)])
def test_cross_n_reuse_one_orbit_even_with_different_family_and_id(distance, speed, detected):
    old, new = row(1, 6, 0.), row(2, 8, 10_000.)
    shared = old["target_states"][-1].copy()
    shared[0] += distance
    # Shift the x component so 0.01 m/s is represented on the boundary.
    shared[3] += speed
    changed_targets(new, [*reversed(new["target_states"][1:]), shared])
    result = audit([old], [new])
    assert result["family_pairs"] == 1 and result["track_pairs"] == 99
    if detected:
        [conflict] = result["conflicts"]
        assert conflict["whole_base_reason"] is None
        assert conflict["matching_tracks"] == [["target_0", "target_5", detected]]
    else:
        assert not result["conflicts"]


def test_observer_target_reuse_and_cross_stream_collision():
    a, b = row(1, 6, 0.), row(2, 8, 10_000.)
    b["observer_states"]["B"] = a["target_states"][1].copy()
    b["seeds"]["local_id_A"] = a["seeds"]["noise_B"]
    [conflict] = audit([], [a, b])["conflicts"]
    assert conflict["matching_tracks"] == [["observer_B", "target_1", "exact"]]
    assert conflict["matching_streams"] == [["local_id_A", "noise_B"]]


def test_internal_stream_collision_and_duplicate_lineage_key_are_rejected():
    one = row(1, 6, 0.)
    one["seeds"]["noise_A"] = one["base_seed"]
    assert audit([], [one])["conflicts"] == [{"family": 1, "reason": "WITHIN_FAMILY_STREAM_COLLISION"}]
    with pytest.raises(ValueError, match="Duplicate family"):
        audit([one], [deepcopy(one)])


def test_malformed_observer_state_rejected():
    one = row(1, 6, 0.)
    one["observer_states"]["A"][3] = float("nan")
    with pytest.raises(ValueError, match="track geometry"):
        audit([], [one])


@pytest.mark.parametrize("mutation", ["missing_lock", "changed_prediction", "missing_scene"])
def test_scoring_refuses_private_read_for_bad_or_incomplete_prediction_lock(tmp_path, monkeypatch, mutation):
    regfile = tmp_path / "registration.json"
    write(regfile, {"registration": "test"})
    monkeypatch.setattr(run, "REG", regfile)
    reg = {"development": {"scenes": [{"opaque_id": "S9001"}]}}
    cold = tmp_path / "cold/S9001"
    cold.mkdir(parents=True)
    for name in ("launch.json", "cold_job.json", "public_manifest.json", "public_frozen.json", "generation_audit.json",
                 "cold/S9001/worker.log", "cold/S9001/terminal.json"):
        write(tmp_path / name, {})
    if mutation != "missing_lock":
        run.freeze(tmp_path, run.LOCK, run.predicted_paths(tmp_path, reg))
    if mutation == "changed_prediction":
        (cold / "terminal.json").write_text("changed")
    if mutation == "missing_scene":
        cold.rename(cold.with_name("S9002"))
    def fail(*_):
        pytest.fail("Should not reach public replay or read private labels with an invalid lock")
    monkeypatch.setattr(run, "check_public", fail)
    monkeypatch.setattr(run, "read_truth", fail)
    with pytest.raises(ValueError):
        run.score_locked(tmp_path, reg)


def test_expired_tentative_commit_not_scored(tmp_path, monkeypatch):
    sid = "S9001"
    short = {"opaque_id": sid, "status": "wall_timeout"}
    result = {"admission": {"admitted": True, "reasons": []}, "prediction": {"state": "candidate_only"},
              "tracking": {"variants": [{"tracking": {s: {"tracks": []} for s in ("A", "B")}}], "frames": []}}
    (tmp_path / run.LOCK).write_text("stub public lock")
    monkeypatch.setattr(run, "verify_predictions", lambda *_: ({}, digest(tmp_path / run.LOCK), [(short, result)]))
    write(tmp_path / "generation_audit.json", {"status": "FULL_FRAME_DEV_EXPORT_VALIDATED", "release_authorized": False, "private_sha256": {}})
    monkeypatch.setattr(run, "read_truth", lambda *_: ({}, {}))
    def score(**kwargs):
        assert kwargs["prediction"] is None
        return {"scene_exact": False}
    monkeypatch.setattr(run, "score_scene", score)
    report = run.score_locked(tmp_path, {"development": {"scenes": [{"opaque_id": sid}]}})
    assert report["scene_exact"] == 0 and report["sequence_denominator"] == 1 and not report["all_scenes_completed_under_budget"]


def test_public_witness_replay_rejects_confirmation_even_when_mapping_empty():
    with pytest.raises(ValueError, match="scope"):
        run.replay_pose({"confirmation_policy": "candidate_only", "state": "confirmed_match"}, SimpleNamespace(), {})
