"""Small artificial checks for the native first-epoch search adapter."""

import json
from math import hypot
from time import monotonic_ns

import pytest

from dualstar.evaluation.f16_native_replay import replay_native_artifact
from dualstar.f16_native_contract import NATIVE_METHOD_ID, NativeEpochPolicy, load_native_epoch_case
from dualstar.f16_native_search import run_native_epoch_native_session, run_native_epoch_session


SCENE = "a1234567890bcdef"
POLICY = NativeEpochPolicy(3, 0, 3, 1, 60, 12)


def _write_scene(path):
    rows = []
    for epoch in (0, 1):
        for camera in ("A", "B"):
            for index in range(5):
                raw = ((1, 0, index + 1) if camera == "A" else (index + 1, 1, 0))
                norm = hypot(*raw)
                rows.append({"epoch": epoch, "camera": camera, "tracklet": 100 * (camera == "B") + index,
                             "bearing": [value / norm for value in raw], "sigma_rad": 1e-5,
                             "frame_time_s": epoch * 0.2})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_native_search_publishes_replayable_first_epoch_artifact(tmp_path):
    path = tmp_path / f"{SCENE}.jsonl"
    _write_scene(path)
    case, batch = load_native_epoch_case(path, SCENE, POLICY)
    output = tmp_path / "search"
    checkpoints = []
    deadline = monotonic_ns() + 60 * 10**9
    result = run_native_epoch_session(output, case, batch, deadline, deadline - 12 * 10**9,
                                      lambda **row: checkpoints.append(row))

    artifact = json.loads((output / "final.json").read_text(encoding="utf-8"))
    summary = replay_native_artifact(case, artifact)
    assert result["logical_budget_complete"] is True
    assert summary["interval"][0] <= summary["interval"][1]
    assert artifact["evidence"]["contract"]["method"] == "f16-inspired-native-epoch-integration-v1"
    assert checkpoints[-1]["stage"] == "final"


def test_native_solver_publishes_replayable_nested_prefix(tmp_path):
    path = tmp_path / f"{SCENE}.jsonl"
    _write_scene(path)
    case, batch = load_native_epoch_case(path, SCENE, NativeEpochPolicy(3, 2, 9, 9, 60, 12))
    output = tmp_path / "native-search"
    deadline = monotonic_ns() + 60 * 10**9
    result = run_native_epoch_native_session(
        output, case, batch, deadline, deadline - 12 * 10**9, lambda **row: None)
    artifact = json.loads((output / "final.json").read_text(encoding="utf-8"))
    summary = replay_native_artifact(case, artifact)
    assert artifact["evidence"]["contract"]["method"] == NATIVE_METHOD_ID
    assert result["probe_count"] == summary["counts"]["probe"] == 8
    assert result["split_count"] == summary["counts"]["rotate"] + summary["counts"]["sphere"] == 2
    assert summary["interval"][0] <= summary["interval"][1]

    tampered = json.loads(json.dumps(artifact))
    tampered["evidence"]["events"][0], tampered["evidence"]["events"][1] = (
        tampered["evidence"]["events"][1], tampered["evidence"]["events"][0])
    with pytest.raises(ValueError):
        replay_native_artifact(case, tampered)

