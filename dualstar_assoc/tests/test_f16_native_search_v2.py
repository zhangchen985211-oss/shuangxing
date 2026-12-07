"""Artificial regression checks for the versioned native F16 scheduler."""

import json
from math import hypot
from time import monotonic_ns

import pytest

from dualstar.baselines.f16_native_v2 import run_native_search_v2
from dualstar.evaluation.f16_native_epoch_replay_v2 import (
    METHOD_ID, replay_native_epoch_artifact_v2,
)
from dualstar.f16_native_contract import NativeEpochPolicy, load_native_epoch_case


SCENE = "a1234567890bcdef"
POLICY = NativeEpochPolicy(3, 24, 14, 16, 60, 12)


def _write_scene(path):
    rows = []
    for epoch in (0, 1):
        for camera in ("A", "B"):
            for index in range(5):
                raw = ((1, 0, index + 1) if camera == "A" else (index + 1, 1, 0))
                norm = hypot(*raw)
                rows.append({
                    "epoch": epoch,
                    "camera": camera,
                    "tracklet": 100 * (camera == "B") + index,
                    "bearing": [value / norm for value in raw],
                    "sigma_rad": 1e-5,
                    "frame_time_s": epoch * 0.2,
                })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_native_v2_balances_pose_seeds_rotation_and_sphere_search(tmp_path):
    path = tmp_path / f"{SCENE}.jsonl"
    _write_scene(path)
    case, batch = load_native_epoch_case(path, SCENE, POLICY)
    artifact = run_native_search_v2(case, batch, work_until_ns=monotonic_ns() + 10**9)

    summary = replay_native_epoch_artifact_v2(case, artifact)
    actions = [event["action"] for event in artifact["evidence"]["events"]]
    assert artifact["evidence"]["contract"]["method"] == METHOD_ID
    assert actions[:2] == [["seed", "anchor-0", None], ["seed", "anchor-1", None]]
    assert summary["counts"] == {"probe": 12, "rotate": 3, "sphere": 4, "seed": 2}
    assert summary["interval"][0] >= 1
    assert summary["logical_stop"] == "pose_budget"

    tampered = json.loads(json.dumps(artifact))
    tampered["evidence"]["events"][2], tampered["evidence"]["events"][3] = (
        tampered["evidence"]["events"][3], tampered["evidence"]["events"][2])
    with pytest.raises(ValueError):
        replay_native_epoch_artifact_v2(case, tampered)

    tampered = json.loads(json.dumps(artifact))
    tampered["evidence"]["events"][0]["pose"]["witnesses"].clear()
    with pytest.raises(ValueError):
        replay_native_epoch_artifact_v2(case, tampered)
