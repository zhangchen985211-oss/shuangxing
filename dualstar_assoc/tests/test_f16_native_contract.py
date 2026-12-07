"""Contract tests for the native single-epoch F16 entry point."""

import json
from math import hypot

import pytest

from dualstar.f16_native_contract import (
    METHOD_ID,
    REFERENCE_METHOD_ID,
    NativeEpochPolicy,
    load_native_epoch_case,
)


SCENE = "a1234567890bcdef"
POLICY = NativeEpochPolicy(3, 24, 14, 16, 60, 12)


def _write_scene(path):
    rows = []
    for epoch in (0, 1):
        for camera in ("A", "B"):
            for index in range(5):
                raw = ((1, 0, index + 1) if camera == "A"
                       else (index + 1, 1, 0))
                norm = hypot(*raw)
                rows.append({
                    "epoch": epoch,
                    "camera": camera,
                    "tracklet": (100 + index if camera == "A" else 200 + index),
                    "bearing": [value / norm for value in raw],
                    "sigma_rad": 1e-5,
                    "frame_time_s": epoch * 0.2,
                })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_native_case_uses_only_the_first_common_epoch(tmp_path):
    path = tmp_path / f"{SCENE}.jsonl"
    _write_scene(path)
    case, batch = load_native_epoch_case(path, SCENE, POLICY)

    assert batch.k == 1
    assert case.contract()["method"] == METHOD_ID
    assert case.contract()["reference_target"] == REFERENCE_METHOD_ID
    assert case.source_epochs == (0, 1)
    assert case.epochs == (0,)
    assert len(case.bearing_a) == len(case.bearing_b) == 1
    assert case.shape == (5, 5)
    assert case.contract()["tracklet_adaptation"] is False
    assert case.contract()["identity_semantics"] == "competition_required_for_full_bijection"


def test_native_contract_does_not_reuse_inspired_method_id(tmp_path):
    path = tmp_path / f"{SCENE}.jsonl"
    _write_scene(path)
    case, _ = load_native_epoch_case(path, SCENE, POLICY)

    assert case.contract()["method"] == METHOD_ID
    assert case.contract()["method"].startswith("f16-inspired-")
    assert case.contract()["formal_reference_admitted"] is False


@pytest.mark.parametrize("field", ["lambda_ang", "wall_seconds", "replay_reserve_seconds"])
def test_native_policy_rejects_unregistered_values(field):
    values = dict(lambda_ang=3, split_budget=24, pose_budget=14, cell_budget=16,
                  wall_seconds=60, replay_reserve_seconds=12)
    values[field] = 0 if field != "wall_seconds" else 61
    with pytest.raises(ValueError):
        NativeEpochPolicy(**values)

