from __future__ import annotations

import json

import numpy as np
import pytest

from dualstar.io.v3_reader import read_public_meta, read_scene
from dualstar.schema import InputError


def _write_scene(path, *, bad_bearing=None):
    rows = []
    # Deliberately reverse row order and use disjoint camera ID namespaces.
    for epoch in range(2):
        for camera, ids, origin in [
            ("A", [3, 7, 9, 13, 21], 0.0),
            ("B", [1001, 1003, 1005, 1007, 1009], 0.01),
        ]:
            for index, tracklet in reversed(list(enumerate(ids))):
                bearing = np.array([origin + index * 0.001, index * 0.002, 1.0])
                if bad_bearing == (camera, epoch, tracklet):
                    bearing[0] = 0.0
                    bearing[1] = 0.0
                    bearing[2] = 0.0
                bearing = bearing / np.linalg.norm(bearing) if np.linalg.norm(bearing) else bearing
                rows.append(
                    {
                        "epoch": epoch,
                        "camera": camera,
                        "tracklet": tracklet,
                        "bearing": bearing.tolist(),
                        "sigma_rad": 1e-5,
                        "frame_time_s": float(epoch),
                    }
                )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_reader_sorts_tracklets_and_constructs_core_batch(tmp_path):
    path = tmp_path / "sample.jsonl"
    _write_scene(path)
    batch = read_scene(path, scene_id="opaque")
    assert batch.scene_id == "opaque"
    assert batch.input_hash
    assert batch.k == 2
    assert batch.n_a == batch.n_b == 5
    assert batch.tracklet_ids_a.tolist() == [3, 7, 9, 13, 21]
    assert batch.tracklet_ids_b.tolist() == [1001, 1003, 1005, 1007, 1009]
    assert batch.valid_a.all() and batch.valid_b.all()
    assert batch.core_reasons() == []
    np.testing.assert_allclose(np.linalg.norm(batch.bearing_a, axis=-1), 1.0, atol=1e-14)


def test_reader_keeps_missing_observation_explicit(tmp_path):
    path = tmp_path / "missing.jsonl"
    _write_scene(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [
        row
        for row in rows
        if not (row["camera"] == "B" and row["epoch"] == 1 and row["tracklet"] == 1009)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    batch = read_scene(path)
    assert not batch.valid_b[1, -1]
    assert "MISSING_OBSERVATION" in batch.core_reasons()


def test_reader_rejects_non_unit_bearing(tmp_path):
    path = tmp_path / "bad.jsonl"
    _write_scene(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["bearing"] = [0.0, 0.0, 2.0]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(InputError, match="bearing norm"):
        read_scene(path)


def test_reader_rejects_duplicate_and_extra_fields(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    _write_scene(path)
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows + [rows[0]]) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="Duplicate"):
        read_scene(path)
    row = json.loads(rows[0])
    row["target_id"] = 4
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="Unexpected observation keys"):
        read_scene(path)


def test_public_meta_reader_rejects_unknown_fields(tmp_path):
    path = tmp_path / "_meta.json"
    path.write_text(
        json.dumps({"schema_version": "v3.2", "fov_half_deg": 10, "window_s": 1, "note": "", "truth": 1}),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="Unexpected public meta"):
        read_public_meta(path)
