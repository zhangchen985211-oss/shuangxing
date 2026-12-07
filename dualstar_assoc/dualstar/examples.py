"""Small artificial geometry fixture, separate from the research datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dualstar.utils import prepare_output, write_json


def create_artificial_example(output: Path) -> dict:
    """Write oriented negative-z rays with nontrivial disjoint-ID association."""
    output = prepare_output(output)
    public = output / "public/solver_input"
    private = output / "eval/secret_truth"
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    scene_id = "artificial_permuted"
    R = Rotation.from_rotvec([0.035, -0.05, 0.025]).as_matrix()
    t = np.array([1., .17, -.11])
    t /= np.linalg.norm(t)
    points = np.array([
        [-1.2, -.6, -5.5], [.5, -1., -7.], [1.4, .8, -8.],
        [-.7, 1.3, -9.5], [.8, -.2, -6.3],
    ])
    velocities = np.array([
        [.12, .18, -.07], [-.13, .22, .08], [.09, -.17, -.13],
        [.2, .05, .1], [-.09, -.21, -.04],
    ])
    mapping = [3, 0, 4, 1, 2]
    a_ids, b_ids = [7, 11, 23, 41, 53], [1003, 1019, 1031, 1033, 1051]
    rows = []
    for epoch in range(2):
        X = points + epoch * velocities
        Y = X @ R.T + t
        a = X / np.linalg.norm(X, axis=1, keepdims=True)
        b_by_a = Y / np.linalg.norm(Y, axis=1, keepdims=True)
        b = np.empty_like(b_by_a)
        b[mapping] = b_by_a
        for camera, identifiers, vectors in (("A", a_ids, a), ("B", b_ids, b)):
            for identifier, vector in zip(identifiers, vectors):
                rows.append({"epoch": epoch, "camera": camera, "tracklet": identifier,
                             "bearing": vector.tolist(), "sigma_rad": 1e-4, "frame_time_s": float(epoch)})
    scene_path = public / f"{scene_id}.jsonl"
    scene_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in reversed(rows)), encoding="utf-8")
    np.savez(private / f"{scene_id}.npz", true_rows_solver=np.array(mapping, dtype=np.int64))
    write_json(output / "eval/known_pose.json", {
        "scene_id": scene_id, "R": R.tolist(), "t": t.tolist(),
        "predicted_mapping": [[a, b_ids[j]] for a, j in zip(a_ids, mapping)],
        "note": "Artificial noise-free unit-baseline fixture; no research data or generator truth consumed.",
    })
    (output / "tasks.csv").write_text("opaque_id\n" + scene_id + "\n", encoding="utf-8")
    write_json(public / "_meta.json", {"schema_version": "v3.2", "fov_half_deg": 20., "window_s": 1., "note": "artificial fixture"})
    return {"scene_id": scene_id, "public_root": str(public.parent),
            "truth_root": str(private.parent), "tasks": str(output / "tasks.csv")}
