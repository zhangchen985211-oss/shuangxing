"""Post-lock schema and physical self-consistency checks; no association scoring."""

from itertools import product
from pathlib import Path

import numpy as np

from dualstar.evaluation.v4_candidate_metrics import truth_camera
from v4_1_dev_public_probe import pair, public_arrays
from v4_candidate_artifacts import digest, require

TRUTH_FIELDS = {"time_s", "target_id", "local_truth_track_id", "visible_geometry", "uv_px", "expected_e_on_sensor",
                "nearest_visible_px", "observer_position_m", "target_position_m", "R_eci_to_camera", "depth_m",
                "exposure_node_time_s", "exposure_weights"}


def _archive(path: Path, expected_hash):
    require(digest(path) == expected_hash, f"Private camera archive changed: {path.name}")
    with np.load(path, allow_pickle=False) as f:
        require(sorted(f.zip.namelist()) == sorted(f"{k}.npy" for k in TRUTH_FIELDS), "Private camera keys differ")
        return {key: f[key] for key in TRUTH_FIELDS}


def _camera_checks(fields, exposure, camera, count, lo):
    parsed = truth_camera(fields)
    time, ids, local = fields["time_s"], fields["target_id"], fields["local_truth_track_id"]
    vis = fields["visible_geometry"]
    frames = len(time)
    require(time.dtype == np.float64 and np.array_equal(time, exposure.timestamps_s), "Truth and original mid-exposure time differ")
    require(ids.tolist() == list(range(1, count + 1)) and local.shape == (count,) and local.dtype.kind in "iu"
            and sorted(local.tolist()) == list(range(lo, lo + count)), "Invalid identity roster or local anonymous-ID permutation")
    nodes, weights = fields["exposure_node_time_s"], fields["exposure_weights"]
    require(nodes.shape == (frames, 5) and weights.shape == (5,) and np.isfinite(nodes).all()
            and np.all(np.diff(nodes, axis=1) > 0) and np.array_equal(nodes[:, 2], time)
            and np.all(np.abs(nodes - time[:, None]) < camera.exposure_s / 2.) and np.all(weights > 0.)
            and np.allclose(weights.sum(), 1., atol=1e-12, rtol=0), "Exposure nodes or time units differ")
    x, o, r = (fields[k] for k in ("target_position_m", "observer_position_m", "R_eci_to_camera"))
    require(x.shape == (frames, count, 3) and o.shape == (frames, 3) and r.shape == (frames, 3, 3)
            and all(a.dtype.kind == "f" and np.isfinite(a).all() for a in (x, o, r))
            and np.all(np.linalg.norm(o, axis=-1) > 1e6) and np.all(np.linalg.norm(x, axis=-1) > 1e6)
            and np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), rtol=0., atol=1e-10)
            and np.allclose(np.linalg.det(r), 1., rtol=0., atol=1e-10), "Invalid SI positions or camera rotations")
    q = np.einsum("tij,tnj->tni", r, x - o[:, None, :])
    require(q.shape[:-1] == fields["depth_m"].shape and np.allclose(q[..., 2], fields["depth_m"], rtol=0., atol=1e-8)
            and np.all(q[..., 2][vis] > 0), "Reprojected depths disagree")
    h = q[vis] @ camera.intrinsics.T
    uv = fields["uv_px"][vis]
    require(np.allclose(h[:, :2] / h[:, 2:], uv, atol=1e-8, rtol=0.)
            and np.all((uv >= -.5) & (uv < np.array([camera.width, camera.height]) - .5)), "Truth reprojection or pixel convention differs")
    return parsed, local


def evaluate_scene(run, sid, sequence, config, row, expected_public, open_lock):
    """Load just this generated truth after the caller's public-lock gate."""
    # The supplied closure revalidates the recorded public digest before each
    # evaluation-only read, including on a fresh process doing a read-only replay.
    open_lock()
    count = row["target_count"]
    pairs = pair(sequence, config["window"])
    require(pairs == expected_public["pairs"] and public_arrays(sequence) == expected_public["arrays"], "Evaluation/public binding differs")
    cameras, locals_, truth_hashes = {}, {}, {}
    for side, lo in (("A", 101), ("B", 201)):
        name = f"{side}_truth.npz"
        h = row["truth_files"][name]
        open_lock()
        fields = _archive(run / "evaluation_only" / sid / name, h)
        cameras[side], locals_[side] = _camera_checks(fields, getattr(sequence, side.lower()), sequence.camera, count, lo)
        truth_hashes[name] = h
    require(cameras["A"].target_ids == cameras["B"].target_ids
            and not set(locals_["A"].tolist()) & set(locals_["B"].tolist()), "Camera identities are not uniquely keyed or camera-local")
    common = set(cameras["A"].target_ids)
    for exposure, side in product(pairs, ("A", "B")):
        common.intersection_update(cameras[side].geometry[exposure[f"frame_{side.lower()}"]])
    require(common, "No commonly visible synthetic control at the registered two exposures")
    return {"opaque_id": sid, "target_count": count, "original_common_ids_count": len(common), "truth_sha256": truth_hashes,
            "truth_timing_projection_and_local_id_checks": True}
