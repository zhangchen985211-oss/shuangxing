"""Read-back QA for quarantined G1 fixtures; never runs association or scores."""

from hashlib import sha256

import numpy as np

from dualstar.io.v4_reader import read_public_sequence
from v4_candidate_artifacts import check_hashes, load, require


TRUTH_FIELDS = frozenset({"time_s", "target_id", "local_truth_track_id", "visible_geometry", "uv_px", "expected_e_on_sensor",
                          "nearest_visible_px", "observer_position_m", "observer_velocity_m_s", "target_position_m", "target_velocity_m_s",
                          "R_eci_to_camera", "depth_m", "exposure_node_time_s", "exposure_weights"})


def _files(root, names):
    require(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()} == set(names)
            and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
            "Fixture file allowlist or isolation differs")


def _truth(path):
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.zip.namelist()) == sorted(f"{k}.npy" for k in TRUTH_FIELDS), "Unexpected private truth fields")
        return {k: archive[k] for k in TRUTH_FIELDS}


def _finite(fields, name, shape):
    a = fields[name]
    require(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all(), f"Invalid QA array: {name}")
    return a


def _check_camera(fields, exposure, camera, times, proposal, side, local_ids, offsets, weights):
    f, n = len(times), proposal["n"]
    require(np.array_equal(exposure.timestamps_s, times)
            and np.array_equal(_finite(fields, "time_s", (f,)), times), "Exposure midpoints differ")
    target, local = fields["target_id"], fields["local_truth_track_id"]
    require(target.dtype.kind in "iu" and local.dtype.kind in "iu" and np.array_equal(target, np.arange(1, n + 1))
            and np.array_equal(local, local_ids) and len(np.unique(local)) == n, "Invalid truth identity roster")
    require(np.array_equal(_finite(fields, "exposure_node_time_s", (f, 5)), times[:, None] + offsets)
            and np.array_equal(_finite(fields, "exposure_weights", (5,)), weights), "Exposure integration differs")
    x = _finite(fields, "target_position_m", (f, n, 3))
    v = _finite(fields, "target_velocity_m_s", (f, n, 3))
    o = _finite(fields, "observer_position_m", (f, 3))
    ov = _finite(fields, "observer_velocity_m_s", (f, 3))
    require(np.array_equal(np.c_[x[0], v[0]], proposal["targets"]) and np.array_equal(np.r_[o[0], ov[0]], proposal["observers"][side]),
            "Exported epoch states differ from the checked lineage")
    rot = _finite(fields, "R_eci_to_camera", (f, 3, 3))
    require(np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-10, rtol=0.)
            and np.allclose(np.linalg.det(rot), 1., atol=1e-10, rtol=0.), "Non-rigid camera rotation")
    q = np.einsum("fij,fnj->fni", rot, x - o[:, None, :])
    uv = _finite(fields, "uv_px", (f, n, 2))
    depth = _finite(fields, "depth_m", (f, n))
    electron = _finite(fields, "expected_e_on_sensor", (f, n))
    vis = fields["visible_geometry"]
    require(vis.shape == (f, n) and vis.dtype == np.bool_ and np.all(electron >= 0.)
            and np.allclose(depth, q[..., 2], atol=1e-8, rtol=0.) and np.all(depth[vis] > 0.)
            and np.all((uv[vis] >= -.5) & (uv[vis] < np.array([camera.width, camera.height]) - .5)),
            "Depth, visibility or electron budget differs")
    # This is geometric consistency, not a filter for dim/difficult samples.
    h = q @ camera.intrinsics.T
    require(np.all(depth != 0.) and np.allclose(uv, h[..., :2] / h[..., 2:], atol=1e-8, rtol=0.), "Invalid reprojection")
    near = fields["nearest_visible_px"]
    sep = np.linalg.norm(uv[:, :, None] - uv[:, None, :], axis=-1)
    eligible = vis[:, :, None] & vis[:, None, :] & ~np.eye(n, dtype=bool)[None]
    require(near.shape == (f, n) and near.dtype == np.float64
            and np.allclose(near, np.where(eligible, sep, np.inf).min(axis=-1), atol=1e-8, rtol=0.),
            "Visible-neighbor geometry differs")
    return x, v, local


def check_fixture_scene(stage, truth, sid, files, *, times, camera_doc, proposal, local_ids, frame_hashes, offsets, weights):
    """Check both representations from disk inside the private quarantine."""
    public_dir = stage / sid / "algorithm_input"
    _files(public_dir, ("A.npz", "B.npz", "camera.json"))
    _files(truth, ("A_truth.npz", "B_truth.npz"))
    check_hashes(public_dir, files["anonymous"])
    check_hashes(truth, files["private"])
    seq = read_public_sequence(stage, sid)
    require(load(public_dir / "camera.json") == camera_doc, "Camera parameters differ from the renderer")
    result = {}
    for side in ("A", "B"):
        exposure = getattr(seq, side.lower())
        require(frame_hashes[side] == [sha256(p.astype("<u2", copy=False).tobytes()).hexdigest() for p in exposure.images],
                "Read-back pixel hashes differ from rendered frames")
        result[side] = _check_camera(_truth(truth / f"{side}_truth.npz"), exposure, seq.camera, times, proposal, side,
                                     local_ids[side], offsets, weights)
    a, b = result["A"], result["B"]
    require(all(np.array_equal(x, y) for x, y in zip(a[:2], b[:2], strict=True)) and not set(a[2]) & set(b[2]),
            "Cross-camera target states or camera-local identities differ")
    return 2 * len(times)
