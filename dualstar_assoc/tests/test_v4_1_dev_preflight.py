"""Source-only tests; never read the original deliveries or run an association."""

from copy import deepcopy
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

from dualstar.io.v4_reader import PIXEL_CONVENTION, TIME_CONVENTION, read_public_sequence


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return tuple(importlib.import_module(n) for n in ("run_v4_1_dev_preflight", "v4_1_dev_family", "v4_candidate_artifacts"))


def family(f, fid, seed, offset=0., shift=0., flip=False):
    ref = [7e6 + offset, 0, 0, 0, 7500., shift]
    targets = [[7e6 + offset, i * 100., 0, 0, 7500., shift] for i in range(1, 4)]
    return {"family_id": fid, "base_seed": seed, "namespace": "test", **f.signature(ref, targets[::-1] if flip else targets)}


@pytest.mark.parametrize("seed,offset,shift,expected", [(1, 100., 0., "BASE_SEED_REUSED"), (2, 0., 0., "EXACT_BASE_STATE"),
                                                        (2, 9., .009, "NEAR_BASE_STATE"), (2, 10.1, 0., None),
                                                        (2, 0., .0101, None)])
def test_family_identity_does_not_depend_on_opaque_id_or_target_order(modules, seed, offset, shift, expected):
    _, f, _ = modules
    left, right = family(f, 1, 1), family(f, 200, seed, offset, shift, flip=True)
    assert f.duplicate_reason(left, right) == expected


def test_legacy_and_development_deduplication_keep_all_conflicts(modules):
    _, f, _ = modules
    old = [family(f, 0, 10), family(f, 1, 11, offset=100.)]
    dev = [family(f, 500, 13, offset=109.), family(f, 501, 14, offset=109.)]
    result = f.audit_families(old, dev)
    assert result["comparisons"] == 5
    assert [(r["family"], r["against"], r["reason"]) for r in result["conflicts"]] == [
        (500, 1, "NEAR_BASE_STATE"), (501, 1, "NEAR_BASE_STATE"), (501, 500, "EXACT_BASE_STATE")]
    with pytest.raises(ValueError, match="Invalid family"):
        f.signature([0., np.nan, 0., 0., 0., 0.], [[0.] * 6])


def test_refuse_overwrites_old_root_and_symlink(modules, tmp_path):
    r, _, _ = modules
    owner, old = tmp_path / "new", tmp_path / "old"
    owner.mkdir()
    old.mkdir()
    r._fresh_run_path(owner / "first", owner)
    with pytest.raises(ValueError, match="canonical path"):
        r._fresh_run_path(old / "prior_release", owner)
    (owner / "present").mkdir()
    with pytest.raises(FileExistsError, match="no overwrite"):
        r._fresh_run_path(owner / "present", owner)
    (owner / "link").symlink_to(old, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical path"):
        r._fresh_run_path(owner / "link", owner)
    with pytest.raises(ValueError, match="canonical path"):
        r._fresh_run_path(owner / "link" / "in_old_root", owner / "link")
    assert list(old.iterdir()) == []


def public_fixture(root, art):
    sid = "S6001"
    folder = root / sid / "algorithm_input"
    folder.mkdir(parents=True)
    cam = {"K": [[12., 0., 1.], [0., 12., 1.], [0., 0., 1.]], "width": 3, "height": 3, "exposure_s": .1,
           "distortion_coefficients": [0.] * 5, "pixel_convention": PIXEL_CONVENTION, "time_convention": TIME_CONVENTION}
    art.write(folder / "camera.json", cam)
    for side in ("A", "B"):
        np.savez_compressed(folder / f"{side}.npz", images=np.zeros((3, 3, 3), dtype=np.uint16),
                            timestamps_s=np.array([44., 60., 76.]))
    dev = {"scenes": [{"opaque_id": sid}], "original_exposure_times_s": [44., 60., 76.],
           "window": {"center_s": 60., "duration_s": 32., "k": 2, "target_tolerance_s": 1., "sync_tolerance_s": .05}}
    return sid, folder, cam, dev


@pytest.mark.parametrize("leak", ["inside_npz", "camera_seed", "beside_public", "symlink", "unknown_file", "wrong_time"])
def test_public_export_fails_closed(modules, tmp_path, leak):
    r, _, a = modules
    sid, folder, cam, dev = public_fixture(tmp_path, a)
    if leak == "inside_npz":
        np.savez_compressed(folder / "A.npz", images=np.zeros((3, 3, 3), dtype=np.uint16),
                            timestamps_s=np.array([44., 60., 76.]), target_id=np.array([1]))
    elif leak == "camera_seed":
        (folder / "camera.json").unlink()
        a.write(folder / "camera.json", {**cam, "seed": 123})
    elif leak == "beside_public":
        (folder.parent / "evaluation_only").mkdir()
    elif leak == "symlink":
        (folder / "A.npz").unlink()
        (folder / "A.npz").symlink_to(folder / "B.npz")
    elif leak == "unknown_file":
        (folder / "family_id.txt").touch()
    else:
        np.savez_compressed(folder / "A.npz", images=np.zeros((3, 3, 3), dtype=np.uint16),
                            timestamps_s=np.array([44., 60., 76.5]))
    with pytest.raises(ValueError):
        r._public_manifest(tmp_path, dev)


@pytest.mark.parametrize("tamper", ["missing_lock", "public_file", "probe_receipt"])
def test_private_audit_denied_if_public_not_frozen(modules, tmp_path, monkeypatch, tamper):
    r, _, a = modules
    pub = tmp_path / "public"
    sid, folder, _, dev = public_fixture(pub, a)
    regpath = tmp_path / "reg.json"
    reg = {"development": dev}
    a.write(regpath, reg)
    monkeypatch.setattr(r, "REG", regpath)
    original_load = r.load

    def guarded_load(p):
        assert "evaluation_only" not in p.parts, "Private label file opened before verification"
        return original_load(p)

    monkeypatch.setattr(r, "load", guarded_load)
    if tamper != "missing_lock":
        a.write(tmp_path / "public_manifest.json", r._public_manifest(pub, dev))
        a.write(tmp_path / "probe_job.json", {"window": dev["window"], "address_space_bytes": r.AS_BYTES})
        a.write(tmp_path / "launch.json", {})
        worker = tmp_path / "worker" / sid
        worker.mkdir(parents=True)
        (worker / "worker.log").touch()
        a.write(worker / "probe.json", {})
        r._freeze(tmp_path, reg)
        if tamper == "public_file":
            (folder / "camera.json").write_text("{}")
        else:
            (worker / "probe.json").write_text('{"unexpected": true}')
    with pytest.raises((FileNotFoundError, ValueError)):
        r._audit(tmp_path, reg)


@pytest.mark.parametrize("error", [None, "duplicate_local_id", "shifted_time", "projection", "wrong_depth", "negative_weight"])
def test_independent_truth_schema_projection_and_time(modules, tmp_path, error):
    _, _, a = modules
    sid, _, _, _ = public_fixture(tmp_path, a)
    seq = read_public_sequence(tmp_path, sid)
    m, n = 3, 2
    times = np.array([44., 60., 76.])
    q = np.broadcast_to(np.array([[-1., 0., 100.], [1., 0., 100.]]), (m, n, 3)).copy()
    o = np.broadcast_to(np.array([7e6, 0., 0.]), (m, 3))
    q_image = q @ seq.camera.intrinsics.T
    fields = {"time_s": times, "target_id": np.arange(1, n + 1), "local_truth_track_id": np.array([102, 101]),
              "visible_geometry": np.ones((m, n), dtype=bool), "uv_px": q_image[..., :2] / q_image[..., 2:],
              "expected_e_on_sensor": np.full((m, n), 30.), "nearest_visible_px": np.full((m, n), 3.),
              "observer_position_m": o, "target_position_m": q + o[:, None, :], "R_eci_to_camera": np.tile(np.eye(3), (m, 1, 1)),
              "depth_m": q[..., 2], "exposure_node_time_s": times[:, None] + np.linspace(-.04, .04, 5), "exposure_weights": np.full(5, .2)}
    c = importlib.import_module("v4_1_dev_evaluate")
    if error is None:
        assert c._camera_checks(fields, seq.a, seq.camera, n, 101)[0].target_ids == {1, 2}
        return
    key, bad = {"duplicate_local_id": ("local_truth_track_id", np.array([101, 101])),
                "shifted_time": ("time_s", times + .1), "projection": ("uv_px", fields["uv_px"] + .1),
                "wrong_depth": ("depth_m", fields["depth_m"] - 1.),
                "negative_weight": ("exposure_weights", np.array([-.1, .3, .3, .3, .2]))}[error]
    with pytest.raises(ValueError):
        c._camera_checks({**fields, key: bad}, seq.a, seq.camera, n, 101)


def test_probe_mounts_no_lineage_truth_or_second_scene(modules, tmp_path):
    r, _, a = modules
    sid, folder, _, _ = public_fixture(tmp_path / "public", a)
    scene = folder.parent
    mounts = r._command(r.PROBE, r.PROBE_APP, tmp_path / "probe_job.json", tmp_path / "out", scene=scene)
    data_mounts = [(mounts[i+1], mounts[i+2]) for i, arg in enumerate(mounts) if arg == "--ro-bind"]
    assert (str(scene), f"/input/{sid}") in data_mounts
    assert len([p for p in data_mounts if p[1].startswith("/input/")]) == 1
    assert not any("legacy" in p[1] or "evaluation_only" in p[0] for p in data_mounts)
    assert "--unshare-all" in mounts and "--clearenv" in mounts


def test_registration_cannot_switch_to_formal_role(modules, tmp_path, monkeypatch):
    r, _, a = modules
    config = deepcopy(a.load(r.CONFIG))
    config["role"] = "test"
    config_path = tmp_path / "bad.json"
    a.write(config_path, config)
    monkeypatch.setattr(r, "CONFIG", config_path)
    with pytest.raises(ValueError, match="development preflight"):
        r._config()
