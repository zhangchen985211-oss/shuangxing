from dataclasses import replace
import importlib
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from dualstar import f0
from dualstar.io.v4_reader import (PIXEL_CONVENTION, TIME_CONVENTION, PublicCamera,
                                  read_public_sequence, select_exposure_pairs)


SID = "S0123"


@pytest.fixture
def camera():
    return PublicCamera(np.array([[1451., 3., 31.5], [0., 1455., 31.5], [0., 0., 1.]]), 64, 64, .05)


def gaussian(u=34.25, v=23.6, amplitude=800.):
    y, x = np.indices((64, 64))
    return np.round(100 + amplitude * np.exp(-((x-u)**2 + (y-v)**2) / (2*.9**2))).astype(np.uint16)


@pytest.fixture
def view(tmp_path, camera):
    root = tmp_path / "public"
    public = root / SID / "algorithm_input"
    public.mkdir(parents=True)
    data = np.stack([gaussian()] * 3)
    times = np.array([44., 60., 76.])
    for side in ("A", "B"):
        np.savez(public / f"{side}.npz", images=data, timestamps_s=times)
    (public / "camera.json").write_text(json.dumps({
        "width": camera.width, "height": camera.height, "K": camera.intrinsics.tolist(),
        "distortion_coefficients": [0.] * 5, "exposure_s": camera.exposure_s,
        "time_convention": TIME_CONVENTION, "pixel_convention": PIXEL_CONVENTION,
    }))
    return root, public


def test_reader_keeps_public_midpoints_and_immutable_arrays(view):
    root, _ = view
    seq = read_public_sequence(root, SID)
    assert seq.a.timestamps_s.tolist() == [44., 60., 76.]
    assert seq.a.images.shape == (3, 64, 64) and seq.b.images.dtype == np.uint16
    assert not any(v.flags.writeable for v in (seq.a.images, seq.b.timestamps_s, seq.camera.intrinsics))
    with pytest.raises(ValueError, match="opaque"):
        read_public_sequence(root, "../S0123")


@pytest.mark.parametrize("extra", ("evaluation_only", "truth.json", "visualization"))
def test_reader_refuses_extra_files(view, extra):
    root, path = view
    ((path.parent if extra == "evaluation_only" else path) / extra).touch()
    with pytest.raises(ValueError):
        read_public_sequence(root, SID)


@pytest.mark.parametrize("entry", ("root", "scene", "algorithm_input", "A.npz", "camera.json"))
def test_reader_refuses_symlinks(view, entry):
    root, path = view
    entry = {"root": root, "scene": root / SID, "algorithm_input": path}.get(entry, path / entry)
    other = root.parent / "not_materialized"
    entry.rename(other)
    entry.symlink_to(other)
    with pytest.raises(ValueError):
        read_public_sequence(root, SID)


@pytest.mark.parametrize("change", ("extra_key", "fake_npz", "image_dtype", "image_shape", "time_dtype",
                                    "nonfinite_time", "duplicate_time", "reversed_time"))
def test_reader_rejects_nonnominal_npz(view, change):
    root, path = view
    images = np.zeros((3, 64, 64), dtype=np.uint16)
    times = np.array([44., 60., 76.])
    if change == "fake_npz":
        with (path / "A.npz").open("wb") as stream:
            np.save(stream, images)
    else:
        images = images.astype(np.float32) if change == "image_dtype" else images
        images = images[:, :, :-1] if change == "image_shape" else images
        times = times.astype(np.float32) if change == "time_dtype" else times
        if change in {"nonfinite_time", "duplicate_time", "reversed_time"}:
            times[1] = {"nonfinite_time": np.nan, "duplicate_time": 44., "reversed_time": 40.}[change]
        extra = {"target_id": np.arange(3)} if change == "extra_key" else {}
        np.savez(path / "A.npz", images=images, timestamps_s=times, **extra)
    with pytest.raises(ValueError):
        read_public_sequence(root, SID)


@pytest.mark.parametrize("edit", ({"distortion_coefficients": [1., 0., 0., 0., 0.]}, {"time_convention": "start"},
                                  {"pixel_convention": "one_based"}, {"family_id": 1}, {"height": True}))
def test_reader_refuses_camera_contract_mismatch(view, edit):
    root, path = view
    path = path / "camera.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **edit}))
    with pytest.raises(ValueError):
        read_public_sequence(root, SID)


def select(a, b, k=2, target=.5, sync=.25):
    return select_exposure_pairs(a, b, center_s=1., duration_s=2., k=k,
                                 target_tolerance_s=target, sync_tolerance_s=sync)


def test_pairing_retains_true_exposures_and_tests_both_tolerances():
    pairs = select([-.5, 2.], [-.25, 2.25])
    assert [(p.target_s, p.time_a_s, p.time_b_s) for p in pairs] == [(0., -.5, -.25), (2., 2., 2.25)]
    assert select([-.5, 2.], [-.25, 2.25], target=.49) is None
    assert select([-.5, 2.], [-.25, 2.25], sync=.24) is None
    assert select([1.], [1.], target=1.) is None


def test_pairing_ties_use_sync_then_exposure_time():
    assert select([-.25, .25, 2.], [0., .25, 2.])[0].time_a_s == .25
    assert select([-.25, .25, 2.], [-.25, .25, 2.])[0].time_a_s == -.25


def test_pairing_backtracks_if_best_local_pair_cannot_complete():
    pairs = select([-.5, .1, 2.], [-.5, .1, 2.], k=3, target=.91, sync=0.)
    assert [(p.frame_a, p.frame_b) for p in pairs] == [(0, 0), (1, 1), (2, 2)]


@pytest.mark.parametrize("k", [2, 3])
def test_pairing_matches_brute_force_on_small_irregular_exposure_grids(k):
    rng = np.random.default_rng(7)
    for _ in range(30):
        a, b = (sorted(rng.choice(np.arange(-3, 12), 5, replace=False) / 4) for _ in "AB")
        targets = [0., 2.] if k == 2 else [0., 1., 2.]
        per_target = [sorted((max(abs(x-t), abs(y-t)), abs(x-y), x, y, i, j)
                             for i, x in enumerate(a) for j, y in enumerate(b)
                             if max(abs(x-t), abs(y-t)) <= .75 and abs(x-y) <= .5) for t in targets]
        valid = (combo for combo in product(*per_target) if all(l[-2] < r[-2] and l[-1] < r[-1]
                                                               for l, r in zip(combo, combo[1:])))
        first = next(valid, None)
        expected = tuple(c[-2:] for c in first) if first else None
        pairs = select(a, b, k=k, target=.75, sync=.5)
        assert (tuple((p.frame_a, p.frame_b) for p in pairs) if pairs else None) == expected


def test_f0_localizes_a_subpixel_gaussian_and_propagates_covariance(camera):
    [peak] = f0.detect_frame(gaussian(), camera)
    assert peak["status"] == "ok" and not any(peak["flags"].values())
    loc = peak["location"]
    assert [loc["u"], loc["v"]] == pytest.approx([34.25, 23.6], abs=.01)
    assert loc["width_px"] == pytest.approx(.9, abs=.01)
    basis, inv = np.array(loc["tangent_basis"]), np.linalg.inv(camera.intrinsics)

    def bearing(u, v):
        r = inv @ [u, v, 1.]
        return r / np.linalg.norm(r)

    u, v, h = loc["u"], loc["v"], 1e-3
    b = bearing(u, v)
    assert loc["bearing"] == pytest.approx(b, abs=1e-12)
    np.testing.assert_allclose(basis.T @ b, np.zeros(2), atol=1e-14)
    jac = basis.T @ np.column_stack((bearing(u+h, v)-bearing(u-h, v), bearing(u, v+h)-bearing(u, v-h))) / (2*h)
    pix = np.array(loc["covariance_px2"])
    tangent = np.array(loc["covariance_tangent_rad2"])
    assert np.linalg.eigvalsh(pix)[0] > 0
    np.testing.assert_allclose(tangent, jac @ pix @ jac.T, rtol=1e-5, atol=1e-21)


def test_f0_no_detection_on_flat_input_and_nearby_plateau_is_marked(camera):
    assert f0.detect_frame(np.full((64, 64), 100, dtype=np.uint16), camera) == []
    [peak] = f0.detect_frame(gaussian(u=32.5, v=24.), camera)
    assert peak["flags"]["merged"] and peak["nms_suppressed_peaks"] == 1
    assert peak["seed_u"] == 32


@pytest.mark.parametrize("reason", ("edge", "saturated", "singular_covariance", "fit_outside_window"))
def test_f0_preserves_failed_localizations_without_covariance(camera, monkeypatch, reason):
    image = gaussian(u=2.2) if reason == "edge" else gaussian()
    config = f0.F0Config()
    if reason == "saturated":
        image[24, 34] = 65535
    elif reason == "singular_covariance":
        config = replace(config, max_jacobian_condition=1.)
    elif reason == "fit_outside_window":
        monkeypatch.setattr(f0, "least_squares", lambda *args, **kwargs: SimpleNamespace(success=True, x=[3.1, 0., 800., .9, 100.]))
    [peak] = f0.detect_frame(image, camera, config)
    assert peak["status"] == reason and peak["location"] is None


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("run_v4_f0_train")


def test_roster_uses_only_train_control_and_design_counts(tmp_path, runner):
    source = tmp_path
    for entry in (runner.SPLITS, runner.CATALOG):
        (source / entry).parent.mkdir(exist_ok=True)
    rows = [[f"S{i:04}", "train", "control", "6" if i < 5 else "8", str(i), "0"] for i in range(12)]
    rows.extend([["S0100", "test", "control", "6", "100", "6"],
                 ["S0101", "validation", "control", "8", "101", "8"],
                 ["S0102", "train", "wide_baseline", "6", "102", "6"],
                 ["S0103", "train", "control", "10", "103", "10"]])
    (source / runner.SPLITS).write_text(json.dumps({g: [r[0] for r in rows if r[1] == g]
                                                    for g in ("train", "validation", "test")}))
    (source / runner.CATALOG).write_text("sequence_id,split,profile,target_count,family_id,shared_ids_anytime\n"
                                        + "\n".join(",".join(r) for r in rows) + "\n")
    assert runner.train_roster(source) == {r[0]: int(r[3]) for r in rows[:12]}


def test_host_view_audit_rejects_symlink_before_mount(view, runner):
    root, path = view
    roster = {SID: 6}
    expected = {p: runner.file_sha256(root / p) for p in runner.public_paths(roster)}
    runner.verify_view(root, roster, expected, verify_source=False)
    target = root.parent / "original"
    path.parent.rename(target)
    (root / SID).symlink_to(target)
    with pytest.raises(ValueError, match="public directory"):
        runner.verify_view(root, roster, expected, verify_source=False)


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="requires bwrap")
def test_worker_mounts_one_opaque_sequence_and_audit_rejects_changed_pair(view, runner, tmp_path, monkeypatch):
    root, _ = view
    monkeypatch.setattr(runner, "VIEW", root)
    out = tmp_path / "output"
    out.mkdir()
    config_path, cfg = tmp_path / "config.json", runner.config()
    runner.write_json(config_path, cfg)
    proc = subprocess.run(runner.command(shutil.which("bwrap"), SID, config_path, out),
                          capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    seq = read_public_sequence(root, SID)
    reg = {"configuration": cfg, "isolation": "bwrap_required", "public_arrays": {SID: runner.arrays(seq)}}
    result = runner.load(out / "result.json")
    digest, host_ns = runner.file_sha256(config_path), runner.namespace_ids()
    windows = runner.check_result(SID, result, reg, digest, host_ns)
    assert [w["duration_s"] for w in windows if w["status"] == "paired"] == [32., 32.]
    assert len(result["frames"]) == 6
    first = next(w for w in result["windows"] if w["pairs"])["pairs"][0]
    first["frame_a"] = 1
    with pytest.raises(ValueError, match="pairing"):
        runner.check_result(SID, result, reg, digest, host_ns)
