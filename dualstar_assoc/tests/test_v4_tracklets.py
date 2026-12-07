from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import importlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from dualstar.f0_tracking import select_original_tracks
from dualstar.geometry.essential import tangent_basis
from dualstar.io.v4_reader import PIXEL_CONVENTION, TIME_CONVENTION, PublicCamera
from dualstar.io.v4_tracklets import POLICY_UNSET, RawTrackletBatch, adapt_result, adapt_window, serialize_batch
from dualstar.schema import InputError, TrackletBatch


SID = "S0123"
SOURCE_SHA = "f" * 64
CONFIG = {"primary_duration_s": 32., "epochs": [3], "thresholds": [4.]}
CAMERA = PublicCamera(np.array([[1700., 13., 31.5], [0., 1436., 31.5], [0., 0., 1.]]), 64, 64, .05)


def measurement(u, v, noise):
    inverse = np.linalg.inv(CAMERA.intrinsics)
    p = inverse @ [u, v, 1.]
    b = p / np.linalg.norm(p)
    # Deliberately rotate the observation basis away from the geometry convention.
    basis = tangent_basis(b) @ np.array([[.6, -.8], [.8, .6]])
    px = noise * np.array([[.07, .017], [.017, .11]])
    delta = basis.T @ inverse[:, :2] / np.linalg.norm(p)
    cov = delta @ px @ delta.T
    return {"score": 9., "status": "ok", "flags": dict.fromkeys(("edge", "saturated", "merged"), False),
            "location": {"u": u, "v": v, "bearing": b.tolist(), "tangent_basis": basis.tolist(),
                         "covariance_px2": px.tolist(), "covariance_tangent_rad2": ((cov + cov.T) / 2.).tolist(),
                         "residual_rms_adu": .12}}


def payload(*, sid=SID, n_b=5, lag_b=0., missing_b=False):
    times = [44., 52., 60., 68., 76.]
    selected = [0, 2, 4]
    frames, tracking, handoff = [], {}, {}
    for cam, n, lag in (("A", 5, 0.), ("B", n_b, lag_b)):
        tracks = [{"track_id": j, "stable": True, "observations": []} for j in range(n)]
        side = []
        for i, t in enumerate(times):
            peaks = []
            order = list(range(n)) if i % 2 else list(range(n - 1, -1, -1))
            for j in order:
                if missing_b and cam == "B" and i == 2 and j == n - 1:
                    continue
                tracks[j]["observations"].append([i, len(peaks)])
                peaks.append(measurement(12. + 7. * j + .09 * i, 20. + j + lag, 1. + .12 * i + .23 * j))
            side.append({"camera": cam, "frame": i, "timestamp_s": t + lag, "peaks": peaks})
        tracking[cam] = {"tracks": tracks}
        handoff[cam] = select_original_tracks(tracking[cam], side, selected)
        frames.extend(side)
    pairs = [{"frame_a": i, "frame_b": i, "time_a_s": times[i], "time_b_s": times[i] + lag_b, "target_s": times[i]}
             for i in selected]
    complete_b = n_b - int(missing_b)
    reasons = []
    if missing_b:
        reasons.append("MISSING_OBSERVATION")
    if complete_b != 5:
        reasons.append("TRACK_COUNT_MISMATCH")
    if complete_b not in (5, 6, 7, 8):
        reasons.append("N_UNSUPPORTED")
    if lag_b > 1e-8:
        reasons.append("TIME_NOT_ALIGNED")
    return {"opaque_id": sid, "frames": frames,
            "windows": [{"duration_s": 32., "k": 3, "status": "paired", "pairs": pairs}],
            "variants": [{"threshold": 4., "tracking": tracking,
                          "windows": [{"k": 3, "status": "inapplicable" if reasons else "complete_public_tracks",
                                       "reasons": reasons, "cameras": handoff}]}]}


def adapt(raw):
    windows = adapt_result(raw, CAMERA, CONFIG, SOURCE_SHA)
    assert len(windows) == 1
    return windows[0]


def adapt_in_memory(raw):
    frames = {cam: {f["frame"]: f for f in raw["frames"] if f["camera"] == cam} for cam in ("A", "B")}
    [v] = raw["variants"]
    return adapt_window(SID, CAMERA, frames, raw["windows"][0], v, v["windows"][0], SOURCE_SHA)


def test_raw_tracklet_batch_keeps_originals_and_rotates_anisotropic_covariance():
    raw = payload()
    batch, disposition = adapt_in_memory(raw)
    assert isinstance(batch, RawTrackletBatch)
    assert disposition["status"] == "blocked_by_quality_policy"
    assert disposition["structural_reasons"] == []
    assert disposition["quality_reasons"] == ["SIGMA_POLICY_MISMATCH", POLICY_UNSET]
    assert disposition["diagnostics"]["valid_observations"] == 30
    assert disposition["diagnostics"]["motion_over_raw_max_sigma"] > 0
    assert disposition["solver_ready"] is False
    with pytest.raises(InputError, match="SIGMA_POLICY_MISMATCH"):
        batch.require_core()
    assert not batch.covariance_a_tangent.flags.writeable
    np.testing.assert_array_equal(batch.tracklet_ids_a, np.arange(5))
    np.testing.assert_array_equal(batch.times_a_s[:, 0], [44., 60., 76.])
    assert batch.quality_flags["selected_exposures"] == raw["windows"][0]["pairs"]
    assert batch.quality_flags["tracking_result_sha256"] == SOURCE_SHA

    obs = batch.quality_flags["original_observations_a"][1][2]
    assert (obs["frame"], obs["peak"], obs["timestamp_s"]) == (2, 2, 60.)
    source = raw["frames"][obs["frame"]]["peaks"][obs["peak"]]["location"]
    assert all(obs[key] == value for key, value in source.items())
    b = batch.bearing_a[1, 2]
    cov = batch.covariance_a_tangent[1, 2]
    g = tangent_basis(b)
    inverse = np.linalg.inv(CAMERA.intrinsics)
    length = np.linalg.norm(inverse @ [obs["u"], obs["v"], 1.])
    j = g.T @ (np.eye(3) - np.outer(b, b)) @ inverse[:, :2] / length
    np.testing.assert_allclose(cov, j @ np.asarray(obs["covariance_px2"]) @ j.T, rtol=1e-12, atol=1e-22)
    assert np.linalg.norm(cov - obs["covariance_tangent_rad2"]) > 1e-10
    assert cov[0, 1] != 0.
    assert batch.sigma_a_rad[1, 2] == pytest.approx(np.sqrt(np.linalg.eigvalsh(cov)[-1]), rel=1e-12)
    assert np.ptp(batch.sigma_a_rad) > 0

    serialized = serialize_batch(batch)
    assert serialized == adapt(raw)["batch"]
    digest = serialized.pop("input_hash")
    assert digest == sha256(json.dumps(serialized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def test_missing_and_extra_tracks_are_not_padded_or_filled():
    w = adapt(payload(n_b=7, missing_b=True))
    assert w["status"] == "structural_reject"
    assert w["structural_reasons"] == ["MISSING_OBSERVATION", "TRACK_COUNT_MISMATCH"]
    batch = w["batch"]
    assert len(batch["tracklet_ids_a"]) == 5 and len(batch["tracklet_ids_b"]) == 7
    assert not batch["valid_b"][1][6] and batch["valid_b"][0][6] and batch["valid_b"][2][6]
    for field in ("bearing_b", "covariance_b_tangent", "sigma_b_rad"):
        assert batch[field][1][6] is None
    assert batch["quality_flags"]["original_observations_b"][1][6] is None
    assert w["diagnostics"]["complete_selected_tracks"] == [5, 6]
    assert w["diagnostics"]["motion_over_raw_max_sigma"] is None


def test_asynchronous_times_are_preserved_without_common_times():
    w = adapt(payload(lag_b=.03125))
    assert w["status"] == "structural_reject" and w["structural_reasons"] == ["TIME_NOT_ALIGNED"]
    assert w["batch"]["times_a_s"][1] == [60.] * 5
    assert w["batch"]["times_b_s"][1] == [60.03125] * 5
    assert "common_times_s" not in w["batch"]


def test_no_pair_is_structural_not_data_quarantine():
    raw = payload()
    raw["windows"][0].update(status="no_complete_pairing", pairs=[])
    raw["variants"][0]["windows"][0].update(status="no_complete_pairing", reasons=["NO_COMPLETE_PAIRING"], cameras={})
    w = adapt(raw)
    assert w["status"] == "structural_reject" and w["structural_reasons"] == ["NO_COMPLETE_PAIRING"]
    assert w["batch"] is None and w["solver_ready"] is False


def test_equal_sigmas_do_not_unlock_raw_v4_batches():
    batch, _ = adapt_in_memory(payload())
    homogeneous = replace(batch, sigma_a_rad=np.full((3, 5), 1e-4), sigma_b_rad=np.full((3, 5), 1e-4))
    assert TrackletBatch.core_reasons(homogeneous) == []
    assert homogeneous.core_reasons() == [POLICY_UNSET]
    with pytest.raises(InputError) as exc:
        homogeneous.require_core()
    assert exc.value.reason == POLICY_UNSET


@pytest.mark.parametrize("bad", ["duplicate_exposure", "duplicate_frame", "duplicate_ref", "shared_peak",
                                 "unknown_peak", "wrong_time", "invented_handoff_location", "bearing",
                                 "asymmetric", "indefinite", "bad_propagation", "wrong_window_grid"])
def test_invalid_measurements_and_provenance_fail_closed(bad):
    raw = payload()
    [v] = raw["variants"]
    first = v["tracking"]["A"]["tracks"][0]["observations"]
    loc = raw["frames"][0]["peaks"][0]["location"]
    pairs = raw["windows"][0]["pairs"]
    if bad == "duplicate_exposure":
        pairs[1] = deepcopy(pairs[0])
    elif bad == "duplicate_frame":
        raw["frames"].insert(1, deepcopy(raw["frames"][0]))
    elif bad == "duplicate_ref":
        first.insert(0, first[0])
    elif bad == "shared_peak":
        v["tracking"]["A"]["tracks"][1]["observations"][0] = first[0]
    elif bad == "unknown_peak":
        first[0] = [0, 99]
    elif bad == "wrong_time":
        pairs[1]["time_a_s"] += .01
    elif bad == "invented_handoff_location":
        obs = v["windows"][0]["cameras"]["A"]["eligible"][0]["observations"][0]
        obs["location"] = {**obs["location"], "u": obs["location"]["u"] + .3}
    elif bad == "bearing":
        loc["bearing"] = [0., 0., 1.]
    elif bad == "asymmetric":
        loc["covariance_tangent_rad2"][0][1] += 1e-10
    elif bad == "indefinite":
        loc["covariance_px2"][0][0] = -1.
    elif bad == "bad_propagation":
        loc["covariance_tangent_rad2"] = [[2. * x for x in row] for row in loc["covariance_tangent_rad2"]]
    else:
        v["windows"] = []
    w = adapt(raw)
    assert w["status"] == "input_invalid" and w["primary_reason"] == "INPUT_INVALID"
    assert w["solver_ready"] is False and w["batch"] is None and w["detail"]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("run_v4_tracklets_train")


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="requires bwrap")
def test_real_isolation_host_replay_tamper_and_failure_denominator(tmp_path, monkeypatch, runner):
    good, quarantined, failed = SID, "S0124", "S0125"
    roster = dict.fromkeys((good, quarantined, failed), 6)
    reg = {"roster": roster, "configuration": CONFIG, "input_sha256": {}, "scope": runner.SCOPE}
    sources, parent = {}, {}
    for sid in roster:
        directory = tmp_path / sid
        directory.mkdir()
        files = {"camera": directory / "camera.json", "tracking": directory / "tracking.json"}
        raw = payload(sid=sid)
        if sid == quarantined:
            raw["frames"][0]["peaks"][0]["location"]["covariance_px2"][0][0] = -1.
        runner.write_json(files["tracking"], raw)
        runner.write_json(files["camera"], {"width": CAMERA.width, "height": CAMERA.height, "exposure_s": CAMERA.exposure_s,
                                            "K": CAMERA.intrinsics.tolist(), "distortion_coefficients": [0.] * 5,
                                            "time_convention": TIME_CONVENTION, "pixel_convention": PIXEL_CONVENTION})
        reg["input_sha256"][sid] = {f"{key}_sha256": runner.file_sha256(p) for key, p in files.items()}
        sources[sid] = files
        parent[sid] = {"variants": [{"threshold": 4., "windows": [{"k": 3, "status": "complete_public_tracks", "reasons": []}]}]}
    sources[failed]["camera"].write_text("{}", encoding="utf-8")  # Changed after the job digest was fixed.
    monkeypatch.setattr(runner, "source_paths", sources.__getitem__)
    monkeypatch.setattr(runner, "parent_rows", lambda: parent)
    monkeypatch.setattr(runner, "registered", lambda unused: (reg, SOURCE_SHA))
    output = tmp_path / "run"
    summary = runner.run(tmp_path / "registration.json", output)
    assert summary["sequence_denominator"] == 3
    cell = summary["window_grid"]["K3/4"]
    assert cell["status_counts"] == {"blocked_by_quality_policy": 1, "input_invalid": 1, "worker_failed": 1}
    assert cell["batches_constructed"] == 1 and cell["solver_ready"] == 0
    failed_dir = output / "scenes" / failed
    assert "Public v4 adapter input changed" in (failed_dir / "worker.log").read_text()
    assert list((failed_dir / "payload").iterdir()) == []
    quarantine = [json.loads(line) for line in (output / "quarantine.jsonl").read_text().splitlines()]
    assert len(quarantine) == 1 and quarantine[0]["opaque_id"] == quarantined and quarantine[0]["reason"] == "INPUT_INVALID"
    assert runner.verify(tmp_path / "registration.json", output) == summary

    scene = output / "scenes" / good
    result_path, execution_path = scene / "payload/result.json", scene / "execution.json"
    result, execution, launch = map(runner.base.load, (result_path, execution_path, output / "launch.json"))
    assert {p for p, _ in result["isolation"]["mounts"] if p.startswith("/input/")} == {
        f"/input/{good}/camera.json", f"/input/{good}/tracking.json"}
    fake_mounts = deepcopy(result["isolation"])
    fake_mounts["mounts"].append([f"/input/{good}", "ro"])
    with pytest.raises(ValueError, match="mount"):
        runner.check_isolation(good, fake_mounts, launch["host_namespaces"])
    result["windows"][0]["batch"]["sigma_a_rad"][0][0] *= 2.
    result_path.write_text(json.dumps(result), encoding="utf-8")
    execution["result_sha256"] = runner.file_sha256(result_path)
    execution_path.write_text(json.dumps(execution), encoding="utf-8")
    with pytest.raises(ValueError, match="differs on host replay"):
        runner.verify(tmp_path / "registration.json", output)
