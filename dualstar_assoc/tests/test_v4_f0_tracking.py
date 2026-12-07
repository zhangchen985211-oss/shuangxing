from copy import deepcopy
import importlib
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from dualstar.f0_tracking import TrackingConfig, _assignment, select_original_tracks, track_camera
from dualstar.io.v4_reader import PIXEL_CONVENTION, TIME_CONVENTION, read_public_sequence


def peak(x, y=0., *, merged=False, score=8., variance=4e-12):
    b = np.array([x, y, 1.])
    b /= np.linalg.norm(b)
    e = np.array([1., 0., 0.]) - b[0] * b
    e /= np.linalg.norm(e)
    return {"status": "ok", "score": score, "flags": {"merged": merged},
            "location": {"bearing": b.tolist(), "tangent_basis": np.column_stack((e, np.cross(b, e))).tolist(),
                         "covariance_tangent_rad2": [[variance, 0.], [0., variance]]}}


def frame(i, t, *peaks):
    return {"frame": i, "timestamp_s": t, "peaks": list(peaks)}


def test_tracks_with_shuffled_peaks_and_irregular_exposure_times():
    frames = []
    for i, t in enumerate([44., 45.5, 48., 51.5], start=22):
        spots = [peak(.02 + .0001 * t), peak(-.03 - .0002 * t)]
        frames.append(frame(i, t, *(spots if i % 2 == 0 else spots[::-1])))
    result = track_camera(frames, 4.)
    a, b = result["tracks"]
    assert a["observations"] == [[22, 0], [23, 1], [24, 0], [25, 1]]
    assert b["observations"] == [[22, 1], [23, 0], [24, 1], [25, 0]]
    assert all(t["stable"] and t["max_consecutive_hits"] == 4 for t in (a, b))
    selected = select_original_tracks(result, frames, [22, 24, 25])
    assert selected["rejected"] == []
    for t in selected["eligible"]:
        for o in t["observations"]:
            original = frames[o["frame"] - 22]
            assert o["timestamp_s"] == original["timestamp_s"]
            assert o["location"] == original["peaks"][o["peak"]]["location"]


@pytest.mark.parametrize("gap", [1, 2, 3])
def test_short_gap_reconnects_but_does_not_fill_a_selected_observation(gap):
    frames = [frame(i, 2.*i, *([peak(.0004*i)] if i not in range(3, 3+gap) else [])) for i in range(7)]
    result = track_camera(frames, 4.)
    events = result["events"]
    first = result["tracks"][0]
    assert first["stable"]
    if gap <= 2:
        assert len(result["tracks"]) == 1
        assert [e for e in events if e["kind"] == "reconnect"] == [
            {"kind": "reconnect", "frame": 3 + gap, "track_id": 0, "missed_frames": gap}]
        assert len(select_original_tracks(result, frames, [0, 6])["eligible"]) == 1
    else:
        assert len(result["tracks"]) == 2
        assert first["end_reason"] == "miss_limit"
        assert not any(e["kind"] == "reconnect" for e in events)
        assert result["tracks"][1]["observations"] == [[6, 0]]
    selected = select_original_tracks(result, frames, [0, 3, 6])
    assert selected["eligible"] == [] and 3 in selected["rejected"][0]["missing_selected_frames"]


def test_stability_requires_consecutive_observations_and_respects_threshold():
    frames = [frame(i, i, peak(0., score=4.5 if i % 2 == 0 else 3.5)) for i in range(5)]
    result = track_camera(frames, 4.)
    [track] = result["tracks"]
    assert track["observations"] == [[0, 0], [2, 0], [4, 0]]
    assert not track["stable"] and track["max_consecutive_hits"] == 1
    assert select_original_tracks(result, frames, [0, 4])["eligible"] == []
    assert track_camera(frames, 5.) == {"tracks": [], "events": []}


def test_separate_angular_gates_use_elapsed_time_and_cap_step():
    cfg = TrackingConfig(max_speed_rad_s=.001, max_step_rad=.003)
    one = frame(0, 0., peak(0., variance=1e-4))
    # The innovation gate by itself accepts these displacements with this covariance.
    assert len(track_camera([one, frame(1, 1., peak(.0015, variance=1e-4))], 4., cfg)["tracks"]) == 2
    assert len(track_camera([one, frame(1, 2., peak(.0015, variance=1e-4))], 4., cfg)["tracks"]) == 1
    assert len(track_camera([one, frame(1, 8., peak(.004, variance=1e-4))], 4., cfg)["tracks"]) == 2


def test_ambiguous_crossing_ends_tracks_rather_than_swapping_observations():
    before = [frame(i, 2.*i, peak(-x), peak(x)) for i, x in enumerate([.0012, .0008, .0004])]
    frames = [*before, frame(3, 6., peak(0., .00001), peak(0., -.00001)),
              frame(4, 8., peak(.0004), peak(-.0004))]
    result = track_camera(frames, 4.)
    assert [e for e in result["events"] if e["kind"] == "ambiguous_assignment"] == [
        {"kind": "ambiguous_assignment", "frame": 3, "track_ids": [0, 1], "peaks": [0, 1]}]
    assert [t["end_reason"] for t in result["tracks"]] == ["ambiguous_assignment"]*2 + ["end_of_window"]*2
    assert [t["observations"][-1][0] for t in result["tracks"]] == [2, 2, 4, 4]
    assert select_original_tracks(result, frames, [0, 4])["eligible"] == []


def test_suspected_merge_blocks_link_and_unrelated_track_survives():
    frames = [frame(i, 2.*i, peak(.0004*i, merged=i == 3), peak(.01)) for i in range(5)]
    result = track_camera(frames, 4.)
    a, b, c = result["tracks"]
    assert a["end_reason"] == "suspected_merge" and a["observations"][-1] == [2, 0]
    assert b["stable"] and b["observations"] == [[i, 1] for i in range(5)]
    assert c["observations"] == [[4, 0]]
    assert {e["kind"] for e in result["events"] if e["frame"] == 3} == {"suspected_merge", "break"}


@pytest.mark.parametrize("n,m", [(1, 3), (3, 1), (3, 3), (3, 4)])
def test_ambiguity_union_matches_brute_force_partial_assignments(n, m):
    rng = np.random.default_rng(719)
    cfg = TrackingConfig()
    for _ in range(20):
        costs = rng.choice([0., 0.25, 4., 9., np.inf], size=(n, m))
        solutions = []
        for choices in product(range(-1, m), repeat=n):
            real = {i: j for i, j in enumerate(choices) if j >= 0}
            if len(set(real.values())) != len(real):
                continue
            v = sum(costs[i, j] for i, j in real.items()) + cfg.miss_cost*(n-len(real)) + cfg.birth_cost*(m-len(real))
            solutions.append((v, set(real.items())))
        best = min(v for v, _ in solutions)
        links, rows, cols = _assignment(costs, cfg)
        chosen = set(links.items())
        assert (best, chosen) in solutions
        difference = {edge for v, alt in solutions if v - best <= cfg.ambiguity_cost_delta for edge in chosen ^ alt}
        assert rows == {i for i, _ in difference} and cols == {j for _, j in difference}


@pytest.mark.parametrize("i,t", [(2, 2.), (1, 0.), (1, float("nan"))])
def test_duplicate_or_skipped_frame_record_is_not_a_missing_detection(i, t):
    with pytest.raises(ValueError, match="contiguous frames"):
        track_camera([frame(0, 0.), frame(i, t)], 4.)


def test_invalid_tangent_covariance_rejected():
    d = peak(.001, variance=-1.)
    with pytest.raises(ValueError, match="tangent covariance"):
        track_camera([frame(0, 0., d)], 4.)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("run_v4_f0_tracking_train")


@pytest.mark.parametrize("asymmetry", ["counts", "times", "missing"])
def test_tracking_handoff_retains_inapplicability_without_padding_or_retiming(runner, asymmetry):
    cfg = {"exposures": runner.base.config(), "tracking": {}}
    times = [44., 60., 76.]
    offsets = {"A": 0., "B": .03125 if asymmetry == "times" else 0.}
    frames = []
    for camera in ("A", "B"):
        for i, t in enumerate(times):
            n = 6 if camera == "B" and asymmetry == "counts" else 5
            # A miss at the last *selected* exposure on an otherwise stable track.
            if i == 2 and camera == "B" and asymmetry == "missing":
                frames.append({"camera": camera, **frame(2, t - 1., *(peak(.01*j) for j in range(5)))})
                i = 3
                n = 4
            frames.append({"camera": camera, **frame(i, t + offsets[camera], *(peak(.01*j) for j in range(n)))})
    pairs = [{"frame_a": i, "frame_b": 3 if i == 2 and asymmetry == "missing" else i,
              "time_a_s": t, "time_b_s": t + offsets["B"]} for i, t in enumerate(times)]
    windows = [{"duration_s": 32., "k": 3, "pairs": pairs}]
    variants = runner.track_windows(frames, windows, cfg)
    for variant in variants:
        [w] = variant["windows"]
        assert w["status"] == "inapplicable"
        if asymmetry == "counts":
            assert w["reasons"] == ["TRACK_COUNT_MISMATCH"]
            assert len(w["cameras"]["B"]["eligible"]) == 6
        elif asymmetry == "times":
            assert w["reasons"] == ["TIME_NOT_ALIGNED"]
            assert w["cameras"]["B"]["eligible"][0]["observations"][0]["timestamp_s"] == 44.03125
        else:
            assert "MISSING_OBSERVATION" in w["reasons"]
            assert len(w["cameras"]["B"]["eligible"]) == 4


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="requires bwrap")
def test_isolated_tracking_worker_uses_all_frames_and_checks_replay(tmp_path, runner, monkeypatch):
    sid, view = "S0123", tmp_path / "public"
    public = view / sid / "algorithm_input"
    public.mkdir(parents=True)
    monkeypatch.setattr(runner.base, "VIEW", view)
    y, x = np.indices((64, 64))
    image = np.full((64, 64), 100.)
    for u, v in [(10., 11.), (22.2, 11.), (36.7, 16.), (12., 47.), (45., 46.)]:
        image += 600. * np.exp(-((x-u)**2 + (y-v)**2) / (2*.9**2))
    for cam in ("A", "B"):
        np.savez(public / f"{cam}.npz", images=np.stack([np.round(image).astype(np.uint16)]*5),
                 timestamps_s=np.array([44., 52., 60., 68., 76.]))
    (public / "camera.json").write_text(json.dumps({"width": 64, "height": 64, "exposure_s": .05,
                                                     "K": [[1450., 0., 31.5], [0., 1450., 31.5], [0., 0., 1.]],
                                                     "distortion_coefficients": [0.]*5, "time_convention": TIME_CONVENTION,
                                                     "pixel_convention": PIXEL_CONVENTION}))
    cfg = {"exposures": runner.base.config(), "tracking": {}}
    old = {"configuration": cfg["exposures"], "public_arrays": {sid: runner.base.arrays(read_public_sequence(view, sid))}}

    def launch(name, command, config):
        path = tmp_path / f"{name}.json"
        runner.write_json(path, config)
        output = tmp_path / name
        output.mkdir()
        proc = subprocess.run(command(shutil.which("bwrap"), sid, path, output), capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return runner.base.load(output / "result.json"), runner.file_sha256(path)

    base_payload, _ = launch("smoke", runner.base.command, cfg["exposures"])
    payload, digest = launch("tracking", runner.command, cfg)
    host_ns = runner.namespace_ids()
    assert runner.check_payload(sid, payload, old, cfg, digest, host_ns, base_payload) == 6
    assert len(payload["frames"]) == 10
    assert all(w["status"] == "complete_public_tracks" for v in payload["variants"] for w in v["windows"])
    missing = {**payload, "frames": [e for e in payload["frames"] if e["frame"] != 1]}
    with pytest.raises(ValueError, match="continuous v4 exposure"):
        runner.check_payload(sid, missing, old, cfg, digest, host_ns, base_payload)
    changed = deepcopy(payload)
    changed["variants"][0]["tracking"]["A"]["tracks"][0]["observations"][0][1] += 1
    with pytest.raises(ValueError, match="Tracking replay differs"):
        runner.check_payload(sid, changed, old, cfg, digest, host_ns, base_payload)
