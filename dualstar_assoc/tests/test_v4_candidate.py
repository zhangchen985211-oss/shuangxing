from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pytest

from dualstar.baselines.g0_v4 import METHOD, solve_g0_v4, solver_configuration
from dualstar.f0_tracking import select_original_tracks
from dualstar.geometry.essential import essential_from_pose, tangent_basis
from dualstar.geometry.objective import PairedObservations, objective_v1
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, V_FLOOR, objective_v2
from dualstar.io.v4_candidate import admit_candidate, admission_configuration, canonical_json
from dualstar.io.v4_tracklets import adapt_result
from test_v4_tracklets import CAMERA, SID, SOURCE_SHA, measurement, payload


ROOT = Path(__file__).resolve().parents[2]


def candidate_input(**kwargs):
    src = payload(**kwargs)
    src["windows"][0].update(k=2, pairs=src["windows"][0]["pairs"][::2])
    var = src["variants"][0]
    var["threshold"] = 5.
    var["windows"][0]["k"] = 2
    _restart_handoff(src)
    return src


def _restart_handoff(src):
    var = src["variants"][0]
    sides = var["windows"][0]["cameras"]
    for side in ("A", "B"):
        choices = [p[f"frame_{side.lower()}"] for p in src["windows"][0]["pairs"]]
        sides[side] = select_original_tracks(var["tracking"][side],
                                            [f for f in src["frames"] if f["camera"] == side], choices)
    counts = [len(sides[c]["eligible"]) for c in ("A", "B")]
    reasons = []
    if not all(counts):
        reasons.append("NO_COMPLETE_TRACKS")
    if any(r["stable"] for s in sides.values() for r in s["rejected"]):
        reasons.append("MISSING_OBSERVATION")
    if counts[0] != counts[1]:
        reasons.append("TRACK_COUNT_MISMATCH")
    if any(n not in (5, 6, 7, 8) for n in counts):
        reasons.append("N_UNSUPPORTED")
    if any(abs(p["time_a_s"] - p["time_b_s"]) > 1e-8 for p in src["windows"][0]["pairs"]):
        reasons.append("TIME_NOT_ALIGNED")
    var["windows"][0].update(reasons=reasons, status="inapplicable" if reasons else "complete_public_tracks")


def raw_view(src=None):
    config = {"primary_duration_s": 32., "epochs": [2], "thresholds": [5.]}
    [raw] = adapt_result(candidate_input() if src is None else src, CAMERA, config, SOURCE_SHA)
    assert raw["status"] != "input_invalid", raw
    return raw


def admit(view):
    return admit_candidate(view, scene_id=SID, tracking_sha256=SOURCE_SHA)


def _resign(view):
    raw = view["batch"]
    raw["input_hash"] = sha256(canonical_json({k: v for k, v in raw.items() if k != "input_hash"})).hexdigest()


@pytest.mark.parametrize("sigma", [2e-4, 5e-13])
def test_objective_v2_isotropic_edges_and_joint_cost_including_floor(sigma):
    rng = np.random.default_rng(35)
    a, b = (rng.normal(size=(10, 3)) for _ in range(2))
    for r in (a, b):
        r /= np.linalg.norm(r, axis=1)[:, None]
    mapping = (3, 2, 4, 0, 1)
    s = np.full(len(a), sigma)
    cov = np.broadcast_to(sigma**2 * np.eye(2), (len(a), 2, 2))
    v2_pairs = CovariantPairs(CovariantRays(a, tangent_basis(a), cov), CovariantRays(b, tangent_basis(b), cov), mapping)
    bp = v2_pairs.bearing_b
    e = essential_from_pose(np.eye(3), [1., 0., 0.])
    v1, v2 = objective_v1(e, PairedObservations(a, bp, s, s, tangent_basis(a), tangent_basis(bp), mapping)), objective_v2(e, v2_pairs)
    assert np.any(v2.variances < V_FLOOR) == (sigma < 1e-12)
    for left, right in ((v1.whitened**2, v2.whitened**2), (v1.J, v2.J), (v1.q, v2.q)):
        np.testing.assert_allclose(left, right, rtol=2e-14, atol=1e-15)


def test_analytic_anisotropic_cost_and_two_independent_basis_changes():
    a, b = np.array([[0., 0., 1.]]), np.array([[0., .6, .8]])
    ta = np.array([[[1., 0.], [0., 1.], [0., 0.]]])
    tb = np.array([[[1., 0.], [0., .8], [0., -.6]]])
    sa, sb = np.array([[[7., 2.], [2., 4.]]]) * 1e-6, np.array([[[3., -1.], [-1., 5.]]]) * 1e-6
    e = essential_from_pose(np.eye(3), [3., 4., 0.])

    def value(xa, sa, xb, sb):
        return objective_v2(e, CovariantPairs(CovariantRays(a, xa, sa), CovariantRays(b, xb, sb), (0,)))

    variance = 1e-6 * (7 * .64**2 + 2 * 2 * .64 * -.48 + 4 * .48**2
                       + 3 * .8**2 + 2 * -1 * .8 * -.48 + 5 * .48**2)
    v = value(ta, sa, tb, sb)
    np.testing.assert_allclose(v.residuals, [-.36], rtol=2e-14)
    np.testing.assert_allclose(v.variances, [variance], rtol=2e-14)
    assert v.J == pytest.approx(.36**2 / variance, rel=2e-14)
    qa, qb = np.array([[.6, -.8], [.8, .6]]), np.array([[.8, .6], [.6, -.8]])
    changed = value(ta @ qa, qa.T @ sa @ qa, tb @ qb, qb.T @ sb @ qb)
    assert changed.J == pytest.approx(v.J, rel=2e-14)


@pytest.mark.parametrize("cov", [None, [[1., 0.], [0., 1.]], [[[1., 0.], [0., 0.]]],
                                 [[[1., 2.], [2., 1.]]], [[[1., np.nan], [0., 1.]]], [[[1., 0.1], [0.2, 1.]]]])
def test_covariance_validation(cov):
    bearing = np.array([[0., 0., 1.]])
    with pytest.raises(ValueError):
        CovariantRays(bearing, tangent_basis(bearing), cov)


@pytest.mark.parametrize("lag,success", [(0., True), (.05, True), (.05000001, False)])
def test_admission_sync_and_preserves_public_inputs(lag, success):
    raw = raw_view(candidate_input(lag_b=lag))
    batch, receipt = admit(raw)
    assert receipt["admitted"] is success
    assert raw["solver_ready"] is False
    if batch:
        assert [e.time_a_s for e in batch.exposures] == [44., 76.]
        assert [e.time_b_s for e in batch.exposures] == [44. + lag, 76. + lag]
        assert json.loads(batch.raw_receipt_json) == raw["batch"]
        assert batch.ids_a == (0, 1, 2, 3, 4)
        assert receipt["motion"]["motion_policy"] == "diagnostic_only"
    else:
        assert receipt["reasons"] == ["TIME_NOT_ALIGNED"]


@pytest.mark.parametrize("bad", ["bad_hash", "repeat_ref", "repeat_frame", "missing_epoch", "wrong_basis",
                                  "bad_covariance", "missing_covariance", "bad_time", "wrong_track", "basis_bearing"])
def test_admission_rejects_invalid_public_raw_view(bad):
    view = raw_view()
    raw = view["batch"]
    flags = raw["quality_flags"]
    first, second = flags["original_observations_a"][0][:2]
    e = flags["selected_exposures"]
    if bad == "repeat_ref":
        second["peak"] = first["peak"]
    elif bad == "repeat_frame":
        e[1]["frame_b"] = e[0]["frame_b"]
    elif bad == "missing_epoch":
        e.pop()
    elif bad == "wrong_basis":
        flags["covariance_basis"] += "_other"
    elif bad == "bad_covariance":
        first["covariance_px2"][0][0] = 0.
    elif bad == "missing_covariance":
        raw["covariance_a_tangent"][0][0] = None
    elif bad == "bad_time":
        raw["times_a_s"][0][0] = "NaN"
    elif bad == "wrong_track":
        raw["tracklet_ids_b"][1] = raw["tracklet_ids_b"][0]
    elif bad == "basis_bearing":
        first["tangent_basis"][2][1] += .05
    else:
        raw["input_hash"] = "e" * 64
    if bad != "bad_hash":
        _resign(view)
    batch, info = admit(view)
    assert batch is None and info["reasons"] == ["INPUT_INVALID"]


def test_missing_and_unequal_and_weak_motion_are_distinct():
    src = candidate_input(n_b=6)
    assert admit(raw_view(src))[1]["reasons"] == ["TRACK_COUNT_MISMATCH"]
    tr = src["variants"][0]["tracking"]["B"]["tracks"][5]
    tr["observations"].pop()
    _restart_handoff(src)
    assert admit(raw_view(src))[1]["reasons"] == ["MISSING_OBSERVATION"]
    assert admit(raw_view(candidate_input(n_b=4)))[1]["reasons"] == ["TRACK_COUNT_MISMATCH", "N_UNSUPPORTED"]
    src = candidate_input()
    for side in ("A", "B"):
        first, *_, last = [f for f in src["frames"] if f["camera"] == side]
        last["peaks"] = deepcopy(first["peaks"])
    _restart_handoff(src)
    view = raw_view(src)
    # Allowed round-off is counted by matrix and does not mutate the source.
    cov = view["batch"]["covariance_a_tangent"][0][0]
    cov[0][1] = np.nextafter(cov[0][1], np.inf).item()
    _resign(view)
    batch, info = admit(view)
    assert batch is not None and info["motion"]["motion_over_raw_max_sigma"] == 0.
    assert info["symmetrized_covariances"] == [{"camera": "A", "track_id": 0, "frame": 0, "matrix": "geometry_covariance"}]


@pytest.mark.parametrize("offset,expected", [(1., True), (1.00000001, False)])
def test_inclusive_target_tolerance_and_no_interpolation(offset, expected):
    src = candidate_input()
    for f in src["frames"]:
        f["timestamp_s"] += offset
    for p in src["windows"][0]["pairs"]:
        for side in ("a", "b"):
            p[f"time_{side}_s"] += offset
    _restart_handoff(src)
    batch, info = admit(raw_view(src))
    assert info["admitted"] is expected
    if batch is not None:
        assert [p.time_b_s for p in batch.exposures] == [45., 77.]
    else:
        assert info["reasons"] == ["TIME_OFF_TARGET"]


def test_failed_original_exposure_pair_stays_refused():
    view = {"threshold": 5., "k": 2, "batch": None, "status": "structural_reject",
            "structural_reasons": ["NO_COMPLETE_PAIRING"]}
    batch, decision = admit(view)
    assert batch is None and decision["reasons"] == ["NO_COMPLETE_PAIRING"]


def test_v4_solver_uses_admitted_objective_and_candidate_state():
    config = json.loads((ROOT / "configs/v4_candidate_g0_v1.json").read_text())
    assert config == {"admission": admission_configuration(), "solver": solver_configuration()}
    src = candidate_input()
    rng = np.random.default_rng(98)
    # Forward rays with diverse depths; B columns are independently shuffled.
    first = rng.uniform([-0.012, -0.012, 1.2], [.012, .012, 2.], size=(5, 3))
    scene = [first + k * .0009 * rng.normal(size=(5, 3)) for k in range(5)]
    b_order = (4, 1, 3, 0, 2)
    var = src["variants"][0]
    for f in src["frames"]:
        frame = f["frame"]
        xyz = scene[frame]
        if f["camera"] == "B":
            xyz = xyz[list(b_order)] + np.array([.004, -.002, .02])
        uv = xyz @ CAMERA.intrinsics.T
        f["peaks"] = [measurement(float(p[0] / p[2]), float(p[1] / p[2]), 1. + i) for i, p in enumerate(uv)]
        for track in var["tracking"][f["camera"]]["tracks"]:
            track["observations"][frame][1] = track["track_id"]
    _restart_handoff(src)
    batch, info = admit(raw_view(src))
    assert info["admitted"], info
    prediction = solve_g0_v4(batch)
    assert prediction["method"] == METHOD and prediction["state"] == "candidate_only"
    assert prediction["diagnostics"]["mappings_ranked"] == 120
    assert prediction["diagnostics"]["refinement_attempts"] > 0
    mapping = tuple(b_order.index(i) for i in range(5))
    assert prediction["predicted_mapping"] == [[i, j] for i, j in enumerate(mapping)]
    pose = prediction["pose"]
    value = objective_v2(essential_from_pose(pose["R"], pose["t"]), batch.observations(mapping))
    assert prediction["J"] == pytest.approx(value.J, rel=2e-14, abs=1e-15)
    with pytest.raises(ValueError, match="admitted"):
        solve_g0_v4(raw_view(src))
    expired = solve_g0_v4(batch, deadline=time.monotonic())
    assert expired["state"] == "undetermined" and expired["predicted_mapping"] == []
    assert "SOLVER_TIMEOUT" in expired["reason_codes"]
