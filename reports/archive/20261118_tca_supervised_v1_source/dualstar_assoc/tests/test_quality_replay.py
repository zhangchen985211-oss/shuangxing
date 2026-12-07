from __future__ import annotations

from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.evaluation.exact_bound_replay import RationalInterval as I
from dualstar.evaluation.quality_replay import (
    QualityThresholds, _spectral_enclosure, replay_quality,
)
from dualstar.examples import create_artificial_example


def _fraction(value):
    return F(int(value["numerator"]), int(value["denominator"]))


def _bounds(value):
    return _fraction(value["lower"]), _fraction(value["upper"])


def _example(tmp_path):
    create_artificial_example(tmp_path / "example")
    path = tmp_path / "example/public/solver_input/artificial_permuted.jsonl"
    known = json.loads((tmp_path / "example/eval/known_pose.json").read_text())
    xyzw = Rotation.from_matrix(known["R"]).as_quat()
    return path, known["predicted_mapping"], [float(xyzw[3]), *map(float, xyzw[:3])], known["t"]


def _axis_scene(tmp_path, *, sigma=1., a=(1., 0., 0.), b=(1., 0., 0.)):
    path = tmp_path / "scene.jsonl"
    rows = [{"epoch": epoch, "camera": camera, "tracklet": i,
             "bearing": list(bearing), "sigma_rad": sigma, "frame_time_s": float(epoch)}
            for epoch in range(2) for camera, bearing in (("A", a), ("B", b)) for i in range(5)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path, [[i, i] for i in range(5)]


def _independent_z(path, mapping, q, t, delta, floor):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    raw = {(row["epoch"], row["camera"], row["tracklet"]): np.array(row["bearing"], float)
           for row in rows}
    raw = {key: value / np.linalg.norm(value) for key, value in raw.items()}
    sigma = rows[0]["sigma_rad"]
    w, x, y, z = np.array(q) / np.linalg.norm(q)
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    t = np.array(t) / np.linalg.norm(t)
    axis = np.eye(3)[np.argmin(abs(t))]
    e1 = axis - t * (axis @ t)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(t, e1)
    shifted_t = t + e1*delta[3] + e2*delta[4]
    shifted_t /= np.linalg.norm(shifted_t)
    r = Rotation.from_rotvec(delta[:3]).as_matrix() @ r
    output = []
    for epoch in range(2):
        for a_id, b_id in mapping:
            a, b = raw[epoch, "A", a_id], raw[epoch, "B", b_id]
            u = r @ a
            residual = b @ np.cross(shifted_t, u)
            ga = np.cross(b, shifted_t)
            gb = np.cross(shifted_t, u)
            variance = sigma*sigma * (ga@ga + gb@gb - 2*residual*residual)
            output.append(residual / np.sqrt(max(floor, variance)))
    return np.array(output)


@pytest.mark.parametrize("floor", [1e-24, 1.])
def test_independent_jacobian_matches_centered_differences_in_both_floor_branches(tmp_path, floor):
    path, mapping, q, t = _example(tmp_path)
    result = replay_quality(path, mapping, q, t, v_floor=floor)
    jac = np.array([[(float(_bounds(value)[0]) + float(_bounds(value)[1])) / 2 for value in row]
                    for row in result["jacobian_intervals"]])
    step = 1e-6
    for column in range(5):
        delta = np.eye(5)[column] * step
        finite = (_independent_z(path, mapping, q, t, delta, floor)
                  - _independent_z(path, mapping, q, t, -delta, floor)) / (2*step)
        np.testing.assert_allclose(jac[:, column], finite, rtol=2e-5, atol=5e-6)
    assert result["quality_policy"]["status"] == "QUALITY_THRESHOLDS_UNFROZEN"
    assert not result["quality_policy"]["passed"]
    assert not any(result[key] for key in ("interval_certified", "coverage_closed", "confirmed_match", "pruning"))


def test_exact_spectral_bounds_enclose_known_singular_values_and_condition():
    rows = [[I(i+1 if i == j else 0, i+1 if i == j else 0) for j in range(5)] for i in range(5)]
    result, reason = _spectral_enclosure(rows, 192)
    assert reason is None and result["rank_five_proved"]
    assert _bounds(result["squared_singular_value_enclosure"]) == (1, 25)
    assert _bounds(result["singular_value_enclosure"]) == (1, 5)
    assert _bounds(result["condition_upper_enclosure"]) == (5, 5)


def test_numerical_proposal_is_not_assumed_exactly_orthogonal(monkeypatch):
    rows = [[I(i+1 if i == j else 0, i+1 if i == j else 0) for j in range(5)] for i in range(5)]
    basis = np.diag([.25, .5, 1., 2., 4.])
    monkeypatch.setattr(np.linalg, "eigh", lambda matrix: (np.arange(5), basis))
    result, _ = _spectral_enclosure(rows, 192)
    lo, hi = _bounds(result["squared_singular_value_enclosure"])
    assert lo <= 1 and hi >= 25
    assert _bounds(result["condition_upper_enclosure"])[1] >= 5
    assert _bounds(result["basis_gram_gershgorin"]) == (F(1,16), 16)


def test_singular_proposal_basis_is_rejected(monkeypatch):
    monkeypatch.setattr(np.linalg, "eigh", lambda matrix: (np.arange(5), np.zeros((5,5))))
    rows = [[I(int(i == j), int(i == j)) for j in range(5)] for i in range(5)]
    result, reason = _spectral_enclosure(rows, 192)
    assert result is None and reason == "spectral_proposal_basis_not_proved_invertible"


def test_optional_svd_failure_does_not_erase_rational_rank_proof(monkeypatch):
    def failed(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(np.linalg, "svd", failed)
    rows = [[I(int(i == j), int(i == j)) for j in range(5)] for i in range(5)]
    result, reason = _spectral_enclosure(rows, 192)
    assert reason is None and result["rank_five_proved"]
    assert _bounds(result["condition_upper_enclosure"]) == (1,1)
    assert result["numerical_singular_values_diagnostic"] is None
    assert result["numerical_singular_values_error"] == "LinAlgError"


def test_rank_deficient_repeated_rays_retry_and_do_not_pass_gate(tmp_path):
    path, mapping = _axis_scene(tmp_path)
    result = replay_quality(path, mapping, [1.,0.,0.,0.], [0.,1.,0.])
    assert result["status"] == "NUMERICAL_UNCERTAIN"
    assert result["precision_attempts"] == [192,384]
    assert not result["pose_spectrum"]["rank_five_proved"]
    assert not result["depth_quality"]["all_rank_two_proved"]
    assert result["depth_quality"]["maximum_condition_upper"] is None


def test_exact_floor_boundary_is_explicitly_nondifferentiable(tmp_path):
    path, mapping = _axis_scene(tmp_path, sigma=.5)
    result = replay_quality(path, mapping, [1.,0.,0.,0.], [0.,1.,0.], v_floor=.5)
    assert result["status"] == "NUMERICAL_UNCERTAIN"
    assert result["uncertainty_reason"] == "variance_floor_nondifferentiable"
    assert result["jacobian_intervals"] is None and result["pose_spectrum"] is None


def test_exact_zero_residual_gradient_and_depth_condition(tmp_path):
    path, mapping = _axis_scene(tmp_path, a=(0.,1.,0.), b=(1.,0.,0.))
    result = replay_quality(path, mapping, [1.,0.,0.,0.], [3.,-4.,0.])
    # At this coplanar pose r=0 and V=(3/5)^2+(4/5)^2=1.
    for value in result["whitened_residual_intervals"]:
        assert _bounds(value)[0] <= 0 <= _bounds(value)[1]
    assert result["depth_quality"]["all_rank_two_proved"]
    assert _fraction(result["depth_quality"]["maximum_condition_upper"]) == 1
    assert all(_bounds(row["condition_enclosure"]) == (1,1) for row in result["depth_quality"]["entries"])
    for row in result["jacobian_intervals"]:
        for value, exact in zip(row, (F(-4,5), 0, 0, -1, 0)):
            lo, hi = _bounds(value)
            assert lo <= exact <= hi


@pytest.mark.parametrize("kwargs", [
    {"min_pose_singular_value": True}, {"min_pose_singular_value": 0},
    {"min_pose_singular_value": -1}, {"max_pose_condition": .5},
    {"max_depth_condition": float("nan")}, {"max_pose_condition": float("inf")},
])
def test_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        QualityThresholds(**kwargs).validate()


def test_supplied_gate_passes_only_proven_bounds_and_does_not_confirm(tmp_path):
    path, mapping, q, t = _example(tmp_path)
    result = replay_quality(path, mapping, q, t, thresholds=QualityThresholds(1e-8,1e12,1e12))
    assert result["quality_policy"]["passed"]
    assert result["quality_policy"]["status"] == "passed"
    assert not result["confirmed_match"] and not result["calibrated_quality_gates_applied"]
    rejected = replay_quality(path, mapping, q, t, thresholds=QualityThresholds(1e100,1.,1.))
    assert rejected["quality_policy"]["status"] == "QUALITY_NOT_PROVED"
    assert rejected["precision_attempts"] == [192,384]


def test_partial_threshold_policy_stays_unfrozen(tmp_path):
    path, mapping, q, t = _example(tmp_path)
    result = replay_quality(path, mapping, q, t, thresholds=QualityThresholds(max_depth_condition=1e4))
    assert result["quality_policy"]["status"] == "QUALITY_THRESHOLDS_UNFROZEN"
    assert result["quality_policy"]["missing"] == ["min_pose_singular_value", "max_pose_condition"]


def test_input_digest_and_nonbijective_ids_are_rejected(tmp_path):
    path, mapping, q, t = _example(tmp_path)
    with pytest.raises(ValueError, match="hash"):
        replay_quality(path, mapping, q, t, expected_input_sha256="0"*64)
    mapping[-1][1] = mapping[0][1]
    with pytest.raises(ValueError, match="bijection"):
        replay_quality(path, mapping, q, t)
