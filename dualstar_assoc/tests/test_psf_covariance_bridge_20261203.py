"""Synthetic covariance-only checks; no images, labels, or run products."""

from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.stats import binomtest, chi2

from dualstar.f0 import _bearing
from dualstar.geometry.essential import tangent_basis
from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
from v4_psf_covariance_bridge_20261203 import export_pair


CAMERA = PublicCamera(np.array([[731., 23., 512.], [0., 1153., 384.], [0., 0., 1.]]), 1200, 1000, .05)
INVERSE = np.linalg.inv(CAMERA.intrinsics)
POINTS = np.array([[930.25, 80.5], [83.75, 790.125]])  # Intentionally not spatially sorted.
EPS = np.finfo(np.float64).eps


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _covariance(correlations=(.995, -.97)):
    # Independent symmetric-root construction: heterogeneous marginal scales
    # and different rotations of their axes and of both canonical directions.
    q0, q1 = _rotation(.53), _rotation(-.91)
    root0 = q0 @ np.diag([.07, .31]) @ q0.T
    root1 = q1 @ np.diag([.55, .12]) @ q1.T
    r = _rotation(.24) @ np.diag(correlations) @ _rotation(-.61).T
    cross = root0 @ r @ root1.T
    return np.block([[root0 @ root0.T, cross], [cross.T, root1 @ root1.T]])


def _block_diagonal(matrix):
    result = np.zeros((4, 4))
    result[:2, :2], result[2:, 2:] = matrix[:2, :2], matrix[2:, 2:]
    return result


def _relative_minimum(joint, exported):
    scale = max(np.linalg.eigvalsh(joint)[-1], np.linalg.eigvalsh(exported)[-1])
    return np.linalg.eigvalsh((exported - joint) / scale)[0]


def _projected_jacobian(points, inverse, locations):
    result = np.zeros((4, 4))
    for i, ((u, v), location) in enumerate(zip(points, locations)):
        b = np.asarray(location["bearing"])
        basis = np.asarray(location["tangent_basis"])
        derivative = (np.eye(3) - np.outer(b, b)) @ inverse[:, :2] / np.linalg.norm(inverse @ [u, v, 1.])
        result[2*i:2*i+2, 2*i:2*i+2] = basis.T @ derivative
    return result


@pytest.mark.parametrize("correlations", [(0., 0.), (.72, -.35), (.995, -.97),
                                          (1. - 1e-12, -(1. - 2e-12))])
def test_sharp_block_bound_retains_full_joint_covariance_and_slot_order(correlations):
    c = _covariance(correlations)
    result = export_pair(POINTS, c, INVERSE)
    b = np.asarray(result["exported_block_covariance_px2"])
    np.testing.assert_array_equal(result["joint_covariance_px2"], c)
    assert result["rho"] == pytest.approx(max(np.abs(correlations)), rel=2e-13, abs=8*EPS)
    assert result["alpha"] - 1. >= result["rho"]
    assert result["alpha"] <= np.nextafter(1. + result["rho"], np.inf)
    np.testing.assert_array_equal(b, result["alpha"] * _block_diagonal(c))
    assert _relative_minimum(c, b) >= -32*EPS
    assert result["dominance_min_eigenvalue_relative_px"] == pytest.approx(_relative_minimum(c, b), abs=4*EPS)
    if max(np.abs(correlations)) == 0:
        assert result["rho"] == 0. and result["alpha"] == 1.
        np.testing.assert_array_equal(b, c)
    else:
        # Reducing the common factor below 1+rho loses Loewner dominance.
        insufficient = (1. + max(np.abs(correlations)) - 1e-5) * _block_diagonal(c)
        assert _relative_minimum(c, insufficient) < -1e-8

    for i, location in enumerate(result["locations"]):
        assert location.keys() == {"u", "v", "bearing", "tangent_basis", "covariance_px2", "covariance_tangent_rad2"}
        assert (location["u"], location["v"]) == tuple(POINTS[i])
        block = slice(2*i, 2*i+2)
        expected_bearing, expected_basis, expected_cov = _bearing(*POINTS[i], b[block, block], INVERSE)
        np.testing.assert_array_equal(location["bearing"], expected_bearing)
        np.testing.assert_array_equal(location["tangent_basis"], expected_basis)
        np.testing.assert_allclose(location["covariance_tangent_rad2"], expected_cov, rtol=2e-14, atol=0)
        np.testing.assert_array_equal(location["covariance_px2"], b[block, block])
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("scale", [1e-180, 1e-18, 1., 1e18, 1e180])
def test_relative_psd_certificates_in_both_units(scale):
    c = scale * _covariance()
    result = export_pair(POINTS, c, INVERSE)
    g = _projected_jacobian(POINTS, INVERSE, result["locations"])
    ct = np.asarray(result["joint_covariance_tangent_rad2"])
    bt = np.asarray(result["exported_block_covariance_tangent_rad2"])
    b = np.asarray(result["exported_block_covariance_px2"])
    np.testing.assert_allclose(ct / scale, (g @ (c / scale) @ g.T), rtol=2e-13, atol=0)
    np.testing.assert_allclose(bt / scale, (g @ (b / scale) @ g.T), rtol=2e-13, atol=0)
    # Cross-slot correlation survives the full propagation, with both local J's.
    np.testing.assert_allclose(ct[:2, 2:] / scale, g[:2, :2] @ (c[:2, 2:] / scale) @ g[2:, 2:].T,
                               rtol=2e-13, atol=0)
    assert np.linalg.norm(ct[:2, 2:] / scale) > 0
    np.testing.assert_array_equal(bt[:2, 2:], np.zeros((2, 2)))
    for joint, exported, key in ((c, b, "px"), (ct, bt, "tangent")):
        assert np.array_equal(joint, joint.T) and np.array_equal(exported, exported.T)
        assert np.linalg.eigvalsh(joint / scale)[0] > 0
        assert np.linalg.eigvalsh(exported / scale)[0] > 0
        minimum = _relative_minimum(joint / scale, exported / scale)
        assert minimum >= -32*EPS
        assert result[f"dominance_min_eigenvalue_relative_{key}"] == pytest.approx(minimum, abs=4*EPS)
    for i, location in enumerate(result["locations"]):
        np.testing.assert_array_equal(location["covariance_tangent_rad2"], bt[2*i:2*i+2, 2*i:2*i+2])


def test_canonical_bound_is_equivariant_under_separate_pixel_axis_rotations():
    c = _covariance((.93, -.81))
    q = np.zeros((4, 4))
    q[:2, :2], q[2:, 2:] = _rotation(.87), _rotation(-1.13)
    rotated = q @ c @ q.T
    rotated = .5 * rotated + .5 * rotated.T
    original, changed = export_pair(POINTS, c, INVERSE), export_pair(POINTS, rotated, INVERSE)
    assert changed["rho"] == pytest.approx(original["rho"], rel=3e-14)
    np.testing.assert_allclose(changed["exported_block_covariance_px2"],
                               q @ np.asarray(original["exported_block_covariance_px2"]) @ q.T,
                               rtol=2e-13, atol=0)


@pytest.mark.parametrize("inverse,points", [
    (INVERSE, POINTS),
    (np.linalg.inv([[80., 7., 0.], [0., 100., 0.], [0., 0., 1.]]), np.array([[410., 1.], [20., 310.]])),
])
def test_local_jacobians_match_finite_differences_including_f0_axis_switch(inverse, points):
    c = _covariance()
    result = export_pair(points, c, inverse)
    g = _projected_jacobian(points, inverse, result["locations"])
    numeric = np.zeros((4, 4))
    h = 1e-3
    for i, (point, location) in enumerate(zip(points, result["locations"])):
        basis = np.asarray(location["tangent_basis"])
        for j in range(2):
            delta = np.eye(2)[j] * h
            plus = inverse @ [*(point + delta), 1.]
            minus = inverse @ [*(point - delta), 1.]
            numeric[2*i:2*i+2, 2*i+j] = basis.T @ (plus / np.linalg.norm(plus) - minus / np.linalg.norm(minus)) / (2*h)
    np.testing.assert_allclose(g, numeric, rtol=3e-8, atol=2e-13)
    np.testing.assert_allclose(result["joint_covariance_tangent_rad2"], numeric @ c @ numeric.T,
                               rtol=8e-8, atol=1e-19)
    if inverse is not INVERSE:
        assert abs(result["locations"][0]["bearing"][0]) > .9


def test_strict_v4_measurement_accepts_export_and_preserves_provenance():
    c = _covariance()
    result = export_pair(POINTS, c, INVERSE)
    for i, location in enumerate(result["locations"]):
        peak = {"location": {**deepcopy(location), "residual_rms_adu": .23 + i*.1}, "score": 9.,
                "flags": dict.fromkeys(("edge", "saturated", "merged"), False)}
        before = deepcopy(peak)
        b, cov, sigma, error, provenance = _measurement(peak, CAMERA, INVERSE)
        assert peak == before
        for key, value in peak["location"].items():
            assert provenance[key] == value
        assert provenance["score"] == peak["score"] and provenance["flags"] == peak["flags"]
        assert error <= 4*EPS
        np.testing.assert_allclose(b, location["bearing"], rtol=0, atol=4*EPS)
        rotate = tangent_basis(b).T @ np.asarray(location["tangent_basis"])
        np.testing.assert_allclose(cov, rotate @ np.asarray(location["covariance_tangent_rad2"]) @ rotate.T,
                                   rtol=3e-14, atol=0)
        assert sigma**2 == pytest.approx(np.linalg.eigvalsh(cov)[-1], rel=3e-14)
        provenance["covariance_px2"][0][0] += 1.
        assert peak == before
        # Substituting the uninflated marginal breaks pixel/tangent provenance.
        bad = deepcopy(peak)
        bad["location"]["covariance_px2"] = c[2*i:2*i+2, 2*i:2*i+2].tolist()
        with pytest.raises(ValueError, match="pixel propagation"):
            _measurement(bad, CAMERA, INVERSE)
        with pytest.raises(KeyError, match="residual_rms_adu"):
            _measurement({**peak, "location": location}, CAMERA, INVERSE)


def test_high_correlation_gaussian_joint_coverage_is_conservative():
    c = _covariance((.995, -.99))
    result = export_pair(POINTS, c, INVERSE)
    b = np.asarray(result["exported_block_covariance_px2"])
    rng = np.random.default_rng(20261203)
    errors = rng.standard_normal((4096, 4)) @ np.linalg.cholesky(c).T
    q_joint = np.sum(errors * np.linalg.solve(c, errors.T).T, axis=1)
    q_exported = np.sum(errors * np.linalg.solve(b, errors.T).T, axis=1)
    q_naive = np.sum(errors * np.linalg.solve(_block_diagonal(c), errors.T).T, axis=1)
    assert np.all(q_exported <= q_joint + 64*EPS*np.maximum(1., q_joint))
    threshold = chi2.ppf(.95, df=4)
    count_joint = int(np.count_nonzero(q_joint <= threshold))
    count_exported = int(np.count_nonzero(q_exported <= threshold))
    count_naive = int(np.count_nonzero(q_naive <= threshold))
    assert abs(count_joint/len(errors) - .95) < 4*np.sqrt(.95*.05/len(errors))
    assert count_exported >= count_joint
    assert binomtest(count_exported, len(errors)).proportion_ci(confidence_level=.99).low > .95
    # Dropping the off-diagonal blocks alone does not provide the same coverage.
    assert binomtest(count_naive, len(errors)).proportion_ci(confidence_level=.99).high < .95
    g = _projected_jacobian(POINTS, INVERSE, result["locations"])
    tangent_errors = errors @ g.T
    q_tangent = np.sum(tangent_errors * np.linalg.solve(
        np.asarray(result["exported_block_covariance_tangent_rad2"]), tangent_errors.T).T, axis=1)
    np.testing.assert_allclose(q_tangent, q_exported, rtol=2e-13, atol=2e-13)


def test_read_only_inputs_are_unchanged_and_outputs_do_not_alias_them():
    arrays = [POINTS.copy(), _covariance(), INVERSE.copy()]
    before = [a.copy() for a in arrays]
    for a in arrays:
        a.flags.writeable = False
    result = export_pair(*arrays)
    result["locations"][0]["covariance_px2"][0][0] = -100.
    result["joint_covariance_px2"][0][0] = -200.
    result["locations"][0]["bearing"][0] = -300.
    assert result["exported_block_covariance_px2"][0][0] > 0
    for a, expected in zip(arrays, before):
        np.testing.assert_array_equal(a, expected)
        assert not a.flags.writeable
    # Lists, integer pixels, and an ordinary nested-list camera are valid too.
    export_pair(POINTS.astype(int).tolist(), before[1].tolist(), INVERSE.tolist())


@pytest.mark.parametrize("argument,bad", [
    (0, [[1., 2.]]), (0, np.zeros((2, 3))), (0, [1., 2., 3., 4.]),
    (0, [[1., np.nan], [2., 3.]]), (0, [[1., np.inf], [2., 3.]]),
    (0, [[True, False], [False, True]]), (0, [["1", "2"], ["3", "4"]]),
    (0, np.ones((2, 2), dtype=complex)), (0, [[1., 2.], [3.]]), (0, None),
    (1, np.eye(2)), (1, np.zeros((4, 4))), (1, np.diag([1., 1., 1., -1.])),
    (1, np.diag([1., 1., 1., 0.])), (1, np.ones((4, 4))),
    (1, np.full((4, 4), np.nan)), (1, np.full((4, 4), np.inf)),
    (1, np.eye(4) + np.diag([.1, .1, .1], 1)),
    (1, np.block([[np.eye(2), np.eye(2)], [np.eye(2), np.eye(2)]])),
    (2, np.eye(2)), (2, np.zeros((3, 3))), (2, np.diag([1., 1., 0.])),
    (2, np.diag([1., 1., -1.])), (2, np.full((3, 3), np.nan)), (2, np.full((3, 3), np.inf)),
])
def test_invalid_inputs_raise_explicitly_without_modifying_inputs(argument, bad):
    arguments = [POINTS.copy(), _covariance(), INVERSE.copy()]
    arguments[argument] = deepcopy(bad)
    before = deepcopy(arguments)
    with pytest.raises(ValueError):
        export_pair(*arguments)
    for actual, expected in zip(arguments, before):
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif actual is not None:
            assert repr(actual) == repr(expected)
