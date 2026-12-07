from __future__ import annotations

from math import comb

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.schema import TrackletBatch
from dualstar.search.b1 import (
    _polynomial_coefficients,
    _power_to_bernstein,
    b1_cost_lower,
    bisect_bernstein,
    combined_cost_lower,
    residual_bernstein,
)
from dualstar.search.pose_charts import PoseCell, root_cells, split_cell


def _batch(seed: int, k=3, n=5):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, k, n, 3))
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    times = np.broadcast_to(np.arange(k, dtype=float)[:, None], (k, n)).copy()
    return TrackletBatch(
        "b1-test", np.arange(k), times, times.copy(), np.arange(n), np.arange(n) + 100,
        a, b, np.ones((k, n), bool), np.ones((k, n), bool),
        np.full((k, n), 1e-3), np.full((k, n), 1e-3), "b1-test-input",
    )


def _direct(batch, cell, x, floor):
    # Independent of solver quaternion, skew, decode and tangent-basis routines.
    q = np.ones(4)
    q[np.arange(4) != cell.rotation_chart] = x[:3]
    t = np.zeros(3)
    t[cell.translation_axis] = cell.translation_sign
    t[np.arange(3) != cell.translation_axis] = x[3:]
    dq, dt = q @ q, t @ t
    R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t /= np.sqrt(dt)
    ra = batch.bearing_a @ R.T
    ea = np.cross(t, ra)
    # E.T b = R.T (b cross t), in row-vector storage.
    etb = np.cross(batch.bearing_b, t) @ R
    r = np.einsum("kic,kjc->kij", ea, batch.bearing_b)
    ga = etb[:, None] - r[..., None] * batch.bearing_a[:, :, None]
    gb = ea[:, :, None] - r[..., None] * batch.bearing_b[:, None]
    variance = batch.sigma_a_rad[:, :, None]**2 * np.sum(ga**2, axis=-1)
    variance += batch.sigma_b_rad[:, None, :]**2 * np.sum(gb**2, axis=-1)
    return r, dq * np.sqrt(dt) * r, r**2 / np.maximum(variance, floor)


def _evaluate(coefficients, s, *, bernstein):
    value = coefficients
    for index in range(4, -1, -1):
        degree = (2, 2, 2, 1, 1)[index]
        if bernstein:
            weights = [comb(degree, power) * s[index]**power * (1.-s[index])**(degree-power)
                       for power in range(degree + 1)]
        else:
            weights = [s[index]**power for power in range(degree + 1)]
        value = np.tensordot(value, weights, axes=(-1, 0))
    return value


@pytest.mark.parametrize("chart", range(24))
def test_analytic_polynomial_and_bernstein_match_independent_geometry(chart):
    rng = np.random.default_rng(2100 + chart)
    batch = _batch(chart + 80)
    root = root_cells()[chart]
    center, h = rng.uniform(-.5, .5, 5), rng.uniform(.01, .4, 5)
    cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                    center-h, center+h)
    power = _polynomial_coefficients(batch, cell)
    bernstein = residual_bernstein(batch, cell)
    assert bernstein.shape == (3, 5, 5, 3, 3, 3, 2, 2)
    for sample in range(12):
        s = np.zeros(5) if sample == 0 else np.ones(5) if sample == 1 else rng.random(5)
        _, expected, _ = _direct(batch, cell, cell.lower + cell.widths*s, 1e-24)
        np.testing.assert_allclose(_evaluate(power, s, bernstein=False), expected, atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(_evaluate(bernstein, s, bernstein=True), expected, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("dimension", range(5))
def test_de_casteljau_matches_direct_child_reconstruction_and_polynomial_values(dimension):
    rng = np.random.default_rng(1190 + dimension)
    batch = _batch(40 + dimension, k=2)
    root = root_cells()[dimension*4]
    # Make the requested dimension uniquely longest.
    h = np.full(5, .2)
    h[dimension] = .6
    cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign, -h, h)
    parent = residual_bernstein(batch, cell)
    children = split_cell(cell)
    assert children is not None
    patches = bisect_bernstein(parent, dimension)
    assert not np.shares_memory(parent, patches[0])
    for child_index, (child, patch) in enumerate(zip(children, patches)):
        np.testing.assert_allclose(patch, residual_bernstein(batch, child), atol=1e-13, rtol=1e-12)
        for _ in range(20):
            s = rng.random(5)
            parent_s = s.copy()
            parent_s[dimension] = .5*(s[dimension] + child_index)
            np.testing.assert_allclose(_evaluate(patch, s, bernstein=True),
                                       _evaluate(parent, parent_s, bernstein=True), atol=1e-13, rtol=1e-12)
        assert np.all(patch.min(axis=(-5,-4,-3,-2,-1)) >= parent.min(axis=(-5,-4,-3,-2,-1))-1e-14)
        assert np.all(patch.max(axis=(-5,-4,-3,-2,-1)) <= parent.max(axis=(-5,-4,-3,-2,-1))+1e-14)


def test_tensor_power_conversion_matches_independent_polynomial_for_mixed_terms():
    rng = np.random.default_rng(12)
    power = rng.normal(size=(2, 3, 3, 3, 2, 2))
    bernstein = _power_to_bernstein(power)
    for _ in range(100):
        s = rng.random(5)
        np.testing.assert_allclose(_evaluate(bernstein, s, bernstein=True),
                                   _evaluate(power, s, bernstein=False), atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("chart", range(24))
@pytest.mark.parametrize("floor", [1e-24, 1e4])
def test_b1_and_combined_envelopes_are_below_independent_sample_costs(chart, floor):
    rng = np.random.default_rng(3800 + chart)
    batch = _batch(600 + chart, k=1 + chart % 3)
    root = root_cells()[chart]
    for halfwidth in (1., .25, 2.**-12, 0.):
        center = np.zeros(5) if halfwidth == 1. else rng.uniform(-.5, .5, 5)
        cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                        center-halfwidth, center+halfwidth)
        bound = combined_cost_lower(batch, cell, v_floor=floor)
        np.testing.assert_allclose(b1_cost_lower(batch, cell, v_floor=floor).edge_lower, bound.b1.edge_lower)
        assert np.all(bound.edge_lower >= bound.b0.edge_lower)
        assert np.all(bound.edge_lower >= bound.b1.edge_lower)
        assert not bound.interval_certified and not bound.b1.interval_certified
        for sample in range(10):
            x = cell.center if sample == 0 else rng.uniform(cell.lower, cell.upper)
            residual, polynomial, cost = _direct(batch, cell, x, floor)
            assert np.all(polynomial >= bound.b1.polynomial_min-1e-13)
            assert np.all(polynomial <= bound.b1.polynomial_max+1e-13)
            assert np.all(bound.b1.residual_abs_lower <= np.abs(residual)+1e-13)
            assert np.all(bound.observation_lower <= cost+1e-8*np.maximum(1.,cost))
        if halfwidth == 0.:
            np.testing.assert_allclose(bound.observation_lower, cost, atol=2e-9, rtol=1e-12)


def test_b1_has_nonzero_bounds_in_cells_where_b0_is_zero():
    batch = _batch(900, k=2)
    improved = 0
    for root in root_cells():
        cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                        np.full(5,-.25), np.full(5,.25))
        bound = combined_cost_lower(batch, cell)
        assert not np.any(bound.b0.edge_lower)
        improved += np.count_nonzero(bound.b1.edge_lower)
    assert improved > 0


def test_b1_input_validation_and_de_casteljau_shape_checks():
    batch, root = _batch(10), root_cells()[0]
    with pytest.raises(ValueError):
        b1_cost_lower(batch, root, v_floor=0.)
    with pytest.raises(ValueError):
        bisect_bernstein(np.zeros((3,3,3,2,2)), 5)
    with pytest.raises(ValueError):
        bisect_bernstein(np.full((3,3,3,2,2),np.nan), 0)
    with pytest.raises(ValueError):
        residual_bernstein(TrackletBatch(**{**batch.__dict__, "sigma_a_rad": -batch.sigma_a_rad}), root)
