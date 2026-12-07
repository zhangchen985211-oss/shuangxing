"""Numerical derivatives, image recovery and joint-uncertainty checks."""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import ndtr


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_joint_psf_model_20261203 as model


@pytest.mark.parametrize('mode,p', [
    ('single', [.3, -.1, 1.2, .95, 1.05, .12, 101.]),
    ('fixed_width', [-1.3, .2, 1.8, 1.4, -.3, .8, 101.]),
    ('shared_shape', [-1.3, .2, 1.8, 1.4, -.3, .8, 1.04, .86, .18, 101.]),
])
def test_analytic_jacobian_against_central_differences(mode, p):
    p = np.asarray(p)
    h = 1e-6
    _, analytic = model.model_and_jacobian(p, mode)
    numeric = np.column_stack([(model.model_and_jacobian(p + d, mode)[0]
                                - model.model_and_jacobian(p - d, mode)[0]) / (2*h)
                               for d in np.eye(len(p))*h])
    np.testing.assert_allclose(analytic, numeric, rtol=2e-6, atol=2e-6)


def circular_image(points, sigma, seed):
    v, u = np.mgrid[:37, :37]
    expected = np.ones((37, 37))
    for x, y, flux in points:
        expected += flux * ((ndtr((u+.5-x)/sigma) - ndtr((u-.5-x)/sigma))
                            * (ndtr((v+.5-y)/sigma) - ndtr((v-.5-y)/sigma)))
    rng = np.random.default_rng(seed)
    return np.clip(np.rint(100 + rng.poisson(expected) + rng.normal(0, 3, expected.shape)),
                   0, 65535).astype(np.uint16)


def test_shared_shape_recovers_shifted_width_and_retains_center_cross_covariance():
    raw = circular_image([(16.5, 18., 18000), (19.5, 18., 12000)], 1.05, 66101)
    result = model.predict_pair(raw, [[17, 18], [20, 18]], 3.3, 'shared_shape')
    assert result['accepted'], result
    estimated = sorted(result['points_px'])
    np.testing.assert_allclose(estimated, [[16.5, 18.], [19.5, 18.]], atol=.15)
    covariance = np.asarray(result['joint_center_covariance_px2'])
    assert covariance.shape == (4, 4) and np.linalg.eigvalsh(covariance)[0] > 0
    assert np.max(np.abs(covariance[:2, 2:])) > 1e-9
    assert abs(result['shape_parameters'][0] - 1.05) < .08


@pytest.mark.parametrize('mode', model.SHAPES)
def test_spurious_second_seed_on_single_image_is_rejected(mode):
    raw = circular_image([(18., 18., 27000)], 1.05, 66102)
    result = model.predict_pair(raw, [[18, 18], [21, 18]], 3.3, mode)
    assert not result['accepted']


def test_invalid_inputs_and_crop_boundary_are_explicit():
    raw = np.zeros((37, 37), dtype=np.uint16)
    with pytest.raises(ValueError):
        model.predict_pair(raw, [[18, 18]], 3.3, 'shared_shape')
    with pytest.raises(ValueError):
        model.predict_pair(raw, [[18, 18], [21, 18]], 0., 'shared_shape')
    assert model.predict_pair(raw, [[1, 1], [3, 1]], 3.3, 'shared_shape')['reason'] == 'crop_boundary'


def test_seed_order_does_not_change_unordered_solution():
    raw = circular_image([(16.5, 18., 18000), (19.5, 18., 12000)], .9, 66103)
    a = model.predict_pair(raw, [[17, 18], [20, 18]], 3.3, 'shared_shape')
    b = model.predict_pair(raw, [[20, 18], [17, 18]], 3.3, 'shared_shape')
    assert a['accepted'] == b['accepted'] is True
    np.testing.assert_allclose(sorted(a['points_px']), sorted(b['points_px']), atol=1e-6)
