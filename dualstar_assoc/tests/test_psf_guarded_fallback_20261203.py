"""Mechanism regressions for evidence-preserving fallback selection."""

from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_guarded_fallback_20261203 as guard
from v4_joint_psf_fixtures_20261203 import plan, render
from v4_joint_psf_predict_20261203 import ARMS, predict_image


def accepted_pair(path='frozen_fallback_no_seed_pair'):
    return {'accepted': True, 'reason': None, 'fit_path': path,
            'final_detection_count': 2, 'final_points_px': [[17., 18.], [20., 18.]],
            'points_px': [[17., 18.], [20., 18.]],
            'joint_center_covariance_px2': np.eye(4).tolist()}


def test_already_accepted_joint_fit_is_preserved_exactly_without_refitting():
    original = accepted_pair('new_two_seed_joint_fit')
    saved = deepcopy(original)
    with patch.object(guard, 'predict_pair', side_effect=AssertionError('Must not refit an accepted joint result')):
        result = guard.select_result(None, original, None, 2.)
    assert result.pop('selection') == 'preserve_accepted_joint_fit'
    assert result == original == saved
    result['final_points_px'][0][0] = -100.
    assert original == saved


def test_failed_audit_cannot_restore_a_two_point_claim():
    original = accepted_pair('frozen_fallback_after_joint_rejection')
    original['joint_rejection_reason'] = 'model_residual'
    saved = deepcopy(original)
    with patch.object(guard, 'predict_pair', side_effect=AssertionError('Original quality rejection must be binding')) as fit:
        result = guard.select_result(np.zeros((37, 37), dtype=np.uint16), original, 3., 2.)
    assert fit.call_count == 0
    assert not result['accepted'] and result['final_detection_count'] == 0 and result['final_points_px'] == []
    assert result['fallback_validation']['reason'] == 'model_residual'
    assert result['discarded_fallback_points_px'] == saved['final_points_px'] and original == saved


def test_unchecked_fallback_is_audited_once_and_rejection_is_binding():
    with patch.object(guard, 'predict_pair', return_value={'accepted': False, 'reason': 'model_residual'}) as fit:
        result = guard.select_result(None, accepted_pair(), 3., 2.)
    assert fit.call_count == 1
    assert not result['accepted'] and result['final_detection_count'] == 0


def test_missing_rejection_reason_does_not_allow_a_new_audit_attempt():
    with patch.object(guard, 'predict_pair', side_effect=AssertionError('Malformed state must not refit')):
        with pytest.raises(ValueError, match='unaudited fallback'):
            guard.select_result(None, accepted_pair('frozen_fallback_after_joint_rejection'), 3., 2.)


def test_audit_publishes_new_centers_and_full_scaled_covariance():
    original = accepted_pair()
    covariance = np.eye(4)
    covariance[0, 2] = covariance[2, 0] = .2
    fitted = {'accepted': True, 'reason': None, 'points_px': [[17.1, 18.], [19.9, 18.]],
              'joint_center_covariance_px2': covariance.tolist()}
    with patch.object(guard, 'predict_pair', return_value=fitted):
        result = guard.select_result(None, original, 3., 2.)
    assert result['points_px'] == fitted['points_px'] != original['points_px']
    np.testing.assert_allclose(result['calibrated_joint_center_covariance_px2'], 2 * covariance)
    assert result['final_detection_count'] == 2 and result['selection'] == 'publish_validated_fallback_pair'


@pytest.mark.parametrize('count', (0, 1, 3))
def test_nonpair_output_keeps_its_full_count(count):
    original = {'accepted': False, 'reason': 'not_two_localizations', 'final_detection_count': count,
                'final_points_px': [[float(i), 0.] for i in range(count)], 'fit_path': 'frozen_fallback_no_seed_pair'}
    with patch.object(guard, 'predict_pair', side_effect=AssertionError('No pair audit expected')):
        result = guard.select_result(None, original, None, 1.)
    assert result.pop('selection') == 'preserve_nonpair_output'
    assert result == original


def test_reuses_pixel_fitter_to_validate_an_actual_single_peak_split():
    image, truth = render(plan('smoke')[0])
    baseline = predict_image(image, {a: 1. for a in ARMS})['natural']['arms']['shared_shape']
    assert baseline['accepted'] and baseline['fit_path'] == 'frozen_fallback_no_seed_pair'
    result = guard.select_result(image, baseline, 3.3, 1.)
    assert result['accepted']
    expected = np.asarray(truth['points_px'])
    actual = np.asarray(result['points_px'])
    assert min(np.max(np.linalg.norm(actual - expected[list(order)], axis=1)) for order in ((0, 1), (1, 0))) < .15


def test_extra_seeds_on_single_source_do_not_escape_a_failed_audit():
    image, _ = render(plan('smoke')[4])
    result = guard.select_result(image, accepted_pair(), 3.3, 1.)
    assert not result['accepted'] and result['final_detection_count'] == 0


def test_inconsistent_output_and_invalid_scale_fail_explicitly():
    original = accepted_pair()
    with pytest.raises(ValueError):
        guard.select_result(None, original, None, float('nan'))
    original['final_points_px'] = [[17., 18.]]
    with pytest.raises(ValueError):
        guard.select_result(None, original, None, 1.)
