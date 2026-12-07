"""Preserve observations, covariance and proposal provenance across failures."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_preserve_measurements_20261203 as policy
import v4_psf_preserve_worker_20261203 as worker
import v4_joint_psf_predict_20261203 as frozen
import v4_joint_psf_fixtures_20261203 as original_fixtures
import v4_psf_guarded_fixtures_20261203 as guarded_fixtures
from v4_psf_preserve_fixtures_20261203 import plan, render


def pair(path='frozen_fallback_no_seed_pair'):
    return {'accepted': True, 'reason': None, 'fit_path': path,
            'final_detection_count': 2, 'final_points_px': [[17., 18.], [20., 18.]],
            'points_px': [[17., 18.], [20., 18.]], 'joint_center_covariance_px2': np.eye(4).tolist(),
            'calibrated_joint_center_covariance_px2': (2*np.eye(4)).tolist()}


def single():
    return {'accepted': False, 'reason': 'not_two_localizations', 'fit_path': 'frozen_fallback_no_seed_pair',
            'final_detection_count': 1, 'final_points_px': [[18., 18.]]}


def test_accepted_joint_result_preserves_every_prior_field_without_refitting():
    original = pair('new_two_seed_joint_fit')
    saved = deepcopy(original)
    with patch.object(policy, 'predict_pair', side_effect=AssertionError('No new fit expected')):
        result = policy.select_result(None, original, None, 2.)
    assert {k: v for k, v in result.items() if k not in ('selection', 'measurement_support')} == saved
    result['points_px'][0][0] = -1
    assert original == saved


def test_rejected_model_preserves_original_coordinates_covariance_and_rejection_evidence():
    original = pair('frozen_fallback_after_joint_rejection')
    original['joint_rejection_reason'] = 'model_residual'
    with patch.object(policy, 'predict_pair', side_effect=AssertionError('No bypass fit allowed')):
        result = policy.select_result(None, original, None, 2.)
    assert all(result[k] == v for k, v in original.items())
    assert result['measurement_support'] != 'accepted_joint_model'


def test_failed_fallback_audit_keeps_all_original_measurements():
    original, refusal = pair(), {'accepted': False, 'reason': 'loss_improvement'}
    with patch.object(policy, 'predict_pair', return_value=refusal) as fit:
        result = policy.select_result(None, original, 3., 2.)
    assert fit.call_count == 1
    assert all(result[k] == v for k, v in original.items())
    assert result['refinement_rejection'] == refusal
    assert result['final_detection_count'] == 2


def test_supported_fit_updates_positions_without_changing_count_and_keeps_joint_covariance():
    covariance = np.eye(4)
    covariance[0, 2] = covariance[2, 0] = .25
    fitted = {'accepted': True, 'reason': None, 'points_px': [[17.1, 18.], [19.9, 18.]],
              'joint_center_covariance_px2': covariance.tolist()}
    with patch.object(policy, 'predict_pair', return_value=fitted):
        result = policy.select_result(None, pair(), 3., 2.)
    assert result['final_detection_count'] == 2 and result['final_points_px'] == fitted['points_px']
    np.testing.assert_allclose(result['calibrated_joint_center_covariance_px2'], 2 * covariance)


@pytest.mark.parametrize('count', (0, 1, 3))
def test_nonpair_outputs_are_not_dropped_or_hidden(count):
    original = {'accepted': False, 'fit_path': 'frozen_fallback_no_seed_pair',
                'final_detection_count': count, 'final_points_px': [[float(i), 0.] for i in range(count)]}
    with patch.object(policy, 'predict_pair', side_effect=AssertionError('Not a pair')):
        result = policy.select_result(None, original, None, 2.)
    assert all(result[k] == v for k, v in original.items())


def mocked_prior(natural, extra):
    return {mode: {'arms': {'frozen_two_psf': deepcopy(p), 'shared_shape': deepcopy(p)}}
            for mode, p in (('natural', natural), ('second_proposal_stress', extra))}


def test_unsupported_extra_proposal_returns_natural_measurements():
    extra = pair('frozen_fallback_after_joint_rejection')
    extra['joint_rejection_reason'] = 'loss_improvement'
    with patch.object(worker.frozen, 'predict_image', return_value=mocked_prior(single(), extra)):
        output = worker.predict_image(np.zeros((37, 37), dtype=np.uint16), {'shared_shape': 2.})
    natural = output['natural']['arms']['preserve_measurements_policy']
    result = output['second_proposal_stress']['arms']['preserve_measurements_policy']
    assert result['final_points_px'] == natural['final_points_px'] == [[18., 18.]]
    assert result['final_detection_count'] == 1


def test_supported_natural_result_is_not_replaced_by_an_extra_proposal():
    natural, extra = pair('new_two_seed_joint_fit'), pair('new_two_seed_joint_fit')
    extra['points_px'] = extra['final_points_px'] = [[15., 18.], [18., 18.]]
    with patch.object(worker.frozen, 'predict_image', return_value=mocked_prior(natural, extra)):
        output = worker.predict_image(np.zeros((37, 37), dtype=np.uint16), {'shared_shape': 2.})
    assert output['second_proposal_stress']['arms']['preserve_measurements_policy']['points_px'] == natural['points_px']


def test_extra_points_require_a_newly_supported_joint_fit():
    extra = pair('new_two_seed_joint_fit')
    with patch.object(worker.frozen, 'predict_image', return_value=mocked_prior(single(), extra)):
        output = worker.predict_image(np.zeros((37, 37), dtype=np.uint16), {'shared_shape': 2.})
    result = output['second_proposal_stress']['arms']['preserve_measurements_policy']
    assert result['final_detection_count'] == 2
    assert result['selection'] == 'accept_image_supported_extra_proposal'


def test_malformed_rejection_state_and_invalid_scales_fail_explicitly():
    with pytest.raises(ValueError):
        policy.select_result(None, pair('frozen_fallback_after_joint_rejection'), 3., 2.)
    with pytest.raises(ValueError):
        policy.select_result(None, pair(), 3., float('nan'))


def test_new_fixture_streams_do_not_modify_or_overlap_old_plans():
    original = original_fixtures.plan('validation')
    old_seeds = {c['seed'] for s in ('calibration', 'validation', 'smoke') for c in original_fixtures.plan(s)}
    old_seeds |= {c['seed'] for s in ('validation', 'smoke') for c in guarded_fixtures.plan(s)}
    cases = plan('validation') + plan('smoke')
    assert len(cases) == len({c['seed'] for c in cases}) == 496
    assert not old_seeds & {c['seed'] for c in cases}
    assert original_fixtures.plan('validation') == original
    assert cases[0]['points_px'] != original[0]['points_px']
    a, _ = render(plan('smoke')[0]); b, _ = render(plan('smoke')[0])
    assert a.dtype == np.uint16 and a.shape == (37, 37) and np.array_equal(a, b)


def test_control_arm_stays_identical_to_frozen_predictor_on_new_smoke_image():
    image, _ = render(plan('smoke')[0])
    scales = {a: 1. for a in frozen.ARMS}
    expected = frozen.predict_image(image, scales)
    actual = worker.predict_image(image, scales)
    for mode in worker.MODES:
        assert actual[mode]['arms']['legacy_refinement_policy'] == expected[mode]['arms']['shared_shape']


def test_label_path_filter_handles_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert worker.forbidden('labels/x.json')
    assert worker.forbidden('public/../labels/x.json')
    assert not worker.forbidden('public/validation.npz')
