"""Real pixel refinements, slot preservation and strict legacy handoff checks."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys
import time

import numpy as np
import pytest
from scipy.special import ndtr


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_multitarget_adapter_20261203 as adapter
from v4_psf_fit_receipt_20261203 import predict_pair as observed_fit
from v4_joint_psf_model_20261203 import predict_pair as frozen_fit
from dualstar.f0 import _bearing
from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement


K = np.array([[1450., 0., 63.5], [0., 1450., 63.5], [0., 0., 1.]])
CAMERA = PublicCamera(K, 128, 128, .02)
INVERSE_K = np.linalg.inv(K)


def peak(u, v, seed=None, covariance=None):
    covariance = np.eye(2) * .01 if covariance is None else covariance
    b, basis, tangent = _bearing(u, v, covariance, INVERSE_K)
    return {'status': 'ok', 'score': 50., 'noise_adu': 3.3,
            'seed_u': int(round(u if seed is None else seed[0])),
            'seed_v': int(round(v if seed is None else seed[1])),
            'flags': {'edge': False, 'saturated': False, 'merged': False},
            'location': {'u': float(u), 'v': float(v), 'bearing': b.tolist(),
                         'tangent_basis': basis.tolist(), 'covariance_px2': covariance.tolist(),
                         'covariance_tangent_rad2': tangent.tolist(), 'residual_rms_adu': 5.}}


def render(points, seed=81901):
    y, x = np.mgrid[:128, :128]
    expectation = np.ones((128, 128))
    for i, (u, v) in enumerate(points):
        flux = 18000. if i == 0 else 12000.
        expectation += flux * ((ndtr((x+.5-u)/.9)-ndtr((x-.5-u)/.9))
                                * (ndtr((y+.5-v)/.9)-ndtr((y-.5-v)/.9)))
    rng = np.random.default_rng(seed)
    return np.clip(np.rint(100 + rng.poisson(expectation) + rng.normal(0., 3., expectation.shape)),
                   0, 65535).astype(np.uint16)


def six_targets():
    truth = [(43., 45.), (45., 45.), (15., 16.), (108., 23.), (22., 104.), (107., 106.)]
    peaks = [peak(43.3, 45., (42, 45)), peak(44.7, 45., (46, 45))]
    peaks += [peak(*p) for p in truth[2:]]
    return render(truth), peaks, truth


def test_observer_does_not_change_frozen_fit_or_quality_decision():
    image, _, _ = six_targets()
    expected = frozen_fit(image, [[42, 45], [46, 45]], 3.3, 'shared_shape')
    actual = observed_fit(image, [[42, 45], [46, 45]], 3.3, 'shared_shape')
    assert actual['accepted']
    assert {k: v for k, v in actual.items() if k not in ('residual_rms_adu', 'residual_provenance')} == expected
    assert actual['residual_rms_adu'] > 0 and np.isfinite(actual['residual_rms_adu'])


def test_six_target_image_refines_only_pair_without_deleting_other_observations():
    image, original, truth = six_targets()
    saved = deepcopy(original)
    updated, receipts = adapter.refine_frame(image, original, INVERSE_K, 3.5)
    assert original == saved and len(updated) == len(original) == 6
    accepted = [r for r in receipts if r['accepted']]
    assert len(accepted) == 1 and accepted[0]['peak_indices'] == [0, 1]
    assert updated[2:] == saved[2:]
    for i in (0, 1):
        assert np.linalg.norm([updated[i]['location']['u']-truth[i][0], updated[i]['location']['v']-truth[i][1]]) < .15
        assert {k: v for k, v in updated[i].items() if k != 'location'} == {k: v for k, v in original[i].items() if k != 'location'}
        _measurement(updated[i], CAMERA, INVERSE_K)


def test_distinct_public_seeds_recover_duplicate_fitted_centers():
    image = render([(43., 45.), (46., 45.)])
    peaks = [peak(43., 45., (43, 45)), peak(43.03, 45., (46, 45))]
    result, receipts = adapter.refine_frame(image, peaks, INVERSE_K, 3.5)
    assert receipts[0]['accepted'] and receipts[0]['fit_input_kind'] == 'original_seeds'
    separation = np.linalg.norm(np.array([result[0]['location']['u'], result[0]['location']['v']])
                                - np.array([result[1]['location']['u'], result[1]['location']['v']]))
    assert 2.8 < separation < 3.2


def test_three_peak_connected_region_is_not_reduced_to_a_pair():
    peaks = [peak(43., 45.), peak(45., 45.), peak(47., 45.)]
    with patch.object(adapter, 'predict_pair', side_effect=AssertionError('Cannot choose a pair from three')):
        updated, receipts = adapter.refine_frame(np.zeros((128, 128), np.uint16), peaks, INVERSE_K, 3.5)
    assert updated == peaks and receipts[0]['reason'] == 'region_not_exactly_two'


def test_ineligible_third_peak_is_part_of_the_region_graph():
    peaks = [peak(43., 45.), peak(45., 45.), peak(47., 45.)]
    peaks[2]['status'] = 'fit_not_converged'; peaks[2]['location'] = None
    with patch.object(adapter, 'predict_pair', side_effect=AssertionError('Third seed must not be ignored')):
        updated, _ = adapter.refine_frame(np.zeros((128, 128), np.uint16), peaks, INVERSE_K, 3.5)
    assert updated == peaks


def test_quality_rejection_keeps_every_peak_and_does_not_claim_support():
    _, peaks, _ = six_targets()
    with patch.object(adapter, 'predict_pair', return_value={'accepted': False, 'reason': 'model_residual'}):
        updated, receipts = adapter.refine_frame(np.zeros((128, 128), np.uint16), peaks, INVERSE_K, 3.5)
    assert updated == peaks
    assert all(not r['accepted'] for r in receipts)


def test_component_permutation_preserves_original_slots_and_covariance_order():
    peaks = [peak(15., 16.), peak(43., 45., (42, 45)), peak(108., 23.), peak(22., 104.), peak(45., 45., (46, 45))]
    covariance = np.diag([.001, .002, .003, .004])
    fit = {'accepted': True, 'reason': None, 'points_px': [[45., 45.], [43., 45.]],
           'joint_center_covariance_px2': covariance.tolist(), 'residual_rms_adu': 2.,
           'residual_provenance': 'test_selected_solution'}
    with patch.object(adapter, 'predict_pair', return_value=fit):
        updated, receipts = adapter.refine_frame(np.zeros((128, 128), np.uint16), peaks, INVERSE_K, 2.)
    accepted = next(r for r in receipts if r['accepted'])
    assert accepted['peak_indices'] == [1, 4] and accepted['component_assignment'] == [1, 0]
    assert updated[1]['location']['u'] == 43. and updated[4]['location']['u'] == 45.
    np.testing.assert_allclose(accepted['covariance_bridge']['joint_covariance_px2'],
                               2 * covariance[np.ix_([2, 3, 0, 1], [2, 3, 0, 1])])


def test_border_rejection_and_deadline_are_explicit_without_input_mutation():
    peaks = [peak(1., 1.), peak(3., 1.)]
    saved = deepcopy(peaks)
    updated, receipts = adapter.refine_frame(np.zeros((128, 128), np.uint16), peaks, INVERSE_K, 3.5)
    assert updated == saved and receipts[0]['reason'] == 'crop_boundary'
    with pytest.raises(TimeoutError):
        adapter.refine_frame(np.zeros((128, 128), np.uint16), peaks, INVERSE_K, 3.5,
                             deadline=time.monotonic()-1.)
    assert peaks == saved


def test_split_components_without_noise_fields_use_original_parent_receipts():
    image, peaks, _ = six_targets()
    original = deepcopy(peaks)
    for i in (0, 1):
        peaks[i].pop('noise_adu'); peaks[i].pop('seed_u'); peaks[i].pop('seed_v')
        peaks[i]['doublefit_parent'] = 0
    updated, receipts = adapter.refine_frame(image, peaks, INVERSE_K, 3.5, original_peaks=original)
    pair = next(r for r in receipts if r['peak_indices'] == [0, 1])
    assert pair['noise_source'] == 'original_public_peak_noise'
    assert len(updated) == len(peaks)
