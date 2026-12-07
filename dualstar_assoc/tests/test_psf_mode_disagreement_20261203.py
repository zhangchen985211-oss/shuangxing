"""Diagnostic covariance addition preserves points and strict geometry."""

from copy import deepcopy

import numpy as np
import pytest

from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
import v4_psf_mode_disagreement_fixtures_20261203 as fixtures
from v4_psf_mode_disagreement_20261203 import augment, configuration
from v4_psf_temporal_guard_20261203 import ARMS, private_tracker
from v4_psf_temporal_metrics_20261203 import score_case


CAMERA = PublicCamera(fixtures.mechanism.K, 128, 128, .02)
INVERSE = fixtures.mechanism.INVERSE


def test_zero_disagreement_preserves_refined_location_exactly():
    public, _ = fixtures.render(fixtures.plan()[0])
    baseline = deepcopy(public['baseline_frames'])
    refined = deepcopy(public['baseline_frames'])
    result, receipts = augment(baseline, refined, INVERSE)
    assert result == refined and not any(r['delta_xy_px'] not in (None, [0., 0.])
                                         for f in receipts for r in f['peaks'])


def test_nonzero_disagreement_adds_outer_product_and_preserves_coordinates():
    public, _ = fixtures.render(fixtures.plan()[8])
    before = deepcopy(public['refined_frames'])
    baseline_before = deepcopy(public['baseline_frames'])
    result, receipts = augment(public['baseline_frames'], public['refined_frames'], INVERSE)
    assert public['refined_frames'] == before
    assert public['baseline_frames'] == baseline_before
    camera = CAMERA
    for old_frame, new_frame, out_frame, receipt in zip(public['baseline_frames'], before, result, receipts, strict=True):
        for slot, (old, new, out, row) in enumerate(zip(old_frame['peaks'], new_frame['peaks'], out_frame['peaks'], receipt['peaks'], strict=True)):
            assert row['peak'] == slot
            if not isinstance(new.get('location'), dict):
                assert out == new
                continue
            delta = np.asarray(row['delta_xy_px'])
            assert (out['location']['u'], out['location']['v']) == (new['location']['u'], new['location']['v'])
            expected = np.asarray(new['location']['covariance_px2']) + np.outer(delta, delta)
            np.testing.assert_allclose(out['location']['covariance_px2'], expected, rtol=0, atol=2e-15)
            assert np.linalg.eigvalsh(expected-new['location']['covariance_px2'])[0] >= -1e-14
            _measurement(out, camera, INVERSE)


@pytest.mark.parametrize('mutation', ['frame', 'count', 'score', 'flags', 'nonsymmetric', 'singular_camera'])
def test_incompatible_streams_and_invalid_covariance_are_rejected(mutation):
    public, _ = fixtures.render(fixtures.plan()[0])
    baseline, refined = deepcopy(public['baseline_frames']), deepcopy(public['refined_frames'])
    inverse = INVERSE.copy()
    if mutation == 'frame':
        refined[0]['frame'] += 1
    elif mutation == 'count':
        refined[0]['peaks'].pop()
    elif mutation == 'score':
        refined[0]['peaks'][0]['score'] += 1
    elif mutation == 'flags':
        refined[0]['peaks'][0]['flags']['merged'] = True
    elif mutation == 'nonsymmetric':
        refined[0]['peaks'][0]['location']['covariance_px2'][0][1] += .01
    elif mutation == 'singular_camera':
        inverse[:] = 0
    with pytest.raises(ValueError):
        augment(baseline, refined, inverse)


def test_configuration_disclaims_pair_coverage_and_does_not_change_mean():
    cfg = configuration()
    assert cfg['scale'] == 1. and cfg['coverage_guarantee'] is False
    assert cfg['cross_target_joint_covariance_claim'] is False


def test_covariance_intervention_keeps_point_scores_fixed_and_scoring_uses_refined_origins():
    public, labels = fixtures.render(fixtures.plan()[2])
    augmented, _ = augment(public['baseline_frames'], public['refined_frames'], INVERSE)
    tracker = private_tracker(ARMS[1])
    streams = {'baseline': public['baseline_frames'], 'refined': public['refined_frames'], 'augmented': augmented}
    results = {}
    for arm, frames in streams.items():
        prediction = {'source': 'refined' if arm == 'augmented' else arm,
                      'tracking': tracker.track_camera(frames, 5., tracker.TrackingConfig())}
        results[arm] = score_case(public, labels, prediction)
    assert results['augmented']['point_counts'] == results['refined']['point_counts']
    assert results['augmented']['association_counts'] != results['refined']['association_counts'] \
        or results['augmented']['pure_complete_identity_ids'] == results['refined']['pure_complete_identity_ids']
