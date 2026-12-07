"""Unit checks for the transition-conditioned covariance intervention."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_transition_conditioned_scale_fixtures_20261204 as fixtures
from v4_psf_transition_conditioned_scale_20261204 import (
    augment, configuration, transition_mask,
)


CAMERA = PublicCamera(fixtures.mechanism.K, 128, 128, .02)
INVERSE = fixtures.mechanism.INVERSE


def _case(group):
    return next(case for case in fixtures.plan() if case['group'] == group)


def test_transition_mask_only_marks_supported_side_of_status_changes():
    for group in ('unchanged_normal', 'all_supported', 'crossing', 'transient_clutter'):
        public, _ = fixtures.render(_case(group))
        assert transition_mask(public['refined_frames'], public['measurement_sources']) == [False] * 17

    public, _ = fixtures.render(_case('supported_to_fallback'))
    assert transition_mask(public['refined_frames'], public['measurement_sources']) == [False] * 7 + [True] + [False] * 9
    public, _ = fixtures.render(_case('fallback_to_supported'))
    assert transition_mask(public['refined_frames'], public['measurement_sources']) == [False] * 8 + [True] + [False] * 8
    public, _ = fixtures.render(_case('supported_fallback_supported'))
    assert transition_mask(public['refined_frames'], public['measurement_sources']) == [False] * 5 + [True] + [False] * 5 + [True] + [False] * 5

    public, _ = fixtures.render(_case('alternating_support'))
    assert transition_mask(public['refined_frames'], public['measurement_sources']) == [i % 2 == 0 for i in range(17)]


def test_transition_augmentation_changes_only_selected_covariances_and_inputs_survive():
    public, _ = fixtures.render(_case('supported_to_fallback'))
    baseline = deepcopy(public['baseline_frames'])
    refined = deepcopy(public['refined_frames'])
    before_baseline, before_refined = deepcopy(baseline), deepcopy(refined)
    output, receipts = augment(baseline, refined, public['measurement_sources'], INVERSE, scale=1.)
    assert baseline == before_baseline and refined == before_refined
    assert [row['transition_applied'] for row in receipts] == [False] * 7 + [True] + [False] * 9
    for frame_index, (source, result) in enumerate(zip(refined, output, strict=True)):
        if frame_index != 7:
            assert result == source
        for peak in result['peaks']:
            _measurement(peak, CAMERA, INVERSE)

    changed = 0
    for source, result, receipt in zip(refined, output, receipts, strict=True):
        for old, new, row in zip(source['peaks'], result['peaks'], receipt['peaks'], strict=True):
            assert row['peak'] == len([x for x in receipt['peaks'][:row['peak']]])
            if row['transition_applied'] and isinstance(old.get('location'), dict):
                changed += int(old['location']['covariance_px2'] != new['location']['covariance_px2'])
            elif not row['transition_applied']:
                assert new == old
    assert changed > 0


def test_zero_disagreement_and_configuration_are_explicitly_safe():
    public, _ = fixtures.render(_case('alternating_support'))
    baseline = deepcopy(public['refined_frames'])
    refined = deepcopy(public['refined_frames'])
    output, receipts = augment(baseline, refined, public['measurement_sources'], INVERSE, scale=1.)
    assert output == refined
    assert all(row['added_covariance_px2'] in (None, [[0.0, 0.0], [0.0, 0.0]])
               for frame in receipts for row in frame['peaks'])
    cfg = configuration()
    assert cfg['apply_to'] == 'supported_side_of_observed_transition'
    assert cfg['fallback_side'] == cfg['stable_segments'] == 'no_augmentation'
    assert cfg['coverage_guarantee'] is False
    assert cfg['cross_target_joint_covariance_claim'] is False
    assert cfg['scales'] == [.25, .5, 1.]


def test_scaled_outer_product_is_proportional_and_rejects_invalid_scales():
    public, _ = fixtures.render(_case('supported_to_fallback'))
    low, low_receipts = augment(public['baseline_frames'], public['refined_frames'],
                                public['measurement_sources'], INVERSE, scale=.25)
    high, high_receipts = augment(public['baseline_frames'], public['refined_frames'],
                                  public['measurement_sources'], INVERSE, scale=1.)
    low_add = np.asarray(low_receipts[7]['peaks'][0]['added_covariance_px2'])
    high_add = np.asarray(high_receipts[7]['peaks'][0]['added_covariance_px2'])
    np.testing.assert_allclose(low_add, high_add * .25, rtol=0, atol=1e-14)
    assert low[7]['peaks'][0]['location']['u'] == high[7]['peaks'][0]['location']['u']
    assert configuration()['scales'] == [.25, .5, 1.]
    for scale in (-.1, float('nan'), True, 1.1):
        with pytest.raises(ValueError, match='scale must be'):
            augment(public['baseline_frames'], public['refined_frames'],
                    public['measurement_sources'], INVERSE, scale=scale)


@pytest.mark.parametrize('mutation', ['wrong_frame', 'non_boolean', 'wrong_length', 'location_presence'])
def test_invalid_public_transition_inputs_are_rejected(mutation):
    public, _ = fixtures.render(_case('all_supported'))
    baseline, refined = deepcopy(public['baseline_frames']), deepcopy(public['refined_frames'])
    sources = deepcopy(public['measurement_sources'])
    if mutation == 'wrong_frame':
        sources[0]['frame'] += 1
    elif mutation == 'non_boolean':
        sources[0]['pair_fit_supported'] = 1
    elif mutation == 'wrong_length':
        sources.pop()
    else:
        refined[0]['peaks'][0]['location'] = None
    with pytest.raises(ValueError):
        augment(baseline, refined, sources, INVERSE, scale=1.)
