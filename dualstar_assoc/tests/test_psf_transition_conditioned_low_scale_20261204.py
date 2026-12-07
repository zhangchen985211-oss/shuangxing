"""Tests for the preregistered lower-scale tradeoff fixture and rule."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_transition_conditioned_low_scale_fixtures_20261204 as fixtures
from v4_psf_transition_conditioned_low_scale_20261204 import (
    SCALES, augment, configuration,
)
import run_v4_psf_transition_conditioned_low_scale_tradeoff_20261204 as runner
from verify_v4_psf_transition_conditioned_low_scale_tradeoff_20261204 import (
    calibration_stats as independent_calibration_stats,
)


def test_low_scale_cohort_is_fresh_complete_and_group_balanced():
    cases = fixtures.plan()
    assert len(cases) == 128
    assert len({case['id'] for case in cases}) == 128
    assert len({case['seed'] for case in cases}) == 128
    assert cases[0]['id'] == 'G0001' and cases[-1]['id'] == 'G0128'
    assert Counter(case['group'] for case in cases) == Counter(
        {group: 8 for group in fixtures.mechanism.GROUPS})
    previous = set()
    for namespace in (2026120371, 2026120383, 2026120491,
                      2026120492, 2026120493):
        previous.update(namespace * 1_000_000 + index for index in range(128))
    assert previous.isdisjoint(case['seed'] for case in cases)


def test_low_scale_configuration_is_fixed_and_render_is_label_separate():
    assert SCALES == [0.05, 0.10, 0.20, 0.25]
    assert configuration()['scales'] == SCALES
    case = fixtures.plan()[16]
    public, labels = fixtures.render(case)
    assert public['id'] == 'G0017'
    assert set(public) == {'id', 'group', 'selected_frames', 'baseline_frames',
                           'refined_frames', 'measurement_sources'}
    assert labels['origins']


def test_low_scale_outer_products_preserve_linear_scaling():
    case = next(row for row in fixtures.plan()
                if row['group'] == 'supported_to_fallback')
    public, _ = fixtures.render(case)
    outputs = {}
    receipts = {}
    for scale in SCALES:
        outputs[scale], receipts[scale] = augment(
            public['baseline_frames'], public['refined_frames'],
            public['measurement_sources'], fixtures.mechanism.INVERSE,
            scale=scale)
    addition_by_scale = {
        scale: np.asarray(receipts[scale][7]['peaks'][0]['added_covariance_px2'])
        for scale in SCALES
    }
    for scale in SCALES[1:]:
        np.testing.assert_allclose(addition_by_scale[scale],
                                   addition_by_scale[SCALES[0]] * (scale / SCALES[0]),
                                   rtol=0, atol=1e-13)
        assert outputs[scale][7]['peaks'][0]['location']['u'] == \
            outputs[SCALES[0]][7]['peaks'][0]['location']['u']
    for scale in (-0.01, float('nan'), True, 1.01):
        with pytest.raises(ValueError):
            augment(public['baseline_frames'], public['refined_frames'],
                    public['measurement_sources'], fixtures.mechanism.INVERSE,
                    scale=scale)


def test_calibration_population_and_independent_recount_agree_on_one_case():
    case = next(row for row in fixtures.plan()
                if row['group'] == 'supported_to_fallback')
    public, labels = fixtures.render(case)
    predictions = {case['id']: {}}
    for arm, scale in runner.SCALE_ARMS.items():
        frames, receipts = augment(
            public['baseline_frames'], public['refined_frames'],
            public['measurement_sources'], fixtures.mechanism.INVERSE,
            scale=scale)
        predictions[case['id']][arm] = {
            'tracking_frames': frames,
            'covariance_intervention': receipts,
        }
    runner_result = runner.calibration_stats(
        [public], {case['id']: labels}, predictions, 'transition_scale_005')
    independent_result = independent_calibration_stats(
        [public], {case['id']: labels}, predictions, 'transition_scale_005')
    assert runner_result == independent_result
    assert runner_result['measurements'] > 0
    assert runner_result['mean_mahalanobis2'] > 0
    assert 0 <= runner_result['coverage_68_27'] <= 1
