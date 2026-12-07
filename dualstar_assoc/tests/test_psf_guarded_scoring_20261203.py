"""Count false points and refused regions independently of pair acceptance."""

from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from run_v4_psf_guarded_study_20261203 import point_counts, paired
from v4_psf_guarded_fixtures_20261203 import plan, render
from v4_psf_guarded_worker_20261203 import predict_image, forbidden_input_path
import v4_joint_psf_predict_20261203 as frozen


def test_maximum_cardinality_count_avoids_greedy_duplicate_assignment():
    assert point_counts([[.2, 0.], [0., 0.]], [[0., 0.], [.4, 0.]]) == {'TP': 2, 'FP': 0, 'FN': 0}


def test_multiple_outputs_near_single_source_are_not_collapsed():
    assert point_counts([[0., 0.], [.1, 0.], [.2, 0.]], [[0., 0.]]) == {'TP': 1, 'FP': 2, 'FN': 0}


def test_refused_region_retains_all_true_sources_in_fn_denominator():
    assert point_counts([], [[0., 0.], [3., 0.]]) == {'TP': 0, 'FP': 0, 'FN': 2}
    assert point_counts([[0., 0.]], []) == {'TP': 0, 'FP': 1, 'FN': 0}


def test_label_paths_are_refused_after_canonicalization_including_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert forbidden_input_path('labels/x.json')
    assert forbidden_input_path(tmp_path / 'labels/x.json')
    assert forbidden_input_path('public/../labels/x.json')
    assert not forbidden_input_path('public/validation.npz')


def test_paired_gains_and_losses_are_reported_separately():
    old = {'primary_rows': [{'case_id': 'a', 'resolved': True}, {'case_id': 'b', 'resolved': False}]}
    new = {'primary_rows': [{'case_id': 'a', 'resolved': False}, {'case_id': 'b', 'resolved': True}]}
    assert paired(old, new) == {'gained': ['b'], 'lost': ['a']}
    with pytest.raises(ValueError):
        paired(old, {'primary_rows': list(reversed(new['primary_rows']))})


def test_control_predictions_match_the_frozen_pipeline_on_fresh_smoke_image():
    image, _ = render(plan('smoke')[0])
    scales = {arm: 1. for arm in frozen.ARMS}
    expected = frozen.predict_image(image, scales)
    current = predict_image(image, scales)
    for mode in frozen.MODES:
        assert current[mode]['arms']['legacy_fallback'] == expected[mode]['arms']['shared_shape']
        assert current[mode]['arms']['frozen_two_psf'] == expected[mode]['arms']['frozen_two_psf']
        control = current[mode]['arms']['legacy_fallback']
        if control['accepted'] and control['fit_path'] == 'new_two_seed_joint_fit':
            new = dict(current[mode]['arms']['guarded_fallback'])
            assert new.pop('selection') == 'preserve_accepted_joint_fit'
            assert new == control
