"""Do not confuse partial correct detections, source counts or model support."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from run_v4_psf_preserve_study_20261203 import classify_points


def test_two_real_points_in_three_source_image_remain_two_tp_and_one_fn():
    row = {'final_points_px': [[0., 0.], [2., 0.]], 'measurement_support': 'unverified_legacy_measurements_retained'}
    counted = classify_points(row, [[0., 0.], [2., 0.], [4., 0.]])
    assert {k: counted[k] for k in ('TP', 'FP', 'FN')} == {'TP': 2, 'FP': 0, 'FN': 1}
    assert counted['correct_partial'] and not counted['fully_localized'] and not counted['count_complete']


def test_unverified_output_is_scored_and_can_be_false_positive():
    row = {'final_points_px': [[9., 0.]], 'accepted': False,
           'measurement_support': 'joint_model_rejected; legacy_measurements_retained'}
    counted = classify_points(row, [[0., 0.]])
    assert {k: counted[k] for k in ('TP', 'FP', 'FN')} == {'TP': 0, 'FP': 1, 'FN': 1}
    assert counted['count_complete'] and not counted['fully_localized']


def test_equal_source_count_does_not_imply_correct_localization():
    counted = classify_points({'final_points_px': [[0., 0.], [10., 0.]]}, [[0., 0.], [2., 0.]])
    assert counted['count_complete'] and not counted['fully_localized']
    assert counted['TP'] == counted['FP'] == counted['FN'] == 1


def test_refused_empty_output_does_not_reduce_target_denominator():
    counted = classify_points({'final_points_px': []}, [[0., 0.], [2., 0.]])
    assert counted['TP'] == counted['FP'] == 0 and counted['FN'] == 2
