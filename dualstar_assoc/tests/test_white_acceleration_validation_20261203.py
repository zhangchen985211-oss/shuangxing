"""Regressions for paired tracker validation and predeclared scoring gates."""

import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import run_v4_white_acceleration_validation_20261203 as trial
import v4_white_acceleration_validation_worker_20261203 as worker


GATE = {'minimum_net_exact_gain': 1, 'maximum_exact_losses': 0, 'minimum_net_tp_gain': 1,
        'maximum_fp_increase': 0, 'maximum_new_failures': 0, 'commit_wall_limit_s': 60.}


def row(sid, tp, fp, fn, exact, *, state='candidate', seconds=20.):
    return {'opaque_id': sid, 'n': 6, 'baseline_km': .3, 'terminal': state,
            'admitted': state == 'candidate', 'commit_wall_s': seconds, 'worker_peak_rss_kib': 1000,
            'score': {'scene_exact': exact, 'edges': {'TP': tp, 'FP': fp, 'FN': fn},
                      'losses': {'front_end': 0, 'admission': fn, 'association_misses': 0, 'extra_edges': fp}}}


def pair():
    return {'UA': [row('S0001', 0, 0, 6, False, state='refused')],
            'WA': [row('S0001', 6, 0, 0, True)]}


def test_jobs_retain_shared_doublefit_and_only_vary_process_model():
    control, variant = worker.job_config('UA'), worker.job_config('WA')
    assert control['frontend_doublefit']['frames_each_camera'] == list(range(22, 39))
    assert {k: v for k, v in variant.items() if k not in ('arm', 'tracking_process_model')} == {
        k: v for k, v in control.items() if k != 'arm'}
    assert variant['tracking_process_model']['spectral_density_rad2_s3'] == 1.8e-9


def test_refusals_stay_in_recall_denominator():
    rows = pair()
    for arm in rows:
        rows[arm].append(row('S0002', 0, 0, 6, False, state='refused'))
    table, compare = trial.reduce_rows(rows, GATE)
    assert table['WA']['families'] == 2
    assert table['WA']['edges']['recall'] == .5
    assert compare['gained'] == ['S0001'] and compare['decision'].startswith('PASS_')


def test_new_exact_scene_does_not_override_added_false_positives():
    rows = pair()
    rows['UA'].append(row('S0002', 4, 0, 2, False))
    rows['WA'].append(row('S0002', 4, 1, 2, False))
    _, compare = trial.reduce_rows(rows, GATE)
    assert 'false_positive_increase' in compare['stop_reasons']
    assert compare['decision'] == 'NO_PROMOTION_FROM_THIS_VALIDATION'


def test_missing_timing_is_reported_and_blocks_positive_decision():
    rows = pair()
    rows['WA'][0]['commit_wall_s'] = None
    table, compare = trial.reduce_rows(rows, GATE)
    assert table['WA']['resources']['commit_wall_s']['median'] is None
    assert compare['timing_exceptions']['WA'] == ['S0001']
    assert 'incomplete_or_out_of_budget_timing' in compare['stop_reasons']
    json.dumps({'table': table, 'paired': compare}, allow_nan=False)


def test_exact_gain_cannot_hide_loss_of_a_control_exact_scene():
    rows = pair()
    rows['UA'].append(row('S0002', 6, 0, 0, True))
    rows['WA'].append(row('S0002', 4, 2, 2, False))
    _, compare = trial.reduce_rows(rows, GATE)
    assert compare['lost'] == ['S0002']
    assert 'previously_exact_scene_lost' in compare['stop_reasons']


def test_new_solver_timeout_is_retained_in_failure_gate():
    rows = pair()
    rows['UA'].append(row('S0002', 0, 0, 6, False))
    rows['WA'].append(row('S0002', 0, 0, 6, False, state='solver_timeout'))
    _, compare = trial.reduce_rows(rows, GATE)
    assert compare['new_failures'] == ['S0002']
    assert 'new_runtime_or_numeric_failure' in compare['stop_reasons']


def public_result(track):
    return {'arrays': {'digest': 'fixed'}, 'frontend_refit': {'baseline': 'fixed'},
            'tracking': {'frames': [{'peaks': []}], 'windows': [], 'variants': [track]},
            'admission': {'admitted': False}, 'prediction': None}


def receipts(left, right):
    return {'UA': {'S0001': ({'status': 'refused'}, left)},
            'WA': {'S0001': ({'status': 'refused'}, right)}}


def test_pairing_permits_tracker_change_but_rejects_changed_measurements():
    left, right = public_result('old_tracks'), public_result('new_tracks')
    anchors = trial.shared_receipts(receipts(left, right), ['S0001'])
    assert anchors['S0001'] is not None
    right['tracking']['frames'][0]['peaks'].append('invented')
    with pytest.raises(ValueError, match='Paired input'):
        trial.shared_receipts(receipts(left, right), ['S0001'])


def test_same_tracks_cannot_change_admission():
    left = public_result('same_tracks')
    right = copy.deepcopy(left)
    right['admission']['admitted'] = True
    with pytest.raises(ValueError, match='Identical tracks changed admission'):
        trial.shared_receipts(receipts(left, right), ['S0001'])
