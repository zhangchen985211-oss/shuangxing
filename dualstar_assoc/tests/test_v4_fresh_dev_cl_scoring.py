"""Synthetic acceptance checks for the frozen C/L scoring entry points."""

from copy import deepcopy
from dataclasses import replace
import json
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dualstar.evaluation.v4_candidate_metrics import truth_camera
import run_v4_fresh_dev_cl_scoring_20261124 as scorer
from test_v4_fresh_dev_arms import synthetic_tracking
from test_v4_tracklets import CAMERA
from v4_candidate_artifacts import digest, load, write


CELLS = ((6, .3), (6, 3.), (8, .3), (8, 3.))


def _locked_public_batch(tmp_path, monkeypatch, *, all_middle_missing=False):
    """Create only synthetic public receipts and forbid every label reader."""
    runner = scorer.runner
    for name, path in {
        'ROOT': tmp_path,
        'RUN': tmp_path / 'predictions',
        'REG': tmp_path / 'registration.json',
        'DATA': tmp_path / 'synthetic_data',
        'PUBLIC': tmp_path / 'synthetic_public',
    }.items():
        monkeypatch.setattr(runner, name, path)
    runner.RUN.mkdir()
    sources = {'synthetic_source.py': 'a' * 64}
    monkeypatch.setattr(runner, '_source_hashes', lambda: sources)
    monkeypatch.setattr(runner, '_verify', Mock())
    monkeypatch.setattr(runner, '_run', Mock(side_effect=AssertionError('Solver launched')))
    monkeypatch.setattr(scorer, '_camera', lambda _: CAMERA)
    for name in ('_read_generation', '_read_truth', '_truth', 'read_public_sequence'):
        monkeypatch.setattr(scorer, name, Mock(side_effect=AssertionError('Label/public data reader reached')))

    scenes = [
        {'opaque_id': f'S{offset + index:04d}', 'n': n, 'index': index,
         'baseline_km': .3 if index < 8 else 3.}
        for n, offset in ((6, 0), (8, 16)) for index in range(16)
    ]
    order = [
        {'opaque_id': scene['opaque_id'],
         'arm_order': ['C', 'L'] if scene['index'] % 2 == 0 else ['L', 'C']}
        for scene in scenes
    ]
    reg = {'roster': [scene['opaque_id'] for scene in scenes], 'scenes': scenes,
           'arms': {arm: {} for arm in ('C', 'L')}, 'jobs': {arm: {} for arm in ('C', 'L')},
           'source_sha256': sources, 'scoring': scorer.cl.configuration(), 'execution_order': order}
    write(runner.REG, reg)
    execution = [
        {'ordinal': ordinal, 'opaque_id': sid, 'arm': arm}
        for ordinal, (sid, arm) in enumerate(
            ((item['opaque_id'], arm) for item in order for arm in item['arm_order']), 1)
    ]
    execution_path = runner.RUN / runner.EXECUTION_LOG
    execution_path.write_text(''.join(json.dumps(row) + '\n' for row in execution), encoding='utf-8')

    batch, original = synthetic_tracking()
    rejected = {scene['opaque_id'] for scene in scenes if scene['index'] % 8 == 4}

    def admit(track, camera, config):
        assert camera is CAMERA and config == reg['jobs']['C']
        if track['opaque_id'] in rejected:
            return None, {'admitted': False}
        return replace(batch, scene_id=track['opaque_id']), {'admitted': True}

    monkeypatch.setattr(scorer, 'admitted', admit)
    artifacts = {arm: {} for arm in ('C', 'L')}
    shared_tracking = {}
    for scene in scenes:
        sid = scene['opaque_id']
        track = deepcopy(original)
        track['opaque_id'] = sid
        missing_sides = {1: ('A',), 2: ('B',), 3: ('A', 'B')}.get(scene['index'] % 8, ())
        if all_middle_missing:
            missing_sides = ('A', 'B')
        for side in missing_sides:
            track['variants'][0]['tracking'][side]['tracks'][0]['observations'].pop(1)
        shared_tracking[sid] = scorer.cl.tracking_digest(track)
        for arm in ('C', 'L'):
            folder = runner.RUN / arm / sid
            (folder / 'payload').mkdir(parents=True)
            accepted = sid not in rejected
            pairs = [list(pair) for pair in zip(batch.ids_a, batch.ids_b)]
            prediction = {
                'state': 'candidate_only', 'confirmation_policy': 'candidate_only',
                'predicted_mapping': pairs[:-1] if arm == 'C' else pairs,
                'diagnostics': {'loo_state': 'COMPLETE' if arm == 'L' else None},
                'elapsed_s': .01,
            } if accepted else None
            result = {'arm': arm, 'tracking': track,
                      'admission': {'admitted': accepted, 'complete_track_counts': [6, 6],
                                    'reasons': [] if accepted else ['SYNTHETIC_REJECTION']},
                      'prediction': prediction, 'phase_s': {'solver': .01}}
            terminal = {'opaque_id': sid, 'arm': arm, 'status': 'candidate' if accepted else 'refused',
                        'process_wall_s': .02, 'verified_commit_wall_s': .015}
            write(folder / 'terminal.json', terminal)
            write(folder / 'payload/result.json', result)
            write(folder / 'verified_commit.json', {'result_sha256': digest(folder / 'payload/result.json'),
                                                   'disposition': terminal['status']})
            (folder / 'worker.log').write_text('Synthetic public receipt\n', encoding='utf-8')
            artifacts[arm][sid] = {
                name: digest(folder / name)
                for name in ('terminal.json', 'worker.log', 'payload/result.json', 'verified_commit.json')
            }
    lock = scorer.cl.prediction_lock(registration_sha256=digest(runner.REG), roster=reg['roster'],
                                     scene_artifacts=artifacts, shared_tracking_sha256=shared_tracking)
    lock['execution_order_sha256'] = digest(execution_path)
    write(runner.RUN / runner.LOCK, lock)
    return reg


def _synthetic_labels(monkeypatch, reg):
    """Supply in-memory labels for the six-track public fixture and design N."""
    files = {f'private_truth/{sid}/{side}_truth.npz': 'b' * 64
             for sid in reg['roster'] for side in ('A', 'B')}

    def generation(_reg, _authorization, *, record_contacts):
        scorer._contact('000_generation_qa.json', {'purpose': 'synthetic_generation_qa'},
                        record_contacts=record_contacts)
        return {'payload_files': files}, 'c' * 64

    def truth(sid, n, sequence, payload_files):
        assert sid in reg['roster'] and sequence.camera is CAMERA and payload_files == files
        positions = np.empty((61, n, 2))
        positions[:, :, 0] = 12. + np.arange(n)
        positions[:, :, 1] = 18. + np.arange(61)[:, None] * .1
        fields = {'target_id': np.arange(101, 101 + n), 'time_s': np.arange(61) * 2.,
                  'visible_geometry': np.ones((61, n), dtype=bool), 'uv_px': positions,
                  'expected_e_on_sensor': np.full((61, n), 30.),
                  'nearest_visible_px': np.full((61, n), 10.)}
        return {side: truth_camera(fields) for side in ('A', 'B')}

    monkeypatch.setattr(scorer, '_read_generation', Mock(side_effect=generation))
    monkeypatch.setattr(scorer, '_read_truth', Mock(side_effect=truth))
    monkeypatch.setattr(scorer, 'read_public_sequence', Mock(return_value=SimpleNamespace(camera=CAMERA)))


@pytest.mark.parametrize('entry', ('prepare', 'evaluate_score', 'evaluate_verify'))
@pytest.mark.parametrize('defect', ('missing_L_registration', 'missing_L_lock', 'missing_L_receipts',
                                   'missing_terminal', 'missing_prediction_lock'))
def test_public_entry_rejects_incomplete_predictions_before_any_label_reader(tmp_path, monkeypatch, entry, defect):
    reg = _locked_public_batch(tmp_path, monkeypatch)
    runner = scorer.runner
    error, message = FileNotFoundError, 'terminal.json'
    if defect == 'missing_L_registration':
        reg['arms'].pop('L')
        reg['jobs'].pop('L')
        runner.REG.write_text(json.dumps(reg), encoding='utf-8')
        error, message = ValueError, 'C/L'
    elif defect == 'missing_L_lock':
        lock_path = runner.RUN / runner.LOCK
        lock = load(lock_path)
        lock['scene_artifacts'].pop('L')
        lock_path.write_text(json.dumps(lock), encoding='utf-8')
        error, message = ValueError, 'C/L-complete'
    elif defect == 'missing_L_receipts':
        shutil.rmtree(runner.RUN / 'L')
    elif defect == 'missing_terminal':
        (runner.RUN / 'L' / reg['roster'][-1] / 'terminal.json').unlink()
    else:
        (runner.RUN / runner.LOCK).unlink()
        message = runner.LOCK
    with pytest.raises(error, match=message):
        if entry == 'prepare':
            scorer.prepare()
        else:
            scorer.evaluate(record_contacts=entry == 'evaluate_score')
    for name in ('_read_generation', '_read_truth', '_truth', 'read_public_sequence'):
        getattr(scorer, name).assert_not_called()
    runner._verify.assert_not_called()
    runner._run.assert_not_called()
    assert not (runner.RUN / 'score_authorization.json').exists()
    assert not (runner.RUN / 'label_access').exists()
    assert not (runner.RUN / scorer.ELIGIBILITY).exists()


def test_prepare_locks_common_public_eligibility_for_all_32_families(tmp_path, monkeypatch):
    reg = _locked_public_batch(tmp_path, monkeypatch)
    expected = {
        scene['opaque_id']: {
            1: 'missing_middle_observations', 2: 'missing_middle_observations',
            3: 'missing_middle_observations', 4: 'two_epoch_admission_failed',
        }.get(scene['index'] % 8, 'complete')
        for scene in reg['scenes']
    }
    prediction_hash = digest(scorer.runner.RUN / scorer.runner.LOCK)
    actual_reg, receipts, eligibility, execution = scorer.prepare()
    assert actual_reg == reg and set(receipts) == set(reg['roster'])
    assert all(set(terminals) == set(results) == {'C', 'L'} for terminals, results in receipts.values())
    assert eligibility['arms'] == ['C', 'L'] and eligibility['roster'] == reg['roster']
    assert eligibility['eligibility'] == expected
    assert eligibility['counts'] == {'complete': 16, 'missing_middle_observations': 12,
                                     'two_epoch_admission_failed': 4}
    assert eligibility['conditional_roster'] == [sid for sid in reg['roster'] if expected[sid] == 'complete']
    assert eligibility['prediction_lock_sha256'] == prediction_hash
    assert eligibility['registration_sha256'] == digest(scorer.runner.REG)
    assert eligibility['execution_order_sha256'] == digest(scorer.runner.RUN / scorer.runner.EXECUTION_LOG)
    assert len(execution) == 64
    assert load(scorer.runner.RUN / scorer.ELIGIBILITY) == eligibility
    assert scorer.prepare(create=False) == (actual_reg, receipts, eligibility, execution)
    assert digest(scorer.runner.RUN / scorer.runner.LOCK) == prediction_hash
    for name in ('_read_generation', '_read_truth', '_truth', 'read_public_sequence'):
        getattr(scorer, name).assert_not_called()


def test_evaluate_verify_requires_the_existing_public_eligibility_lock(tmp_path, monkeypatch):
    _locked_public_batch(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='缺少已锁定的共同三历元公开资格'):
        scorer.evaluate(record_contacts=False)
    scorer._read_generation.assert_not_called()
    scorer._read_truth.assert_not_called()
    scorer._truth.assert_not_called()
    assert not (scorer.runner.RUN / scorer.ELIGIBILITY).exists()


def test_evaluate_preserves_full_and_common_denominators_and_four_cell_summaries(tmp_path, monkeypatch):
    reg = _locked_public_batch(tmp_path, monkeypatch)
    _synthetic_labels(monkeypatch, reg)
    result = scorer.evaluate(record_contacts=True)
    common = [scene['opaque_id'] for scene in reg['scenes'] if scene['index'] % 8 in (0, 5, 6, 7)]
    for arm in ('C', 'L'):
        assert [row['opaque_id'] for row in result['rows'][arm]] == reg['roster']
        assert [row['opaque_id'] for row in result['conditional_rows'][arm]] == common
        primary = result['primary'][arm]
        conditional = result['conditional_three_epoch'][arm]
        assert primary['families'] == 32 and conditional['families'] == 16
        assert primary['terminal_counts'] == {'candidate': 28, 'refused': 4}
        assert primary['admitted_n_counts'] == {'6': 28, 'not_admitted_or_unavailable': 4}
        assert primary['scene_exact'] == (0 if arm == 'C' else 14)
        assert primary['scene_exact_rate'] == (0 if arm == 'C' else 14 / 32)
        assert conditional['scene_exact'] == (0 if arm == 'C' else 8)
        assert conditional['scene_exact_rate'] == (0 if arm == 'C' else 8 / 16)
        assert primary['edges']['TP'] == (140 if arm == 'C' else 168)
        assert primary['edges']['FP'] == 0 and primary['edges']['FN'] == (84 if arm == 'C' else 56)
        assert conditional['edges']['TP'] == (80 if arm == 'C' else 96)
        assert conditional['edges']['FP'] == 0 and conditional['edges']['FN'] == (32 if arm == 'C' else 16)
        assert set(primary['cells']) == set(conditional['cells']) == {
            'n6_baseline_0.3km', 'n6_baseline_3km', 'n8_baseline_0.3km', 'n8_baseline_3km'}
        for n, baseline in CELLS:
            name = f'n{n}_baseline_{baseline:g}km'
            cell, subset = primary['cells'][name], conditional['cells'][name]
            assert cell['families'] == 8 and subset['families'] == 4
            assert cell['scene_exact'] == (7 if arm == 'L' and n == 6 else 0)
            assert subset['scene_exact'] == (4 if arm == 'L' and n == 6 else 0)
            assert (cell['TP'], cell['FP'], cell['FN']) == (
                35 if arm == 'C' else 42, 0, n * 8 - (35 if arm == 'C' else 42))
            assert (subset['TP'], subset['FP'], subset['FN']) == (
                20 if arm == 'C' else 24, 0, n * 4 - (20 if arm == 'C' else 24))
        assert all(row['score']['declared_edges'] == 0 and not row['score']['scene_exact']
                   for row in result['rows'][arm] if row['terminal'] == 'refused')
    assert result['primary']['L']['loo_state_counts'] == {'COMPLETE': 28}
    assert result['primary_comparisons']['L_vs_C']['families'] == 32
    assert result['conditional_comparisons']['L_vs_C']['families'] == 16
    assert result['primary_comparisons']['L_vs_C']['scene_exact_difference'] == 14
    assert result['conditional_comparisons']['L_vs_C']['scene_exact_difference'] == 8
    assert result['combined_mechanism_screening'] == {'L_vs_C': True, 'promotion_authorized': False}
    assert result['three_epoch_eligibility_counts'] == {
        'complete': 16, 'missing_middle_observations': 12, 'two_epoch_admission_failed': 4}
    assert result['predictions_recomputed'] is False and result['release_authorized'] is False
    assert scorer._read_generation.call_count == 1 and scorer._read_truth.call_count == 32
    scorer._truth.assert_not_called()
    scorer.runner._run.assert_not_called()
    write(scorer.runner.RUN / 'evaluation.json', result)
    write(scorer.runner.RUN / 'evaluation_lock.json', scorer._evaluation_lock(reg))
    assert scorer.evaluate(record_contacts=False) == result
    assert scorer._read_generation.call_count == 2 and scorer._read_truth.call_count == 64


@pytest.mark.parametrize('passing_table', ('primary_k2', 'conditional_k3'))
def test_evaluate_requires_screening_to_pass_in_both_tables(tmp_path, monkeypatch, passing_table):
    reg = _locked_public_batch(tmp_path, monkeypatch)
    _synthetic_labels(monkeypatch, reg)
    score_terminal = scorer.score_terminal
    passing_exposures = 2 if passing_table == 'primary_k2' else 3

    def score(terminal, result, truth, exposures):
        value = score_terminal(terminal, result, truth, exposures)
        if len(exposures) != passing_exposures:
            value['scene_exact'] = False
        return value

    monkeypatch.setattr(scorer, 'score_terminal', score)
    result = scorer.evaluate(record_contacts=True)
    assert result['primary_comparisons']['L_vs_C']['local_screening_conditions_met'] == (passing_exposures == 2)
    assert result['conditional_comparisons']['L_vs_C']['local_screening_conditions_met'] == (passing_exposures == 3)
    assert result['combined_mechanism_screening']['L_vs_C'] is False


def test_empty_common_roster_keeps_all_primary_families_and_fails_screening(tmp_path, monkeypatch):
    reg = _locked_public_batch(tmp_path, monkeypatch, all_middle_missing=True)
    _synthetic_labels(monkeypatch, reg)
    result = scorer.evaluate(record_contacts=True)
    for arm in ('C', 'L'):
        assert result['primary'][arm]['families'] == 32
        assert result['conditional_rows'][arm] == []
        assert result['conditional_three_epoch'][arm]['families'] == 0
        assert result['conditional_three_epoch'][arm]['scene_exact_rate'] is None
        assert all(cell['families'] == 0 for cell in result['conditional_three_epoch'][arm]['cells'].values())
    assert result['primary_comparisons']['L_vs_C']['local_screening_conditions_met'] is True
    assert result['conditional_comparisons']['L_vs_C']['local_screening_conditions_met'] is False
    assert result['three_epoch_eligibility_counts'] == {
        'missing_middle_observations': 28, 'two_epoch_admission_failed': 4}
    assert result['combined_mechanism_screening']['L_vs_C'] is False


def _comparison_rows():
    def row(sid, exact):
        return {'opaque_id': sid, 'terminal': 'candidate', 'diagnostics': {},
                'score': {'scene_exact': exact, 'edges': {'FP': 0}}}

    ids = ('rescue', 'extra_rescue', 'stable', 'failed')
    return {'C': [row(sid, exact) for sid, exact in zip(ids, (False, False, True, False))],
            'L': [row(sid, exact) for sid, exact in zip(ids, (True, False, True, False))]}


@pytest.mark.parametrize('case,passed', (('boundary', True), ('no_gain', False), ('loss_with_net_gain', False),
                                        ('added_fp', False), ('reduced_fp', True), ('empty', False)))
def test_comparison_enforces_gain_loss_and_fp_thresholds(case, passed):
    rows = _comparison_rows()
    if case == 'no_gain':
        rows['L'][0]['score']['scene_exact'] = False
    elif case == 'loss_with_net_gain':
        rows['L'][1]['score']['scene_exact'] = True
        rows['L'][2]['score']['scene_exact'] = False
    elif case == 'added_fp':
        rows['L'][3]['score']['edges']['FP'] = 1
    elif case == 'reduced_fp':
        rows['C'][3]['score']['edges']['FP'] = 1
    elif case == 'empty':
        rows = {'C': [], 'L': []}
    comparison = scorer._comparisons(rows)['L_vs_C']
    expected_gained = {'no_gain': [], 'empty': [], 'loss_with_net_gain': ['rescue', 'extra_rescue']}
    expected_lost = ['stable'] if case == 'loss_with_net_gain' else []
    assert comparison['gained'] == expected_gained.get(case, ['rescue'])
    assert comparison['lost'] == expected_lost
    assert comparison['scene_exact_difference'] == len(comparison['gained']) - len(expected_lost)
    assert comparison['fp_difference'] == {'added_fp': 1, 'reduced_fp': -1}.get(case, 0)
    assert comparison['local_screening_conditions_met'] is passed


@pytest.mark.parametrize('failure,category', (
    ('FALLBACK_NUMERIC_ERROR', 'new_numeric_failures'),
    ('FALLBACK_NONFINITE', 'new_numeric_failures'),
    ('solver_timeout', 'new_solver_timeouts'),
    ('wall_timeout', 'new_wall_timeouts'),
    ('worker_error', 'new_worker_failures'),
))
def test_new_numeric_timeout_and_process_failures_fail_screening(failure, category):
    rows = _comparison_rows()
    if failure.startswith('FALLBACK_'):
        rows['L'][3]['diagnostics']['loo_state'] = failure
    else:
        rows['L'][3]['terminal'] = failure
    comparison = scorer._comparisons(rows)['L_vs_C']
    assert comparison['scene_exact_difference'] == 1 and comparison['lost'] == []
    assert comparison[category] == ['failed'] and comparison['new_failures'] == ['failed']
    assert comparison['local_screening_conditions_met'] is False


def test_new_loo_rank_budget_fallback_fails_screening():
    rows = _comparison_rows()
    rows['L'][3]['diagnostics']['loo_state'] = 'FALLBACK_RANK_BUDGET'
    comparison = scorer._comparisons(rows)['L_vs_C']
    assert comparison['scene_exact_difference'] == 1 and comparison['lost'] == []
    assert comparison['local_screening_conditions_met'] is False, comparison
    assert comparison['new_loo_rank_budget_fallbacks'] == ['failed']
    assert comparison['new_failures'] == ['failed']


def test_new_refinement_exception_and_new_terminal_failure_type_are_counted():
    rows = _comparison_rows()
    rows['C'][1]['diagnostics']['refinement_errors'] = 1
    rows['L'][1]['diagnostics']['refinement_errors'] = 2
    rows['C'][3]['terminal'] = 'solver_timeout'
    rows['L'][3]['terminal'] = 'worker_error'
    comparison = scorer._comparisons(rows)['L_vs_C']
    assert comparison['new_numeric_failures'] == ['extra_rescue']
    assert comparison['new_refinement_failures'] == ['extra_rescue']
    assert comparison['new_worker_failures'] == ['failed']
    assert comparison['new_failures'] == ['extra_rescue', 'failed']
    assert not comparison['local_screening_conditions_met']


@pytest.mark.parametrize('failure', ('FALLBACK_NUMERIC_ERROR', 'FALLBACK_NONFINITE', 'FALLBACK_RANK_BUDGET',
                                     'solver_timeout', 'wall_timeout', 'worker_error'))
def test_failures_already_present_in_c_are_not_new(failure):
    rows = _comparison_rows()
    for arm in ('C', 'L'):
        if failure.startswith('FALLBACK_'):
            rows[arm][3]['diagnostics']['loo_state'] = failure
        else:
            rows[arm][3]['terminal'] = failure
    comparison = scorer._comparisons(rows)['L_vs_C']
    assert comparison['new_failures'] == []
    assert comparison['local_screening_conditions_met'] is True
