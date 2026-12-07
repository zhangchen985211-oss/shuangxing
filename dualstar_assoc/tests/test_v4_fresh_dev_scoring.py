"""Scoring contracts for frozen development predictions."""

from copy import deepcopy

import pytest

from dualstar.evaluation.v4_candidate_metrics import EvaluationInvalid, score_scene
from test_v4_candidate_metrics import case
import run_v4_fresh_dev_arms_scoring_20261123 as evaluator
import v4_fresh_dev_arm_scoring as contract


def test_terminal_scoring_uses_only_on_time_candidates_and_supports_three_exposures():
    src = case(nframes=3, edges=[[0, 12], [2, 14], [4, 10]])
    track = {'frames': src['frames'], 'variants': [{'tracking': {
        side: {'tracks': src['tracks'][side]} for side in ('A', 'B')
    }}]}
    result = {'tracking': track, 'prediction': src['prediction'], 'admission': {'admitted': True}}
    first, last = src['selected_exposures']
    middle = {'frame_a': 1, 'frame_b': 1, 'time_a_s': float(src['truth']['A'].time_s[1]),
              'time_b_s': float(src['truth']['B'].time_s[1])}
    row = evaluator.score_terminal({'status': 'candidate'}, result, src['truth'], (first, middle, last))
    assert row['scene_exact'] and row['edges']['TP'] == 3
    row = evaluator.score_terminal({'status': 'solver_timeout'}, result, src['truth'], (first, middle, last))
    assert not row['scene_exact'] and row['declared_edges'] == 0 and row['edges']['FN'] == 3
    row = evaluator.score_terminal({'status': 'wall_timeout'}, None, src['truth'], (first, last))
    assert row['detections'] is None and row['losses'] is None and row['edges']['FN'] == 3


def test_comparison_screen_counts_rescues_regressions_fp_and_failures():
    def row(sid, exact, fp=0, terminal='candidate'):
        return {'opaque_id': sid, 'terminal': terminal, 'score': {'scene_exact': exact, 'edges': {'FP': fp}}}

    baseline = [row('a', True), row('b', False, 1), row('c', False, 2)]
    improved = [row('a', True), row('b', True), row('c', False, 1)]
    rows = {'C': baseline, 'L': improved, 'J': deepcopy(baseline), 'R': deepcopy(improved)}
    comparison = evaluator._comparisons(rows)
    assert comparison['L_vs_C']['gained'] == ['b']
    assert comparison['L_vs_C']['scene_exact_difference'] == 1
    assert comparison['L_vs_C']['fp_difference'] == -2
    assert comparison['L_vs_C']['local_screening_conditions_met']
    rows['R'][0] = row('a', False, terminal='solver_timeout')
    assert evaluator._comparisons(rows)['R_vs_C']['lost'] == ['a']
    assert not evaluator._comparisons(rows)['R_vs_C']['local_screening_conditions_met']


def test_three_exposure_score_matches_original_rules_and_checks_middle():
    src = case(nframes=3, edges=[[0, 12], [2, 14], [4, 10]])
    baseline = score_scene(**src)
    pairs = src['selected_exposures']
    middle = {'frame_a': 1, 'frame_b': 1, 'time_a_s': float(src['truth']['A'].time_s[1]),
              'time_b_s': float(src['truth']['B'].time_s[1])}
    src['selected_exposures'] = [pairs[0], middle, pairs[1]]
    assert contract.score_three_exposures(**src) == baseline
    src['tracks']['A'][0]['observations'].pop(1)
    changed = contract.score_three_exposures(**src)
    assert not changed['scene_exact'] and changed['edges']['FP'] == 1 and changed['edges']['FN'] == 1
    src['selected_exposures'] = pairs
    with pytest.raises(EvaluationInvalid, match='three'):
        contract.score_three_exposures(**src)


def test_summary_reports_zero_f1_for_zero_true_positives():
    row = {'n': 6, 'baseline_km': .3, 'terminal': 'candidate',
           'score': {'scene_exact': False, 'edges': {'TP': 0, 'FP': 1, 'FN': 2}, 'losses': None}}
    assert evaluator._summary([row])['edges']['f1'] == 0.
