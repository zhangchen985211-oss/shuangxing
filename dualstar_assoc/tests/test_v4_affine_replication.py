"""Regression checks for the registered UF/UA comparison, using invented receipts."""

from collections import Counter
from itertools import islice, permutations

import pytest

import run_v4_affine_replication as trial
import run_v4_affine_replication_scoring as scoring


def roster():
    return [{'opaque_id': f'S{ordinal:04}', 'n': n, 'index': index, 'baseline_km': baseline}
            for ordinal, (n, index, baseline) in enumerate(trial.SLOTS)]


def test_fixed_cells_and_paired_order():
    scenes = roster()
    tasks = trial.layout(scenes)
    cells, first_uf = Counter(), Counter()
    assert len(tasks) == trial.TERMINALS == 64
    for ordinal, (first, second) in enumerate(zip(tasks[::2], tasks[1::2], strict=True)):
        scene = scenes[ordinal]
        cell = scene['n'], scene['baseline_km']
        cells[cell] += 1
        first_uf[cell] += first['arm'] == 'UF'
        assert scene['n'] == (6 if ordinal < 16 else 8)
        assert scene['index'] == ordinal % 16
        assert scene['baseline_km'] == (.3 if ordinal % 16 < 8 else 3.)
        assert first['opaque_id'] == second['opaque_id'] == scene['opaque_id']
        assert (first['ordinal'], second['ordinal']) == (2 * ordinal + 1, 2 * ordinal + 2)
        assert (first['arm'], second['arm']) == (('UF', 'UA') if ordinal % 2 == 0 else ('UA', 'UF'))
    assert cells == {(6, .3): 8, (6, 3.): 8, (8, .3): 8, (8, 3.): 8}
    assert first_uf == {cell: 4 for cell in cells}


def test_shortlist_preserves_width_and_falls_back_if_cutoff_is_tied():
    select = trial.affine.worker.select_ranks
    original = list(islice(permutations(range(6)), 50))
    support = [{'mapping': original[i], 'score': 1.} for i in range(32, 41)]
    ranks, state = select(original, support[:2])
    assert state == 'replaced'
    assert ranks == (*range(1, 25), 33, 34, *range(25, 31))
    assert select(original, support) == (tuple(range(1, 33)), 'tied_at_replacement_boundary')
    assert select(original, [{'mapping': original[24], 'score': 1.}]) == (
        tuple(range(1, 33)), 'no_novel_support')


@pytest.mark.parametrize('changed', ['observation', 'admission', 'terminal', 'input_hash'])
def test_pairing_rejects_a_shift_in_inputs_or_refusal(changed):
    def result(prediction=None):
        return {'arrays': {}, 'tracking': {'fixture': True}, 'admission': {'admitted': False},
                'frontend_refit': {}, 'prediction': prediction}

    a, b = result(), result()
    receipts = {'UF': {'S0000': ({'status': 'refused'}, a)},
                'UA': {'S0000': ({'status': 'refused'}, b)}}
    assert trial.paired_receipts(receipts, ['S0000'])['S0000']
    if changed == 'observation':
        b['tracking']['fixture'] = False
        error = 'Paired observations differ'
    elif changed == 'admission':
        b['admission']['admitted'] = True
        error = 'Paired observations differ'
    elif changed == 'terminal':
        receipts['UA']['S0000'][0]['status'] = 'undetermined'
        error = 'Refusal changed'
    else:
        a['prediction'] = {'input_hash': 'left'}
        b['prediction'] = {'input_hash': 'right'}
        for arm in trial.ARMS:
            receipts[arm]['S0000'][0]['status'] = 'solver_timeout'
        error = 'Candidate inputs differ'
    with pytest.raises(ValueError, match=error):
        trial.paired_receipts(receipts, ['S0000'])


@pytest.fixture
def bench():
    scenes = roster()
    gates = {'minimum_exact_scene_gain': 2, 'maximum_scene_losses': 0, 'minimum_net_tp_gain': 1,
             'maximum_fp_increase': 0, 'scenes_allowed_to_increase_fp': 0,
             'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': True,
             'commit_wall_limit_s': 60., 'affine_wall_limit_s': 2., 'minimum_n8_truth_bijections': 4,
             'decisions': {'pass': 'RETAIN_REPLICATED_AFFINE_DEV_ONLY', 'fail': 'STOP_AFFINE_REPLICATION_DEV'}}
    rows = {arm: [] for arm in trial.ARMS}
    for i, scene in enumerate(scenes):
        n = scene['n']
        for arm in trial.ARMS:
            refused = i == 0
            exact = i == 1 or (arm == 'UA' and i in (16, 17))
            tp = 0 if refused else n if exact else n - 2
            fp = 0 if refused else n - tp
            rows[arm].append({**scene, 'terminal': 'refused' if refused else 'candidate',
                              'score': {'scene_exact': exact, 'edges': {'TP': tp, 'FP': fp, 'FN': n - tp}, 'losses': None},
                              'admitted': not refused, 'tracking_sha256': scene['opaque_id'],
                              'mapping_scope': 'no_solver_batch' if refused else 'full_common_set',
                              'fate': 'refused' if refused else 'selected' if exact else 'outside_shortlist',
                              'complete_shortlist': not refused, 'covers_truth': exact,
                              'refinement_errors': 0, 'candidate_append_state': None, 'slots_replaced': 0,
                              'phase_s': None, 'worker_peak_rss_kib': None, 'commit_wall_s': 9., 'worker_wall_s': 10.,
                              'affine_wall_s': .5 if arm == 'UA' and not refused else None,
                              'affine_input_state': 'affine_available' if arm == 'UA' and not refused else None})
    anchors = {scene['opaque_id']: scene['opaque_id'] for scene in scenes}
    return rows, anchors, gates, scenes


def test_passing_pair_keeps_refusals_and_reports_n8_separately(bench):
    table, paired = scoring.reduce_scores(*bench)
    assert paired['decision'] == 'RETAIN_REPLICATED_AFFINE_DEV_ONLY'
    assert paired['n8_positive_scope']
    assert paired['strata']['N8_0.3km']['gained'] == 2
    assert paired['strata']['N8_3.0km']['ua_win_rate_among_discordant_pairs_exact_ci95'] is None
    assert all(stats['families'] == 32 and stats['terminal_counts']['refused'] == 1 for stats in table.values())
    assert (table['UF']['scene_exact'], table['UA']['scene_exact']) == (1, 3)


def test_per_scene_fp_can_stop_a_pair_even_when_total_fp_falls(bench):
    rows, *_ = bench
    rows['UA'][2]['score']['edges']['FP'] += 1
    _, paired = scoring.reduce_scores(*bench)
    contrast = paired['contrasts']['UF_to_UA']
    assert contrast['fp_difference'] == -3 and contrast['scenes_with_fp_increase'] == {'S0002': 1}
    assert contrast['stop_reasons'] == ['per_scene_false_positive_increase']
    assert paired['decision'] == 'STOP_AFFINE_REPLICATION_DEV'


def test_new_failure_numeric_error_and_exclusive_budget_stop_the_pair(bench):
    rows, anchors, _, scenes = bench
    scene = scenes[3]
    rows['UA'][3].update(terminal='worker_error', commit_wall_s=None, tracking_sha256=None, admitted=False,
                         mapping_scope='no_solver_batch', complete_shortlist=False)
    rows['UA'][3]['score']['edges'].update(TP=0, FP=0, FN=scene['n'])
    anchors[scene['opaque_id']] = None
    rows['UA'][4].update(refinement_errors=1, affine_wall_s=2.)
    rows['UF'][5]['commit_wall_s'] = 60.
    _, paired = scoring.reduce_scores(*bench)
    contrast = paired['contrasts']['UF_to_UA']
    assert contrast['new_runtime_or_numeric_failures'] == ['S0003', 'S0004']
    assert contrast['missing_shared_input_receipts'] == ['S0003']
    assert contrast['resource_exceptions'] == {'UF': {'S0005': ['no_in_budget_verified_commit']},
                                               'UA': {'S0003': ['no_in_budget_verified_commit'],
                                                      'S0004': ['affine_stage_budget']}}
    assert paired['decision'] == 'STOP_AFFINE_REPLICATION_DEV'


def test_scoring_cannot_access_labels_without_the_prediction_lock(tmp_path, monkeypatch):
    scenes = roster()
    reg = {'scenes': scenes, 'roster': [r['opaque_id'] for r in scenes], 'ordered_tasks': trial.layout(scenes)}
    monkeypatch.setattr(trial, 'registration', lambda exp: reg)
    monkeypatch.setattr(trial, 'fresh_manifest', lambda reg: {})
    monkeypatch.setattr(trial, 'REG', tmp_path / 'registration.json')
    monkeypatch.setattr(trial, 'PRED', tmp_path / 'predictions')
    monkeypatch.setattr(trial, 'SCORE', tmp_path / 'scoring')
    monkeypatch.setattr(scoring, 'truth_manifest', lambda *_: pytest.fail('Touched label metadata without lock'))
    trial.REG.write_bytes(trial.artifacts._bytes(reg))
    checkpoints = trial.PRED / 'checkpoints'
    checkpoints.mkdir(parents=True)
    for i in range(1, trial.TERMINALS + 1):
        (checkpoints / f'{i:03}.json').touch()
    for arm in trial.ARMS:
        (trial.PRED / arm).mkdir()
        for sid in reg['roster']:
            (trial.PRED / arm / sid).mkdir()
    with pytest.raises(ValueError, match=f'Invalid artifact path: .*{trial.LOCK}'):
        scoring.score({}, 'initial')
    assert not trial.SCORE.exists()


def test_authorization_needs_independent_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, 'SCORE', tmp_path / 'scoring')
    monkeypatch.setattr(trial, 'locked', lambda exp: ({}, {}, {}, {'tasks': 64}))
    monkeypatch.setattr(scoring, 'truth_manifest', lambda *_: pytest.fail('Touched label metadata without verification'))
    with pytest.raises(ValueError, match='Independent public prediction verification differs'):
        scoring.authorize({}, b'{}\n')
    with pytest.raises(ValueError, match='Independent prediction verification is required before scoring'):
        scoring.score({}, 'initial')
    assert not trial.SCORE.exists()
