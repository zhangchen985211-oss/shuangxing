from copy import deepcopy

import pytest

import replay_v4_static_pose_factorial_score_20261126 as replay
import score_v4_static_pose_dev_20261126 as score


def test_adapter_temporarily_binds_the_existing_paired_reducer(monkeypatch):
    monkeypatch.setattr(score, 'ARMS', replay.trial.ARMS)
    seen = []

    def reducer(rows, shared, *, gate):
        seen.append((score.ARMS, set(rows), gate))
        return {'true_mapping_in_pool': {'C': 0, 'S': 1}, 'decision': 'STOP_STATIC_POSE_VARIANT'}

    monkeypatch.setattr(replay, '_original_compare', reducer)
    result = replay._compare_pair({'C': [], 'S': []}, {}, gate={'limit': 1})

    assert result['true_mapping_in_pool'] == {'C': 0, 'S': 1}
    assert seen == [(('C', 'S'), {'C', 'S'}, {'limit': 1})]
    assert score.ARMS == ('C', 'S', 'U', 'SU')


def test_adapter_restores_arm_binding_when_reducer_fails(monkeypatch):
    monkeypatch.setattr(score, 'ARMS', replay.trial.ARMS)

    def fail(*args, **kwargs):
        raise RuntimeError('expected')

    monkeypatch.setattr(replay, '_original_compare', fail)
    with pytest.raises(RuntimeError, match='expected'):
        replay._compare_pair({'C': [], 'S': []}, {}, gate={})

    assert score.ARMS == ('C', 'S', 'U', 'SU')


def test_runner_scopes_the_adapter_and_restores_the_original_comparator(monkeypatch):
    original_compare = score.compare
    monkeypatch.setattr(score, 'ARMS', replay.trial.ARMS)
    seen = []

    def run(phase):
        seen.append((phase, score.compare is replay._compare_pair))
        raise RuntimeError('expected')

    monkeypatch.setattr(replay.trial, '_run', run)
    with pytest.raises(RuntimeError, match='expected'):
        replay._run_with_pairwise_reducer('score')

    assert seen == [('score', True)]
    assert score.compare is original_compare
    assert score.ARMS == ('C', 'S', 'U', 'SU')


def test_four_arm_run_calls_the_real_pairwise_reducer_with_its_expected_scope(monkeypatch):
    trial = replay.trial
    original_compare, original_arms = score.compare, score.ARMS
    monkeypatch.setattr(score.pred, 'N', 5)
    gate = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
            'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': True}
    template = [{'opaque_id': f'S{i:04}', 'score': {'scene_exact': False, 'edges': {'FP': 0}},
                 'terminal': 'candidate', 'refinement_errors': 0, 'mapping_scope': 'full_common_set',
                 'covers_truth': False, 'complete_shortlist': True} for i in range(5)]
    rows = {arm: deepcopy(template) for arm in trial.ARMS}
    for arm, inds in {'C': (0,), 'S': (0, 1), 'U': (0, 2), 'SU': (0, 1, 2)}.items():
        for i in inds:
            rows[arm][i]['score']['scene_exact'] = rows[arm][i]['covers_truth'] = True
    shared = {r['opaque_id']: 'digest' for r in template}
    results = []

    def run(phase):
        with trial.gen._bind(score, ARMS=trial.ARMS):
            results.append(trial.compare(rows, shared, gate, score))
            assert score.ARMS == trial.ARMS

    monkeypatch.setattr(trial, '_run', run)
    replay._run_with_pairwise_reducer('score')
    result, = results
    assert result['decision'] == 'PASS_COMBINED_DEVELOPMENT_ONLY'
    assert set(result['contrasts']) == {f'{a}_to_{b}' for a, b in trial.COMPARISONS}
    assert result['contrasts']['U_to_SU']['true_mapping_in_pool'] == {'U': 2, 'SU': 3}
    assert score.compare is original_compare and score.ARMS == original_arms
