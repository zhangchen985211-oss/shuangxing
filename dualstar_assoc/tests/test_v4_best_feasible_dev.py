"""Artificial tests for the sole Stage B local-retention variant."""

from copy import deepcopy
import shutil
from types import SimpleNamespace

import pytest

import run_v4_best_feasible_dev as run
from test_v4_rank_cov import synthetic


def result(batch, arm):
    pred, costs, traces = run.METHODS[arm].solve(batch)
    return {'prediction': pred, 'rank_costs_lexicographic': costs, 'mapping_traces': traces}


@pytest.fixture(scope='module')
def pair():
    batch, _ = synthetic(0)
    return batch, *(result(batch, arm) for arm in run.ARMS)


def test_exact_beam_seeds_endpoints_and_residual_work(pair):
    batch, control, variant = pair
    for arm, output in zip(run.ARMS, (control, variant), strict=True):
        assert not output['prediction']['diagnostics']['timed_out']
        run.fate._check_prediction(output['prediction'], batch, run.CFG[arm])
    proof = run.validate_path(*pair)
    initial = run.stage_a.validate_trace(control['prediction'], control['mapping_traces'])
    assert proof['attempts'] == initial['attempts'] == 128
    assert proof['residual_calls'] == initial['residual_calls']
    assert proof['path_retained_mapping'] > 0


def test_accepted_feasible_iterate_rescues_a_nonpositive_endpoint(pair):
    _, _, variant = pair
    retained = [s for m in variant['mapping_traces'] for s in m['seeds']
                if s['refinement'] is not None and s['refinement']['retained_iterate'] is not None]
    assert any(run.stage_a.feasible(s['initial']) and not run.stage_a.feasible(s['refinement']['endpoint'])
               and s['refinement']['retained_iterate']['pose_row']['J'] < s['initial']['J'] for s in retained)


@pytest.mark.parametrize('field,message', (('seed', 'Changed initial pose'), ('work', 'Optimizer endpoint'),
                                            ('path', 'Feasible-iterate count changed')))
def test_trace_rejects_changes_to_seed_work_or_path(pair, field, message):
    batch, control, variant = pair
    bad = deepcopy(variant)
    seeds = [s for m in bad['mapping_traces'] for s in m['seeds'] if s['refinement'] is not None]
    if field == 'seed':
        seeds[0]['pool_rank'] = -1
    elif field == 'work':
        seeds[0]['refinement']['residual_calls'] += 1
    else:
        seeds[0]['refinement']['feasible_iterates'] += 1
    with pytest.raises(ValueError, match=message):
        run.validate_path(batch, control, bad)


def test_expired_deadline_does_not_emit_candidate():
    batch, _ = synthetic(0)
    pred, costs, trace = run.METHODS[run.VARIANT].solve(batch, deadline=0.)
    assert pred['diagnostics']['timed_out'] and pred['state'] == 'undetermined'
    assert costs == [] and trace == []


def test_paired_isolated_workers_on_artificial_view(tmp_path, monkeypatch):
    from test_v4_candidate import admit, raw_view

    if shutil.which('bwrap') is None:
        pytest.skip('requires bwrap')
    monkeypatch.setattr(run, 'RUN', tmp_path)
    for p in run.APP:
        dst = tmp_path / 'app' / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run.ROOT / p, dst)
    batch, _ = admit(raw_view())
    old = result(batch, run.CONTROL)
    case = SimpleNamespace(key=f'v4_train_control/{batch.scene_id}', sid=batch.scene_id, batch=batch, pred=old['prediction'])
    host = run.namespace_ids()
    proofs = []
    for arm in run.ARMS:
        run.run_arm(case, arm, host, old)
        (term, output, proof), _ = run.read_arm(case, arm, host, old)
        assert term['status'] == 'candidate'
        assert output['isolation']['unavailable']['/eval']
        proofs.append(proof)
    assert proofs[0]['residual_calls'] == proofs[1]['residual_calls']


def test_no_scoring_without_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'RUN', tmp_path)
    monkeypatch.setattr(run, 'labels_for', lambda *_: pytest.fail('read labels before both arms locked'))
    with pytest.raises(FileNotFoundError):
        run.evaluate([], {})


def test_gate_does_not_accept_a_gain_with_fp_increase_or_prior_regression():
    c = {'arms': {a: {'failures': 0} for a in run.ARMS}, 'losses_scene_exact': [], 'losses_anonymous': [],
         'gains_scene_exact': ['S1000'], 'fp_change': 0}
    assert run.decision({'artificial': c})['status'] == 'RETAIN_DEVELOPMENT_CANDIDATE_ONLY'
    assert run.decision({'artificial': {**c, 'fp_change': 1}})['status'] == 'STOP_VARIANT'
    assert run.decision({'artificial': {**c, 'losses_anonymous': ['S1001']}})['status'] == 'STOP_VARIANT'
    assert run.decision({'artificial': {**c, 'gains_scene_exact': []}})['status'] == 'STOP_VARIANT'
