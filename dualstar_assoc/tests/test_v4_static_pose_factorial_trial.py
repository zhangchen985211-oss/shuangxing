from collections import Counter
from copy import deepcopy
from dataclasses import replace
from itertools import pairwise, permutations
from types import SimpleNamespace
import time

import pytest

from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
import run_v4_static_pose_factorial_20261126 as trial
import score_v4_static_pose_dev_20261126 as scoring
from test_v4_rank_cov import synthetic
import v4_static_pose_factorial_worker_20261126 as worker


def test_schedule_balances_positions_and_ordered_predecessors_in_every_cell():
    scenes = [{'opaque_id': f'S{k:04}', 'index': i, 'n': n, 'baseline_km': b}
              for k, (n, i, b) in enumerate(trial.SLOTS)]
    layout = trial.layout(scenes)
    assert [r['ordinal'] for r in layout] == list(range(1, 129))
    for n in (6, 8):
        for b in (.3, 3.):
            subset = [s for s in scenes if (s['n'], s['baseline_km']) == (n, b)]
            orders = [[r['arm'] for r in layout if r['opaque_id'] == s['opaque_id']] for s in subset]
            assert all(Counter(x) == dict.fromkeys(trial.ARMS, 2) for x in zip(*orders, strict=True))
            assert Counter(p for row in orders for p in pairwise(row)) == dict.fromkeys(permutations(trial.ARMS, 2), 2)


def test_combined_keeps_s_shortlist_and_refits_every_mapping_with_frozen_rule(monkeypatch):
    batch = replace(synthetic(1002)[0], exposures=ENDPOINTS)
    baseline = worker.static.solve(batch, deadline=time.monotonic() + 20.)
    assert baseline['state'] == 'candidate_only'
    monkeypatch.setattr(worker.static, 'solve', lambda *a, **kw: baseline)

    def expand(_batch, beam, fits, stop, extra):
        assert _batch is batch and time.monotonic() < stop
        assert beam is baseline['diagnostics']['ranked_beam']
        assert fits is baseline['diagnostics']['candidates']
        extra['per_mapping'] = [{'mapping_columns': row['mapping_columns'], 'starts': 22, 'errors': 0} for row in beam]
        return fits

    monkeypatch.setattr(worker.uniform, '_expand', expand)
    out = worker.combined_solve(batch)
    diag = out['diagnostics']
    assert out['method'] == worker.METHOD and out['predicted_mapping'] == baseline['predicted_mapping']
    assert out['confirmation_policy'] == 'candidate_only'
    assert diag['static_pose'] == baseline['diagnostics']['static_pose']
    assert diag['uniform_refit']['extra_refinement_attempts'] == diag['uniform_refit']['expected_starts'] == 704


def test_combined_preserves_refit_timeout_without_falling_back(monkeypatch):
    batch = SimpleNamespace(ids_a=(1, 2), ids_b=(5, 6))
    fit = {'J': 1., 'mapping_columns': [0, 1]}
    baseline = {'diagnostics': {'candidates': [fit], 'ranked_beam': [fit], 'timed_out': False}}
    monkeypatch.setattr(worker.static, 'solve', lambda *a, **kw: baseline)

    def expire(*args):
        args[-1]['per_mapping'].append({'mapping_columns': [0, 1], 'starts': 1, 'errors': 0})
        raise worker.uniform.g0.DeadlineExceeded

    monkeypatch.setattr(worker.uniform, '_expand', expire)
    out = worker.combined_solve(batch)
    assert out['state'] == 'undetermined' and out['diagnostics']['last_phase'] == 'uniform_refit'
    assert out['predicted_mapping'] == [] and out['pose'] is None and out['reason_codes'] == ['SOLVER_TIMEOUT', 'NO_FEASIBLE_CANDIDATE']
    assert out['diagnostics']['uniform_refit']['extra_refinement_attempts'] == 1


def test_combination_must_beat_both_single_factors_without_regressions(monkeypatch):
    monkeypatch.setattr(scoring.pred, 'N', 5)
    gate = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
            'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': True}
    template = [{'opaque_id': f'S{i:04}', 'score': {'scene_exact': i == 0, 'edges': {'FP': 0}},
                 'terminal': 'candidate', 'refinement_errors': 0, 'mapping_scope': 'full_common_set',
                 'covers_truth': True, 'complete_shortlist': True} for i in range(5)]
    rows = {arm: deepcopy(template) for arm in trial.ARMS}
    shared = {row['opaque_id']: 'digest' for row in template}
    rows['S'][1]['score']['scene_exact'] = True
    rows['U'][2]['score']['scene_exact'] = True
    rows['SU'][1]['score']['scene_exact'] = True
    assert trial.compare(rows, shared, gate, scoring)['decision'] == 'STOP_COMBINED_VARIANT'
    rows['SU'][2]['score']['scene_exact'] = True
    assert trial.compare(rows, shared, gate, scoring)['decision'] == 'PASS_COMBINED_DEVELOPMENT_ONLY'
    rows['SU'][4]['refinement_errors'] = 1
    out = trial.compare(rows, shared, gate, scoring)
    assert out['decision'] == 'STOP_COMBINED_VARIANT'
    assert out['contrasts']['S_to_SU']['stop_reasons'] == ['new_runtime_or_numeric_failure']


@pytest.mark.parametrize('arm', trial.ARMS)
def test_frozen_endpoint_jobs_and_no_confirmation(arm):
    job = worker.job_config(arm)
    control = worker.job_config('C')
    assert {**job, 'arm': 'C', 'solver': control['solver']} == control
    if arm == 'SU':
        assert job['solver']['additional_starts_per_mapping'] == 22
        assert job['solver']['width'] == 32
