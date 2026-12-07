from copy import deepcopy
from dataclasses import replace
from itertools import permutations
import time

import pytest

from dualstar.baselines import g0_v4_static_pose_append as append
from dualstar.baselines import g0_v4_static_pose_dev as static
from dualstar.baselines import g0_v4_uniform_refit as uniform
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from test_v4_rank_cov import synthetic


@pytest.fixture(scope='module')
def baseline():
    batch = replace(synthetic(1002)[0], exposures=ENDPOINTS)
    base = uniform.solve(batch, deadline=time.monotonic() + 50.)
    assert base['state'] == 'candidate_only'
    return batch, base


def test_mapping_proposal_is_the_fixed_s_minus_the_original_u_beam(baseline):
    batch, base = baseline
    extra = {'pose_branches': 0, 'mappings_expanded': 0, 'feasible_poses': 0}
    proposed = append._propose(batch, base['diagnostics']['ranked_beam'], time.monotonic() + 30., extra)
    original = {tuple(row['mapping_columns']) for row in base['diagnostics']['ranked_beam']}
    static_run = static.solve(batch, deadline=time.monotonic() + 30.)
    assert proposed == [row for row in static_run['diagnostics']['ranked_beam']
                        if tuple(row['mapping_columns']) not in original]
    assert 0 < len(proposed) <= append.MAX_APPEND
    assert len({tuple(row['mapping_columns']) for row in proposed}) == len(proposed)
    assert not original.intersection(tuple(row['mapping_columns']) for row in proposed)
    assert extra['pose_branches'] == 256 and extra['mappings_expanded'] == 64


def test_m_appends_without_mutating_any_original_u_fit(monkeypatch, baseline):
    batch, base = baseline
    monkeypatch.setattr(append.uniform, 'solve', lambda *args, **kwargs: base)
    frozen_candidates = deepcopy(base['diagnostics']['candidates'])
    frozen_beam = deepcopy(base['diagnostics']['ranked_beam'])
    novel = next(mapping for mapping in permutations(range(6))
                 if mapping not in {tuple(row['mapping_columns']) for row in frozen_beam})
    proposed = [{'mapping_columns': list(novel), 'rank_J': 2.}]
    fitted = {'mapping_columns': list(novel), 'J': base['J'] + 1., 'q': 1.,
              'pose': deepcopy(base['pose']), 'depth': {'positive_depth': True}, 'source': 'test'}
    monkeypatch.setattr(append, '_propose', lambda *args: proposed)
    monkeypatch.setattr(append, '_fit_additions', lambda *args: [fitted])
    monkeypatch.setattr(append.g0, '_check', lambda _: None)

    output = append.solve(batch, deadline=time.monotonic() + 50.)

    assert output['state'] == base['state'] and output['method'] == append.METHOD
    assert output['diagnostics']['ranked_beam'][:32] == frozen_beam
    assert output['diagnostics']['ranked_beam'][32:] == proposed
    assert output['predicted_mapping'] == base['predicted_mapping']
    assert {tuple(row['mapping_columns']): row for row in output['diagnostics']['candidates']
            if tuple(row['mapping_columns']) in {tuple(r['mapping_columns']) for r in frozen_candidates}} == {
                tuple(row['mapping_columns']): row for row in frozen_candidates}
    assert output['diagnostics']['candidate_append']['state'] == 'complete'
    assert output['diagnostics']['candidate_append']['committed'] == proposed


@pytest.mark.parametrize(('failure', 'expected'), [
    ('deadline', 'deadline_fallback'),
    ('numeric', 'numeric_fallback'),
])
def test_append_failure_returns_the_complete_u_candidate_unchanged(monkeypatch, baseline, failure, expected):
    batch, base = baseline
    monkeypatch.setattr(append.uniform, 'solve', lambda *args, **kwargs: base)
    used = {tuple(row['mapping_columns']) for row in base['diagnostics']['ranked_beam']}
    novel = next(m for m in permutations(range(6)) if m not in used)
    proposed = [{'mapping_columns': list(novel), 'rank_J': 2.}]
    monkeypatch.setattr(append, '_propose', lambda *args: proposed)

    def abort(_batch, _proposed, anchor, _stop, receipt):
        assert anchor == base['diagnostics']['uniform_refit']['baseline_candidates'][0]
        receipt['per_mapping'].append({'mapping_columns': list(novel), 'starts': 3, 'errors': int(failure == 'numeric')})
        if failure == 'deadline':
            raise append.g0.DeadlineExceeded
        raise FloatingPointError('unstable fit')

    monkeypatch.setattr(append, '_fit_additions', abort)
    monkeypatch.setattr(append.g0, '_check', lambda _: None)

    output = append.solve(batch, deadline=time.monotonic() + 50.)

    assert output['state'] == base['state'] and output['predicted_mapping'] == base['predicted_mapping']
    assert output['J'] == base['J'] and output['pose'] == base['pose']
    assert output['diagnostics']['candidates'] == base['diagnostics']['candidates']
    receipt = output['diagnostics']['candidate_append']
    assert receipt['state'] == expected and not receipt['committed']
    assert receipt['proposed'] == proposed and receipt['per_mapping'][0]['starts'] == 3
    assert output['diagnostics']['ranked_beam'] == base['diagnostics']['ranked_beam']
    assert receipt['exception_type'] == ('DeadlineExceeded' if failure == 'deadline' else 'FloatingPointError')


def test_s_ranking_mismatch_is_rejected_before_any_append(baseline):
    batch, base = baseline
    beam = deepcopy(base['diagnostics']['ranked_beam'])
    beam[0]['rank_J'] += 1.
    with pytest.raises(ValueError, match='rankings differ'):
        append._propose(batch, beam, time.monotonic() + 30., {})


def test_existing_u_timeout_is_not_made_into_a_candidate(monkeypatch, baseline):
    batch, _ = baseline
    end = time.monotonic() - 1.
    original = uniform.solve(batch, deadline=end)
    monkeypatch.setattr(append.uniform, 'solve', lambda *a, **kw: original)
    m = append.solve(batch, deadline=end)
    assert original['state'] == m['state'] == 'undetermined'
    assert m['diagnostics']['candidate_append']['state'] == 'base_not_candidate'
    assert m['diagnostics']['timed_out'] is True
    assert m['predicted_mapping'] == []


def test_actual_append_fit_shares_g0_start_and_original_pre_uniform_incumbent(monkeypatch, baseline):
    batch, base = baseline
    orig = base['diagnostics']['ranked_beam']
    proposal = append._propose(batch, orig, time.monotonic() + 30., {})[:1]
    assert proposal
    anchor = base['diagnostics']['uniform_refit']['baseline_candidates'][0]
    receipt = {'baseline_fits': {'mapping_seeds': [], 'refinement_attempts': 0, 'refinement_errors': 0},
               'per_mapping': []}
    expanded = uniform._expand

    def guarded(_batch, beam, baseline_fits, stop, summary):
        assert baseline_fits[0] is anchor and beam == proposal
        assert len(baseline_fits) in (1, 2)
        if len(baseline_fits) == 2:
            assert baseline_fits[1]['mapping_columns'] == proposal[0]['mapping_columns']
        return expanded(_batch, beam, baseline_fits, stop, summary)

    monkeypatch.setattr(uniform, '_expand', guarded)
    result = append._fit_additions(batch, proposal, anchor, time.monotonic() + 30., receipt)
    assert receipt['per_mapping'] == [{'mapping_columns': proposal[0]['mapping_columns'], 'starts': 22, 'errors': 0}]
    assert all(row['mapping_columns'] == proposal[0]['mapping_columns'] for row in result)
