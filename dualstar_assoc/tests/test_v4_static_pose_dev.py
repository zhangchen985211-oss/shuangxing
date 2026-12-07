from dataclasses import replace
import time

from dualstar.baselines import g0_v4_static_pose_dev as static
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from test_v4_rank_cov import synthetic


def test_static_arm_reuses_fixed_mapping_fitter_and_budget(monkeypatch):
    batch = replace(synthetic(1002)[0], exposures=ENDPOINTS)
    calls = []

    def fit(batch, mapping, cost, stop, subsets, diag):
        calls.append((mapping, cost, subsets))

    monkeypatch.setattr(static.rank, '_fit_mapping', fit)
    out = static.solve(batch, deadline=time.monotonic() + 10.)
    d = out['diagnostics']
    beam = d['ranked_beam']
    assert len(calls) == d['mappings_completed'] == 32
    assert calls == [(tuple(row['mapping_columns']), row['rank_J'], 1) for row in beam]
    assert [r['mapping_columns'] for r in beam[:28]] == d['static_pose']['original_beam'][:28]
    assert d['static_pose']['pose_branches'] == 256 and d['static_pose']['mappings_expanded'] == 64
    assert not d['timed_out'] and out['state'] == 'undetermined'


def test_deadline_never_yields_a_usable_static_candidate():
    batch = replace(synthetic(1003)[0], exposures=ENDPOINTS)
    out = static.solve(batch, deadline=time.monotonic() - 1.)
    assert 'SOLVER_TIMEOUT' in out['reason_codes'] and out['predicted_mapping'] == []
    assert out['pose'] is None and out['diagnostics']['mappings_started'] == 0
