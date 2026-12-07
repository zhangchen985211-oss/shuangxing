"""Artificial-only checks of the covariance-ranked shortlist and common fitter."""

from dataclasses import replace
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.baselines import g0_v4_rank_cov as rank
from dualstar.geometry.essential import tangent_basis
from dualstar.geometry.objective_v2 import CovariantRays, V_FLOOR, objective_v2
from dualstar.io.v4_candidate import CandidateBatch
from test_v4_candidate import admit, raw_view


def synthetic(seed=0):
    """Artificial heteroscedastic stress with two noisy rays and positive depths."""
    rng = np.random.default_rng(seed)
    n = 6
    xyz0 = rng.uniform([-.08, -.08, 1.], [.08, .08, 2.], (n, 3))
    xyz = np.concatenate((xyz0, xyz0 + rng.uniform([-.02, -.02, -.1], [.02, .02, .1], (n, 3))))
    R = Rotation.from_rotvec([.017, -.039, .012]).as_matrix()
    xyz_b = xyz @ R.T + [.13, -.027, .04]
    perm = rng.permutation(n)
    mapping = tuple(map(int, perm.argsort()))
    xyz_b = xyz_b.reshape(2, n, 3)[:, perm].reshape(-1, 3)
    sides = []
    for points in (xyz, xyz_b):
        c = np.broadcast_to(np.array([[1., .33], [.33, 1.6]]) * (4e-5)**2, (2*n, 2, 2)).copy()
        large = rng.integers(n, 2*n)
        v = rng.normal(size=2)
        v /= np.linalg.norm(v)
        c[large] += .06**2 * np.outer(v, v)
        b = points / np.linalg.norm(points, axis=1, keepdims=True)
        perturbation = rng.multivariate_normal(np.zeros(2), np.eye(2), size=2*n)
        b += np.einsum('nij,njk,nk->ni', tangent_basis(b), np.linalg.cholesky(c), perturbation)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        sides.append(CovariantRays(b, tangent_basis(b), c))
    return CandidateBatch('S1000', 'a'*64, (), tuple(range(n)), tuple(range(n, 2*n)), *sides, b''), mapping


def normalized(batch, mapping):
    obs = batch.observations(mapping)
    a, ta = rank.base._normalize(batch.rays_a.bearing)
    b, tb = rank.base._normalize(batch.rays_b.bearing)
    return a, ta, b[obs.order_b], tb, obs


def test_h8p_design_weights_agree_with_whitened_unit_bearing_residual():
    batch, correct = synthetic()
    a, ta, b, tb, obs = normalized(batch, correct)
    rng = np.random.default_rng(748)
    f = rng.normal(size=(3, 3))
    e = tb.T @ f @ ta
    obj = objective_v2(e, obs)
    v = np.maximum(V_FLOOR, obj.variances)
    weight = obs.bearing_a[:, 2] * obs.bearing_b[:, 2] / np.sqrt(v)
    algebraic = rank._weighted_design(a, b, obs, obj.variances) @ f.ravel(order='F')
    np.testing.assert_allclose(algebraic * weight.max(), obj.whitened, atol=5e-8, rtol=2e-13)


def exhaustive_artificial():
    batch, correct = synthetic()
    ranked = {arm: list(rank.rankings(batch, arm, time.monotonic() + 10.)) for arm in rank.ARMS}
    ranks = {arm: next(i for i, (_, p) in enumerate(sorted(costs), 1) if p == correct) for arm, costs in ranked.items()}
    old, new = [ranked[a] for a in rank.ARMS]
    assert len(old) == len(new) == math.factorial(len(batch.ids_a))
    assert all(p == q and x >= y >= 0. for (x, p), (y, q) in zip(old, new, strict=True))
    assert ranks[rank.CONTROL] > rank.base.v1.BEAM_WIDTH >= ranks[rank.VARIANT]
    return batch, ranked, ranks


def test_artificial_counterexample_correct_permutation_enters_fixed_beam_deterministically():
    batch, ranked, _ = exhaustive_artificial()
    assert ranked[rank.VARIANT] == list(rank.rankings(batch, rank.VARIANT, time.monotonic() + 10.))


def test_expected_rank_deficiency_preserves_control_costs():
    batch, _ = synthetic()
    # Both epochs repeat the same rays, so at N=6 every weighted design has rank <= 6.
    def duplicate(rays):
        return CovariantRays(*(np.concatenate((array[:6], array[:6]))
                               for array in (rays.bearing, rays.tangent, rays.covariance)))
    b = replace(batch, rays_a=duplicate(batch.rays_a), rays_b=duplicate(batch.rays_b))
    a, ta, m, tb, obs = normalized(b, tuple(range(6)))
    obj = objective_v2(rank._unit_frobenius(rank.base._rank2_matrix(a, ta, m, tb)), obs)
    assert rank._weighted_rank2(a, ta, m, tb, obs, obj.variances) is None
    assert list(rank.rankings(b, rank.VARIANT, time.monotonic() + 10)) == list(rank.rankings(b, rank.CONTROL, time.monotonic() + 10))


@pytest.mark.parametrize('invalid', (np.inf, np.nan))
def test_bad_weights_fail_closed(invalid):
    batch, p = synthetic()
    a, _, b, _, obs = normalized(batch, p)
    v = np.ones(obs.m)
    v[1] = invalid
    with pytest.raises(ValueError, match='Invalid covariance ranking weights'):
        rank._weighted_design(a, b, obs, v)


@pytest.mark.parametrize('arm', rank.ARMS)
def test_expired_deadline_is_a_solver_failure_not_a_candidate(arm):
    batch, _ = synthetic()
    pred, costs = rank.solve(batch, arm, deadline=time.monotonic())
    assert costs == []
    assert pred['reason_codes'] == ['SOLVER_TIMEOUT', 'NO_FEASIBLE_CANDIDATE']
    assert pred['diagnostics']['mappings_started'] == 0 and pred['state'] == 'undetermined'


def test_frozen_control_and_shared_fitter_agree():
    import run_v4_rank_cov_dev as run

    batch, decision = admit(raw_view())
    assert decision['admitted']
    original = rank.base.solve(batch, rank.CONTROL)
    c, x = (rank.solve(batch, a) for a in rank.ARMS)
    assert run._same_control(original, c[0]) and not x[0]['diagnostics']['timed_out']
    assert run.check_shared(*({'prediction': p, 'rank_costs_lexicographic': costs} for p, costs in (c, x))) > 0


def test_rank_ties_use_lex_order_not_iteration_order(monkeypatch):
    from itertools import permutations

    batch, _ = synthetic()
    choices = list(permutations(range(len(batch.ids_a))))
    monkeypatch.setattr(rank, 'rankings', lambda *_: ((1., p) for p in reversed(choices)))
    monkeypatch.setattr(rank.base, '_fit_mapping', lambda *_: None)
    p, _ = rank.solve(batch, rank.VARIANT)
    assert [tuple(row['mapping_columns']) for row in p['diagnostics']['ranked_beam']] == choices[:32]
    assert p['state'] == 'undetermined' and p['reason_codes'] == ['NO_FEASIBLE_CANDIDATE']


def test_refinement_timeout_retains_rank_and_failure_status(monkeypatch):
    batch, _ = synthetic()

    def stop(*_):
        raise rank.base.v1.DeadlineExceeded

    monkeypatch.setattr(rank.base, '_fit_mapping', stop)
    p, costs = rank.solve(batch, rank.VARIANT)
    d = p['diagnostics']
    assert len(costs) == math.factorial(6) and len(d['ranked_beam']) == 32
    assert d['timed_out'] and d['last_phase'] == 'refinement'
    assert d['mappings_started'] == 1 and d['mappings_completed'] == 0


def test_actual_isolated_worker_and_unsupported_input(tmp_path, monkeypatch):
    import shutil
    import run_v4_rank_cov_dev as run

    if shutil.which('bwrap') is None:
        pytest.skip('requires bwrap')
    monkeypatch.setattr(run, 'RUN', tmp_path)
    app = tmp_path / 'app'
    for rel in run.APP:
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run.ROOT / rel, p)
    batch, _ = admit(raw_view())
    synthetic_case = SimpleNamespace(key='v4_train_control/' + batch.scene_id, sid=batch.scene_id, batch=batch, pred=None)
    arm = rank.VARIANT
    host = run.namespace_ids()
    run.run_arm(synthetic_case, arm, host)
    folder = run.arm_folder(synthetic_case, arm)
    (term, out), paths = run.read_arm(synthetic_case, arm, host)
    assert term['status'] == 'candidate', (folder / 'worker.log').read_text()
    assert out['isolation']['unavailable']['/eval'] and len(paths) == 5
    refused = SimpleNamespace(key='v4_train_control/S0002', sid='S0002', batch=None)
    run.run_arm(refused, arm, host)
    (term, out), paths = run.read_arm(refused, arm, host)
    assert term['status'] == 'not_admitted' and out is None and len(paths) == 1


def test_worker_failure_has_a_terminal_and_no_prediction(tmp_path, monkeypatch):
    import run_v4_rank_cov_dev as run

    batch, _ = admit(raw_view())
    case = SimpleNamespace(key='v4_train_control/' + batch.scene_id, sid=batch.scene_id, batch=batch)
    monkeypatch.setattr(run, 'RUN', tmp_path)
    monkeypatch.setattr(run, 'command', lambda *_: ['/usr/bin/false'])
    run.run_arm(case, rank.VARIANT, {})
    (term, out), paths = run.read_arm(case, rank.VARIANT, {})
    assert term['status'] == 'worker_error' and term['exit_code'] == 1 and out is None and len(paths) == 4


@pytest.mark.parametrize('broken', ('missing', 'tampered', 'incomplete'))
def test_evaluator_never_reaches_labels_without_verified_lock(tmp_path, monkeypatch, broken):
    import run_v4_rank_cov_dev as run

    monkeypatch.setattr(run, 'RUN', tmp_path)
    monkeypatch.setattr(run, 'labels_for', lambda *_: pytest.fail('Labels reached despite invalid lock'))
    if broken == 'tampered':
        (tmp_path / 'artifact.json').write_text('{}')
        run.dump(tmp_path / run.LOCK, {'files_sha256': {'artifact.json': 'a' * 64}})
    elif broken == 'incomplete':
        run.dump(tmp_path / run.LOCK, {'files_sha256': {}})
        monkeypatch.setattr(run, 'collect', lambda _: ({'files_sha256': {}, 'roster': ['case']}, {}))
    with pytest.raises((FileNotFoundError, ValueError)):
        run.evaluate([])


@pytest.mark.parametrize('changes,expected', (
    ({}, ['NO_NET_WHOLE_SCENE_GAIN']),
    ({'gains_scene_exact': ['S1']}, []),
    ({'gains_scene_exact': ['S1', 'S2'], 'losses_scene_exact': ['S3']}, ['PRIOR_CORRECT_CASE_REGRESSED']),
    ({'gains_scene_exact': ['S1'], 'losses_anonymous': ['S2']}, ['PRIOR_CORRECT_CASE_REGRESSED']),
    ({'gains_scene_exact': ['S1'], 'fp_change': 1}, ['FP_INCREASED_IN_A_COHORT']),
    ({'gains_scene_exact': ['S1'], 'arms': {'variant': {'fates': {'solver_timeout': 1}}}}, ['PAIR_HAS_WORKER_OR_SOLVER_FAILURE']),
))
def test_predetermined_stop_rule_does_not_chase_one_metric(changes, expected):
    import run_v4_rank_cov_dev as run

    base = {'gains_scene_exact': [], 'losses_scene_exact': [], 'losses_anonymous': [], 'fp_change': 0,
            'arms': {arm: {'fates': {'selected': 1}} for arm in rank.ARMS}}
    got = run.decision({'train': base, 'dev': {**base, **changes}})
    assert got['reasons'] == expected and (got['status'] == 'STOP_VARIANT') == bool(expected)
    assert got['formal_rerun_or_promotion'] is False
