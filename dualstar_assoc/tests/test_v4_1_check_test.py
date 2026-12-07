"""Fixtures for separate custody roles, check gating, and test report arithmetic."""

from dataclasses import replace
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

import run_v4_1_check_test as runner
import v4_1_select_chain as chain
import v4_1_tail_score as score
from v4_1_select_inputs import Inputs, TRUTH_NAMES
from v4_1_select_score import read_role_truth
from v4_1_tail_scope import scoped_rows
from v4_candidate_artifacts import digest, load, write
from test_v4_1_select import SID, fixture, metadata, simulated_child


def row(n, success, *, sid=None, terminal=None):
    if terminal is None:
        terminal = 'candidate' if success else 'refused'
    return {'opaque_id': sid, 'n': n, 'baseline_km': 3.0, 'terminal': terminal, 'reason_codes': [], 'time_s': 1.0,
            'score': {'common_ids': list(range(n)), 'edges': {'TP': n if success else 0, 'FP': 0, 'FN': 0 if success else n},
                      'admitted': terminal == 'candidate', 'scene_exact': success, 'losses': None}}


def stats(role, x6=1, x8=2):
    return score.aggregate(role, [row(n, i < x) for n, x in ((6, x6), (8, x8)) for i in range(10)])


def test_scoped_manifests_are_disjoint_and_do_not_forward_seeds():
    data = metadata()
    check = scoped_rows('check', *data)
    test = scoped_rows('test', *data)
    assert len(check) == len(test) == 20 and set(check).isdisjoint(test)
    assert list(check) == [f'S{i:04d}' for i in (*range(10, 20), *range(40, 50))]
    assert list(test) == [f'S{i:04d}' for i in (*range(20, 30), *range(50, 60))]
    for rows in (check, test):
        assert [r['n'] for r in rows.values()] == [6] * 10 + [8] * 10
        for sid, item in rows.items():
            assert set(item) == {'n', 'baseline_km', 'public_sha256', 'truth_sha256'}
            assert all(p.startswith(sid + '/algorithm_input/') for p in item['public_sha256'])
    with pytest.raises(ValueError, match='check/test'):
        scoped_rows('select', *data)


@pytest.mark.parametrize('defect', ('cross_role_id', 'split', 'missing_leaf', 'digest'))
def test_full_inventory_binding_even_when_error_is_outside_the_released_role(defect):
    lineage, split, anon, all_files = metadata()
    if defect == 'cross_role_id':
        lineage['rows'][50]['opaque_id'] = lineage['rows'][10]['opaque_id']
    elif defect == 'split':
        split[52]['role'] = 'check'
    elif defect == 'missing_leaf':
        del all_files['private_truth/S0050/A_truth.npz']
    else:
        all_files['anonymous_stage/S0050/algorithm_input/B.npz'] = 'e' * 64
    with pytest.raises(ValueError):
        scoped_rows('check', lineage, split, anon, all_files)


@pytest.mark.parametrize('n6,n8,expected', [(1, 1, []), (1, 2, []), (10, 0, [8]), (0, 10, [6]), (0, 0, [6, 8])])
def test_check_has_two_predeclared_thresholds_not_a_pooled_rule(n6, n8, expected):
    result = score.check_decision(stats('check', n6, n8))
    assert result['passed'] == (expected == []) and result['below_minimum_strata'] == expected


def test_check_gate_rejects_a_changed_denominator():
    result = stats('check')
    result['design_strata']['8']['families'] = 9
    with pytest.raises(ValueError, match='stratum'):
        score.check_decision(result)


@pytest.mark.parametrize('defect', ('missing_check', 'failed_check', 'modified_check'))
def test_test_entry_does_not_even_resolve_test_scope_before_a_verified_pass(monkeypatch, tmp_path, defect):
    monkeypatch.setattr(runner, 'check_grant', lambda _: {'role': 'check', 'candidate_id': runner.METHOD})

    def verify(_):
        if defect != 'failed_check':
            raise FileNotFoundError('check not closed') if defect == 'missing_check' else ValueError('changed check ledger')
        return {'check_gate': {'passed': False}}

    monkeypatch.setattr(runner, 'verified_check', verify)
    monkeypatch.setattr(runner, 'RUNS', {'test': tmp_path / 'not-created'})
    monkeypatch.setattr(runner, 'custody_inputs', lambda *_: pytest.fail('Test custody scope requested before verified check'))
    monkeypatch.setattr(chain, 'run_role', lambda *_: pytest.fail('Launched before gate'))
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.execute_role('test-run', {})
    assert not (tmp_path / 'not-created').exists()


def test_good_check_issues_a_separate_test_grant_with_parent_digest(monkeypatch, tmp_path):
    p = tmp_path / 'check.json'
    write(p, {'committed': True})
    record = {'check_gate': {'passed': True}, 'prediction_lock_sha256': 'a' * 64}
    monkeypatch.setattr(runner, 'RECEIPTS', {'check': p})
    monkeypatch.setattr(runner, 'check_grant', lambda _: {'role': 'check'})
    monkeypatch.setattr(runner, 'verified_check', lambda _: record)
    doc = runner.grant_for('test', {})
    assert doc['role'] == 'test' and doc['status'] == 'TEST_LOCAL_ROLE_GRANT_AFTER_VERIFIED_CHECK'
    assert doc['check_receipt_sha256'] == digest(p) and doc['check_prediction_lock_sha256'] == 'a' * 64


@pytest.mark.parametrize('defect', ('no_lock', 'altered_lock', 'wrong_role'))
def test_locked_new_role_evaluator_keeps_labels_closed_on_bad_lock(monkeypatch, tmp_path, defect):
    r, data = fixture(tmp_path)
    inputs = replace(data, role='check')
    p = r / 'inputs.json'
    p.unlink()
    write(p, inputs.document())
    simulated_child(monkeypatch, r)
    chain.run_scene(r, inputs, SID, digest(r / 'grant.json'))
    if defect != 'no_lock':
        chain.seal_predictions(r, inputs)
    if defect == 'altered_lock':
        (r / 'cold' / SID / 'payload/result.pending').write_text('tampered')
    elif defect == 'wrong_role':
        inputs = replace(inputs, role='test')
    monkeypatch.setattr(score, 'read_g1_truth', lambda *_: pytest.fail('Opened truth without a valid role lock'))
    with pytest.raises((ValueError, FileNotFoundError)):
        score.evaluate_locked(r, inputs, 'score')
    assert not (r / 'score').exists()


@pytest.mark.parametrize('role', ('check', 'test'))
def test_formal_label_decoder_matches_select_for_the_same_g1_schema(role, tmp_path):
    private = tmp_path / 'truth'
    folder = private / SID
    folder.mkdir(parents=True)
    time = np.asarray(chain.TIMESTAMPS)
    f, n = len(time), 6
    K = np.array([[50., 0., 256.], [0., 50., 256.], [0., 0., 1.]])
    observer = np.tile([7e6, 0., 0.], (f, 1))
    targets = np.tile(np.c_[7e6 + 40 * np.arange(n), np.zeros(n), np.full(n, 300.)], (f, 1, 1))
    q = targets - observer[:, None, :]
    h = q @ K.T
    fields = {'time_s': time, 'target_id': np.arange(1, n + 1), 'visible_geometry': np.ones((f, n), dtype=bool),
              'uv_px': h[..., :2] / h[..., 2:], 'expected_e_on_sensor': np.full((f, n), 30.), 'nearest_visible_px': np.full((f, n), 20/3.),
              'observer_position_m': observer, 'observer_velocity_m_s': np.ones((f, 3)), 'target_position_m': targets,
              'target_velocity_m_s': np.ones((f, n, 3)), 'R_eci_to_camera': np.tile(np.eye(3), (f, 1, 1)), 'depth_m': q[..., 2],
              'exposure_node_time_s': time[:, None] + np.arange(-2, 3)*.02, 'exposure_weights': np.full(5, .2)}
    pins = {}
    for name, lo in zip(TRUTH_NAMES, (101, 201), strict=True):
        np.savez(folder / name, **fields, local_truth_track_id=lo + np.arange(n)[::-1])
        pins[name] = digest(folder / name)
    data = SimpleNamespace(timestamps_s=time)
    seq = SimpleNamespace(a=data, b=data, camera=SimpleNamespace(exposure_s=.1, width=512, height=512, intrinsics=K))
    inputs = Inputs(role, tmp_path / 'unused', private, {SID: {'n': n, 'truth_sha256': pins}})
    oracle = read_role_truth(replace(inputs, role='select'), SID, seq)
    result = score.read_g1_truth(inputs, SID, seq)
    for side in ('A', 'B'):
        assert result[side].geometry == oracle[side].geometry and result[side].target_ids == oracle[side].target_ids
    with pytest.raises(ValueError, match='outside this role'):
        score.read_g1_truth(inputs, 'S1234', seq)
    pins[TRUTH_NAMES[-1]] = 'f' * 64
    with pytest.raises(ValueError, match='label changed'):
        score.read_g1_truth(inputs, SID, seq)


@pytest.mark.parametrize('w', range(11))
def test_registered_stratified_failure_upper_inverts_025(w):
    bound = score.upper_failure(w, 10)
    if w == 10:
        assert bound == 1.
    else:
        assert sum(comb(10, k) * bound**k * (1-bound)**(10-k) for k in range(w+1)) == pytest.approx(.025, abs=1e-12)
    if w == 0:
        assert bound == pytest.approx(1 - .025**.1)


def test_uncertainty_is_test_only_conditional_and_never_pooled():
    result = stats('test', 2, 7)
    a = score.test_uncertainty(result, True)
    assert a['equal_weight_upper'] == (score.upper_failure(8, 10) + score.upper_failure(3, 10))/2
    assert a['estimand'] == 'scene_exact_failure_not_confirmation_risk'
    assert score.test_uncertainty(result, False)['equal_weight_upper'] is None
    result['all']['terminal_counts']['wall_timeout'] = 1
    assert score.test_uncertainty(result, True)['equal_weight_upper'] is None
    with pytest.raises(ValueError, match='formal role'):
        score.test_uncertainty(stats('check'), True)


def fake_checked_completion(root, monkeypatch, *, same_pid):
    ids = tuple(f'S{i:04d}' for i in range(20))
    r, data = fixture(root, ids)
    p = r / 'inputs.json'
    p.unlink()
    inputs = replace(data, role='check', rows={sid: {**item, 'n': 6 if i < 10 else 8, 'baseline_km': 3.0}
                                               for i, (sid, item) in enumerate(data.rows.items())})
    write(p, inputs.document())
    ctx = {'screen': 'test.screen', 'uid': 99, 'pid': 101, 'external_release': False}
    (r / 'launch.json').unlink()
    write(r / 'launch.json', ctx)
    grant_sha = digest(r / 'grant.json')
    rows = []
    for sid, item in inputs.rows.items():
        cold = r / 'cold' / sid
        (cold / 'payload').mkdir(parents=True)
        (cold / 'worker.log').write_text('fixture only')
        x = row(item['n'], sid in ('S0000', 'S0010', 'S0011'), sid=sid)
        rows.append(x)
        write(cold / 'terminal.json', {'opaque_id': sid, 'status': x['terminal'], 'start_to_verified_commit_s': 1.0})
        write(cold / 'input_contact.json', {**ctx, **chain.public_access(r, inputs, sid, grant_sha)})
    lock = chain.seal_predictions(r, inputs)
    write(r / 'role_wall.json', {'prediction_lock_sha256': lock, 'start_to_prediction_lock_s': 21.0})
    eval_doc = {'prediction_lock_sha256': lock, 'rows': rows, 'aggregate': score.aggregate('check', rows)}
    for phase, pid in [('score', 102), ('replay', 102 if same_pid else 103)]:
        out = r / phase
        out.mkdir(mode=0o700)
        auth = {**ctx, 'pid': pid}
        write(out / 'authorization.json', {**auth, **score.score_authorization(r, inputs, phase, lock)})
        for i, sid in enumerate(ids, 1):
            write(out / f'contact_{i:03}.json', {**auth, **score.label_contact(inputs, sid, phase, lock, i)})
        write(out / 'evaluation.json', eval_doc)
        write(out / 'wall.json', {'lock_verification_and_scoring_s': .5})
    monkeypatch.setattr(runner.select, 'bind_run', lambda *_: None)
    monkeypatch.setattr(runner, 'RUNS', {'check': r})
    monkeypatch.setattr(runner, 'REG', r / 'registration.json')
    return r, inputs


@pytest.mark.parametrize('defect', (None, 'same_pid', 'missing_contact', 'changed_replay', 'changed_terminal'))
def test_check_completion_requires_two_consistent_ordered_contact_ledgers(defect, tmp_path, monkeypatch):
    r, inputs = fake_checked_completion(tmp_path, monkeypatch, same_pid=defect == 'same_pid')
    if defect == 'missing_contact':
        (r / 'replay/contact_020.json').unlink()
    elif defect == 'changed_replay':
        p = r / 'replay/evaluation.json'
        data = load(p)
        data['rows'][0]['score']['edges']['FP'] += 1
        data['aggregate'] = score.aggregate('check', data['rows'])
        p.unlink()
        write(p, data)
    elif defect == 'changed_terminal':
        p = r / 'cold/S0000/terminal.json'
        with p.open('a') as stream:
            stream.write('\n')
    if defect is None:
        receipt = runner.make_receipt('check', {}, {}, inputs)
        assert receipt['check_gate']['passed'] and receipt['contact_counts']['locked_replay_labels'] == 20
        assert receipt['test_payload_authorized_by_this_receipt_alone'] is False
    else:
        with pytest.raises(ValueError):
            runner.make_receipt('check', {}, {}, inputs)
