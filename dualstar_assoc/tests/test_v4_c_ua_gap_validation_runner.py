from copy import deepcopy
from hashlib import sha256
import os

import pytest

import run_v4_c_ua_gap_validation_20261130 as runner


def _record_bytes():
    return runner.artifacts._bytes({'batch_id': runner.ID, 'namespace': runner.NAMESPACE, 'execution_ready': False})


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    run = tmp_path / 'runs' / f'20261130_{runner.ID}'
    data = tmp_path / 'data/v4_fresh_dev' / runner.ID
    stage = data.with_name(f'.{runner.ID}.incomplete')
    public = data / 'payload/anonymous_stage'
    run.mkdir(parents=True, mode=0o700)
    for module in (runner, runner.generation, runner.protocol):
        for key, value in {'ROOT': tmp_path, 'RUN': run, 'DATA': data}.items():
            monkeypatch.setattr(module, key, value)
    for module in (runner, runner.generation):
        monkeypatch.setattr(module, 'STAGE', stage)
        monkeypatch.setattr(module, 'PUBLIC', public)
    for name in ('SMOKE', 'GEN_CHECK', 'PRECHECK', 'PRESAMPLING', 'PRED', 'REG', 'RAW_VERIFY', 'POLICY_LOCK', 'SCORE'):
        monkeypatch.setattr(runner, name, run / getattr(runner, name).name)
    monkeypatch.setattr(runner.generation, 'require_host', lambda **_: None)
    record = _record_bytes()
    pin = sha256(record).hexdigest()
    (run / 'registration.json').write_bytes(record)
    (run / 'registration.sha256').write_bytes(f'{pin}  registration.json\n'.encode('ascii'))
    monkeypatch.setattr(runner, 'PROTOCOL_REGISTRATION_SHA', pin)
    return run


def test_execution_contract_reuses_read_only_evidence_with_new_identity(monkeypatch):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        monkeypatch.setenv(key, '1')
    if runner.sys.executable != runner.generation.PY:
        pytest.skip('The real contract requires the registered shuangxing interpreter')
    old = runner.parent
    pin = runner.protocol.PINS[runner.PARENT_REG]
    exp = runner.execution_contract()
    assert runner.digest(runner.ROOT / runner.PARENT_REG) == pin
    assert exp['batch_id'] == runner.ID != old.ID
    assert exp['namespace'] == runner.NAMESPACE != runner.generation.prior.NAMESPACE
    assert exp['known_exclusion_families'] == 476
    assert exp['tasks'] == 64 and exp['families'] == 32
    assert exp['paths']['run'] == runner._rel(runner.RUN)
    assert exp['paths']['stage'] == runner._rel(runner.STAGE)
    assert exp['paths']['data'] == runner._rel(runner.DATA)
    assert exp['generation_contract'] == runner.generation.contract()
    assert exp['policy']['source_sha256'] == runner.digest(runner.ROOT / runner.POLICY_SOURCE)
    changed = {**exp, 'namespace': runner.generation.prior.NAMESPACE}
    with pytest.raises(ValueError, match='Caller contract differs'):
        runner._checked_experiment(changed)


def test_first_preflight_lock_is_private_never_created_by_read_or_foreign_path(isolated):
    lock = isolated / runner.bridge.EXECUTION_LOCK
    before = {p.name: p.read_bytes() for p in isolated.iterdir()}
    with pytest.raises(ValueError, match='Missing execution lock'):
        with runner.batch_guard(isolated, write=False):
            pytest.fail('read-only guard unexpectedly succeeded')
    assert not lock.exists()
    with pytest.raises(ValueError, match='foreign path'):
        with runner.batch_guard(runner.parent.RUN, write=True, create=True):
            pytest.fail('historical path unexpectedly accepted')
    with runner.batch_guard(isolated, write=True, create=True):
        assert lock.stat().st_mode & 0o777 == 0o600
        with pytest.raises(BlockingIOError):
            with runner.batch_guard(isolated, write=False):
                pytest.fail('shared lock concurrently acquired')
    with runner.batch_guard(isolated, write=False):
        assert len(lock.read_bytes()) == 0
    assert {p.name: p.read_bytes() for p in isolated.iterdir() if p != lock} == before


@pytest.mark.parametrize('problem', ('pending', 'bad_sidecar', 'aliased_lock'))
def test_first_preflight_rejects_ambiguous_initial_state(isolated, problem):
    if problem == 'pending':
        (isolated / 'presampling_registration.json.pending').touch()
    elif problem == 'bad_sidecar':
        (isolated / 'registration.sha256').write_text('altered')
    else:
        (isolated / runner.bridge.EXECUTION_LOCK).symlink_to(isolated / 'missing')
    before = set(p.name for p in isolated.iterdir())
    with pytest.raises(ValueError):
        with runner.batch_guard(isolated, write=True, create=True):
            pytest.fail('ambiguous lock bootstrap passed')
    assert set(p.name for p in isolated.iterdir()) == before


def test_generator_cannot_reach_sampling_without_a_committed_presampling_registration(isolated, monkeypatch):
    monkeypatch.setattr(runner, 'execution_contract', lambda: {'kind': 'fixture'})
    with runner.batch_guard(isolated, write=True, create=True):
        pass
    monkeypatch.setattr(runner.generation, '_inputs', lambda *a, **k: pytest.fail('reached generation inputs'))
    monkeypatch.setattr(runner, '_verified_preflight', lambda *a: pytest.fail('reached preflight replay without registration'))
    with pytest.raises(ValueError, match='Missing G28 presampling registration'):
        runner.generation.generate({'kind': 'fixture'}, {})
    assert not os.path.lexists(runner.DATA) and not os.path.lexists(runner.STAGE)


def test_presampling_replays_exact_pins_and_rejects_tampered_contract(isolated, monkeypatch):
    exp = {'tasks': 64}
    runner.publish(runner.GEN_CHECK, {'rows': 476})
    gate = {'generation_probes_sha256': runner.digest(runner.GEN_CHECK)}
    runner.publish(runner.PRECHECK, gate)
    value = runner._presampling_value(exp, gate)
    runner.publish(runner.PRESAMPLING, value)
    monkeypatch.setattr(runner, '_verified_preflight', lambda _: gate)
    observed, pins, replayed = runner._verified_presampling(exp)
    assert observed == exp and replayed == gate
    assert pins == {p.name: runner.digest(p) for p in (runner.GEN_CHECK, runner.PRECHECK, runner.PRESAMPLING)}
    with pytest.raises(ValueError, match='differs from replay'):
        runner._verified_presampling({'tasks': 32})


def test_attempted_public_task_cannot_be_relaunched(isolated, monkeypatch):
    run = runner.PRED
    (run / 'starts').mkdir(parents=True)
    (run / 'checkpoints').mkdir()
    task = {'ordinal': 1, 'arm': 'UA', 'opaque_id': 'S0001'}
    calls = []

    def interrupted(*_):
        calls.append(task)
        raise RuntimeError('fixture interrupted')

    monkeypatch.setattr(runner.executor, '_run_scene', interrupted)
    with pytest.raises(RuntimeError, match='fixture interrupted'):
        runner._once(run, {}, None, task)
    with pytest.raises(ValueError, match='will not rerun'):
        runner._once(run, {}, None, task)
    assert calls == [task]


@pytest.fixture
def public_lock(isolated, monkeypatch):
    reg = {'roster': ['S0001', 'S0002'], 'presampling_sha256': 'a' * 64}
    report = {'batch_id': runner.ID, 'presampling_sha256': 'a' * 64, 'prediction_lock_sha256': 'b' * 64,
              'prediction_registration_sha256': 'c' * 64}
    exp = {'protocol_sha256': 'd' * 64, 'protocol_registration_sha256': 'e' * 64, 'policy': {'source_sha256': 'f' * 64}}
    ua = {'S0001': ({'status': 'candidate', 'opaque_id': 'S0001', 'arm': 'UA'},
                   {'prediction': {'state': 'candidate_only', 'top2_gap': 27.5}}),
          'S0002': ({'status': 'undetermined', 'opaque_id': 'S0002', 'arm': 'UA'},
                   {'prediction': {'state': 'undetermined', 'top2_gap': None}})}
    monkeypatch.setattr(runner, '_locked_raw', lambda _: (reg, {}, {'UA': ua}, report))
    monkeypatch.setattr(runner.executor, '_run_scene', lambda *a, **k: pytest.fail('policy re-executed solver'))
    return exp, reg, ua, report


def test_policy_lock_replay_uses_only_verified_raw_ua_and_ignores_non_candidate_gap(public_lock):
    exp, reg, ua, report = public_lock
    lock = runner._policy_value(exp, reg, ua, report)
    assert lock['counts']['shadow_refused'] == 1
    assert lock['registration_sha256'] == report['presampling_sha256']
    assert lock['raw_prediction_lock_sha256'] == report['prediction_lock_sha256']
    assert lock['policy_source_sha256'] == exp['policy']['source_sha256']
    assert lock['protocol_sha256'] == exp['protocol_sha256']
    assert lock['rows'][1]['policy_terminal'] == 'undetermined'
    runner.publish(runner.RAW_VERIFY, report)
    runner.publish(runner.POLICY_LOCK, lock)
    assert runner.locked(exp)[2] == lock


def test_policy_rejects_self_consistent_but_fabricated_rows(public_lock):
    exp, reg, ua, report = public_lock
    changed = deepcopy(ua)
    changed['S0001'][1]['prediction']['top2_gap'] = 29.0
    runner.publish(runner.RAW_VERIFY, report)
    runner.publish(runner.POLICY_LOCK, runner._policy_value(exp, reg, changed, report))
    with pytest.raises(ValueError, match='differs from verified raw UA'):
        runner.locked(exp)


def test_missing_or_invalid_candidate_gap_fails_policy_integrity(public_lock):
    exp, reg, ua, report = public_lock
    del ua['S0001'][1]['prediction']['top2_gap']
    with pytest.raises(ValueError, match='invalid top2_gap'):
        runner._policy_value(exp, reg, ua, report)
