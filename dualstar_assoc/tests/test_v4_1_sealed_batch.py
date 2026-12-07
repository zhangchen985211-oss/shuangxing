"""Contracts for G1 production planning without using actual batch entropy/data."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import run_v4_1_sealed_batch as launch
import v4_1_batch as batch
from v4_candidate_artifacts import digest, load


KEY = b'public-test-material-not-a-run!!'


def _orbit(x):
    return [float(x), 0., 0., 0., 0., 0.]


def _catalog():
    old = {'reference_state': _orbit(0), 'observer_states': {'A': _orbit(20), 'B': _orbit(40)}, 'target_states': [_orbit(60)]}
    return batch.Catalog((old,), frozenset({'S0001'}), (17, 23), (1234,), {})


def _plan():
    assignment = batch.plan_split(KEY)
    # Verify all-pairs logic separately from the physical generator.
    rows = []
    for i, a in enumerate(assignment):
        x = (i + 1) * 1000
        n = a['n']
        rows.append({**a, 'opaque_id': f'S{i+100:04d}', 'reference_state': _orbit(x),
                     'observer_states': {'A': _orbit(x+20), 'B': _orbit(x+40)},
                     'target_states': [_orbit(x+60+j*20) for j in range(n)],
                     'seeds': {k: i*len(batch.SEED_DOMAINS)+1000+j for j, k in enumerate(batch.SEED_DOMAINS)}})
    return rows, (400, 401, 402)


def test_60_ordered_slots_and_per_stratum_roles():
    a = batch.plan_split(KEY)
    assert tuple((r['n'], r['index']) for r in a) == batch.SLOTS
    assert Counter((r['n'], r['role']) for r in a) == {(n, role): 10 for n in (6, 8) for role in ('select', 'check', 'test')}
    assert a == batch.plan_split(KEY)
    assert batch.commitment(a) != batch.commitment(a[::-1])


def test_wrong_split_never_reaches_geometry_even_with_matching_hash():
    a = batch.plan_split(KEY)[::-1]
    with pytest.raises(ValueError, match='Locked split differs'):
        batch.proposals(None, _catalog(), KEY, a, batch.commitment(a))


def test_locked_root_cannot_be_a_history_root():
    key = (1234).to_bytes(32, 'big')
    with pytest.raises(ValueError, match='Production root is not allowed'):
        a = batch.plan_split(key)
        batch.proposals(None, _catalog(), key, a, batch.commitment(a))


def test_proposed_opaque_ids_reproducible_and_use_all_effective_domains(monkeypatch):
    monkeypatch.setattr(batch, 'draw_elements', lambda n, *_: (np.ones(6), np.ones((n, 6))))
    monkeypatch.setattr(batch, 'state', lambda _design, el: el.tolist())
    c = SimpleNamespace(RE=1., AU=1., rtn=lambda *_: np.eye(3), unit=lambda x: x)
    design = SimpleNamespace(c=c, set_observers=lambda geo, *args: geo.update(cameras=dict.fromkeys(('A', 'B'), np.ones(6))))
    a = batch.plan_split(KEY)
    results, streams = batch.proposals(design, _catalog(), KEY, a, batch.commitment(a))
    rows = [r for r, _ in results]
    assert tuple((r['n'], r['index']) for r in rows) == batch.SLOTS
    assert len({r['opaque_id'] for r in rows}) == 60 and all(r['opaque_id'] != 'S0001' for r in rows)
    assert len(streams) == 3 and len({s for r in rows for s in r['seeds'].values()} | set(streams)) == 483
    assert {r['baseline_km'] for r in rows} == {0.3, 3.}
    assert batch.streams_for(rows[0], 'A').shot == rows[0]['seeds']['shot_a']
    with pytest.raises(ValueError, match='Unknown camera'):
        batch.streams_for(rows[0], 'C')
    assert rows == [r for r, _ in batch.proposals(design, _catalog(), KEY, a, batch.commitment(a))[0]]


def test_pair_coverage_and_simultaneous_position_velocity_tolerances():
    rows, streams = _plan()
    rows[-1]['target_states'][0] = [60., 0., 0., 0., 0., 0.011]
    a = batch.check_batch(_catalog(), rows, streams)
    assert a['archive_family_comparisons'] == 60 and a['within_batch_family_comparisons'] == 1770
    assert a['new_effective_streams'] == 483 and a['single_track_comparisons'] == 179370
    rows[-1]['target_states'][0][-1] = 0.01
    with pytest.raises(ValueError, match='Orbit conflict'):
        batch.check_batch(_catalog(), rows, streams)


def _new_conflict(rows):
    rows[-1]['target_states'][0] = rows[0]['observer_states']['B'].copy()


@pytest.mark.parametrize(('mutation', 'code'), [
    (lambda rows: rows.reverse(), 'slot coverage'),
    (lambda rows: rows[0].update(role='invalid'), 'Role or stratum'),
    (lambda rows: rows[-1].update(opaque_id='S0001'), 'opaque ID collision'),
    (lambda rows: rows[-1]['seeds'].update(shot_a=23), 'PCG64 stream conflict'),
    (lambda rows: rows[-1]['seeds'].update(read_b=rows[0]['seeds']['shot_a']), 'PCG64 stream conflict'),
    (lambda rows: rows[-1]['seeds'].update(bogus=rows[-1]['seeds'].pop('shot_a')), 'effective stream domain'),
    (_new_conflict, 'Orbit conflict'),
    (lambda rows: rows[-1]['target_states'][0].__setitem__(0, float('nan')), 'Invalid ECI/SI state'),
])
def test_pinpointed_fail_closed_conflicts(mutation, code):
    rows, streams = _plan()
    mutation(rows)
    with pytest.raises(ValueError, match=code):
        batch.check_batch(_catalog(), rows, streams)


def test_production_mount_lists_are_role_scoped(tmp_path):
    a = tmp_path / 'attempt'
    a.mkdir()
    (a / 'bundle').mkdir()
    m = {mode: launch.command(a, mode) for mode in ('catalog', 'generate', 'verify')}
    assert all('--unshare-all' in cmd and '--clearenv' in cmd and '--cap-drop' in cmd for cmd in m.values())
    assert all('/output' not in cmd and '/input' not in cmd and str(launch.SOURCE_DIR) not in cmd for cmd in m.values())
    assert '/stage' not in m['catalog'] and '/events' not in m['catalog'] and '/approval.json' not in m['catalog']
    assert m['generate'][m['generate'].index('/stage')-2] == '--bind'
    assert m['generate'][m['generate'].index('/approval.json')-2] == '--ro-bind'
    assert all(cmd.index('/approval.json') < cmd.index('--remount-ro') for cmd in (m['generate'], m['verify']))
    assert m['verify'][m['verify'].index('/stage')-2:m['verify'].index('/stage')] == ['--ro-bind', str(a / 'bundle')]
    assert '--bind' not in m['verify']


def test_project_allocation_probe_is_exclusive_removable_and_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, 'PAYLOAD_BUDGET', 2**20)
    probe = tmp_path / '.bounded_allocation_probe'
    probe.write_bytes(b'do not modify this file')
    with pytest.raises(FileExistsError):
        launch.allocation_probe(tmp_path)
    assert probe.read_bytes() == b'do not modify this file'
    probe.unlink()
    assert launch.allocation_probe(tmp_path) == 2**20
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fail_mode', ('catalog', 'generate', 'verify'))
def test_failed_batch_cannot_redraw_or_publish(tmp_path, monkeypatch, fail_mode):
    data = tmp_path / 'data'
    data.mkdir()
    parent = data / 'private'
    attempt = parent / 'attempt'
    monkeypatch.setattr(launch, 'ROOT', tmp_path)
    spec = tmp_path / 'registration.json'
    receipt = tmp_path / 'public.json'
    launch.dump(spec, {'frozen': True})
    monkeypatch.setenv('STY', '0.' + launch.NAME)
    for name, value in {'PARENT': parent, 'ATTEMPT': attempt, 'SPEC_LOCK': spec, 'PUBLIC_RECEIPT': receipt}.items():
        monkeypatch.setattr(launch, name, value)
    monkeypatch.setattr(launch, '_disk', lambda: {})
    monkeypatch.setattr(launch, 'snapshot', lambda path, reg: path.mkdir())
    monkeypatch.setattr(launch, 'allocation_probe', lambda _: launch.PAYLOAD_BUDGET)
    calls = []

    def process(path, mode, _seconds):
        calls.append(mode)
        if mode == fail_mode:
            raise ValueError('intentional stop')
        if mode == 'catalog':
            summary = path / 'catalog_fixture.json'
            launch.dump(summary, {'legacy_control_families': 50, 'consumed_dev_families': 2, 'legacy_manifest_rows_replayed': 400,
                                  'legacy_payloads_opened': False})
            return summary, {}
        seed_permission = load(path / 'pre_seed_checks.json')
        assert seed_permission['generation_authorized'] and seed_permission['registration_sha256'] == digest(spec)
        return None, {}

    monkeypatch.setattr(launch, '_process', process)
    with pytest.raises(ValueError, match='intentional stop'):
        launch.run({})
    assert calls[-1] == fail_mode and not receipt.exists() and not (attempt / 'bundle').exists()
    failure = attempt / 'attempt_failed.json'
    assert load(failure)['phase'] == fail_mode
    before = digest(failure)
    prior_calls = deepcopy(calls)
    with pytest.raises(FileExistsError):
        launch.run({})
    assert calls == prior_calls and digest(failure) == before
