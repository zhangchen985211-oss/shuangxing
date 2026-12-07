"""Generation wiring tests; no rendering, sampling, or dataset access."""

from collections import Counter
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

import v4_static_pose_append_generation_20261126 as app
from v4_1_batch import Catalog, COORDINATES


def test_contract_keeps_rendering_design_and_repeats_exact_schedule():
    expected = [list(a) for a in ('CUM', 'CMU', 'UCM', 'UMC', 'MCU', 'MUC', 'CUM', 'MUC')]
    actual = app.contract()
    assert Counter((n, b) for n, _, b in app.SLOTS) == {(6, .3): 8, (6, 3.): 8, (8, .3): 8, (8, 3.): 8}
    assert actual['arms_in_slot_order'] == expected * 4
    assert actual['batch_id'] == '20261126_v4_static_pose_append_v1'
    assert actual['namespace'] == 'shuangxing/v4/fresh-dev/static-pose-append/v1'
    assert actual['no_replacement'] is True
    assert app.KNOWN == app.factorial.KNOWN + len(app.SLOTS) == 268
    inherited = {k: v for k, v in actual.items() if k not in ('arms_in_slot_order', 'batch_id', 'namespace')}
    assert all(app.factorial.contract()[k] == v for k, v in inherited.items())


def test_catalog_appends_four_arm_ids_and_streams_under_its_frozen_identity(monkeypatch):
    parent = Catalog(({},) * 236, frozenset({'S0000'}), (10,), (20,), {})
    rows = [{'opaque_id': f'S{i:04d}', 'seeds': {d: 100 * i + j for j, d in enumerate(app.cu.DOMAINS)}}
            for i in range(1, 33)]
    checks = {'known_families': 236, 'new_families': 32, 'no_replacement': True}
    receipt = {'status': app.cu.STATUS, 'batch_id': app.factorial.ID, 'families': 32, 'frames': 3904,
               'dedup': checks, 'registration_sha256': app.FACTORIAL_PINS['generation_registration.json'],
               'formal_payload_scores_or_key_mounted': False, 'unknown_history_excluded': False, **app.cu.FLAGS}
    lineage = {'batch_id': app.factorial.ID, 'namespace': app.factorial.NAMESPACE, 'coordinates': COORDINATES,
               'rows': rows, 'opaque_id_seed': 30, 'checks': checks}

    def pinned(path, expected):
        assert (path, expected) == (app.cu.FROZEN / app.FACTORIAL_RECEIPT,
                                   app.FACTORIAL_PINS['generation_receipt.json'])
        return json.dumps(receipt).encode()

    def replay(known, new_rows, id_seed):
        assert known is parent and new_rows == tuple(rows) and id_seed == 30
        assert (app.cu.BATCH, app.cu.NAMESPACE, app.cu.SLOTS) == (app.factorial.ID, app.factorial.NAMESPACE, app.SLOTS)
        return checks

    initial_batch = app.cu.BATCH
    monkeypatch.setattr(app.factorial, '_known', lambda design: parent)
    monkeypatch.setattr(app.cu.catalog_audit, 'pinned', pinned)
    monkeypatch.setattr(app.cu, '_require_private_mount', lambda *args: None)
    monkeypatch.setattr(app.cu.cu_catalog, '_read_lineage', lambda *args: lineage)
    monkeypatch.setattr(app.cu, '_check_plan', replay)
    result = app._known(object())
    assert len(result.rows) == 268 and result.rows[236:] == tuple(rows)
    assert result.reserved_ids == parent.reserved_ids | {row['opaque_id'] for row in rows}
    assert result.seeds == (*parent.seeds, 30, *(row['seeds'][d] for row in rows for d in app.cu.DOMAINS))
    assert result.forbidden_root_values == parent.forbidden_root_values
    assert app.cu.BATCH == initial_batch
    receipt['dedup'] = {**checks, 'no_replacement': False}
    with pytest.raises(ValueError, match='Generation receipt differs'):
        app._known(object())


def test_worker_commands_target_snapshot_and_mount_only_allowed_metadata(monkeypatch):
    snapshot, stage = Path('/test_snapshot'), Path('/test_stage')
    inherited_app = app.gen.APP
    assert app.gen is app.factorial.gen is app.factorial.prev.gen

    smoke = app._command(snapshot, 'smoke')
    assert smoke[-3:] == [f'/frozen/{app.APP}', '--worker', 'smoke']
    assert smoke[smoke.index('PYTHONPATH') + 1] == '/frozen/scripts:/frozen/package:/frozen/legacy/src'
    assert not any('provenance' in arg or '/private/' in arg for arg in smoke)

    # Intercept all predecessor file probes. Construct the command, never run it.
    with monkeypatch.context() as mp:
        def fake_lstat(path):
            assert path.name in ('generation_qa.json', 'lineage.json') and path.parent.name == 'private'
            return SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_nlink=1)

        mp.setattr(Path, 'lstat', fake_lstat)
        mp.setattr(Path, 'is_file', lambda path: bool(fake_lstat(path)))
        mp.setattr(Path, 'resolve', lambda path: path)
        command = app._command(snapshot, 'verify', stage)
    assert command[-3:] == [f'/frozen/{app.APP}', '--worker', 'verify']
    assert command[command.index(str(stage)) - 1:command.index(str(stage)) + 2] == [
        '--ro-bind', str(stage), str(app.cu.NEW_STAGE)]
    mounts = [(command[i + 1], command[i + 2]) for i, arg in enumerate(command)
              if arg == '--ro-bind' and '/private/' in command[i + 1]]
    assert len(mounts) == 14 and all(Path(a).name == Path(b).name in ('generation_qa.json', 'lineage.json')
                                     for a, b in mounts)
    assert {src for src, dst in mounts if Path(dst).parent == app.FACTORIAL_META} == {
        str(app.factorial.DATA / 'private' / name) for name in ('generation_qa.json', 'lineage.json')}
    assert app.gen.APP == inherited_app


def test_preflight_dispatches_both_checks_and_restores_generator_on_failure(monkeypatch):
    original = app.gen.ID, app.gen.APP, app.gen._command, app.gen._bound_inputs
    calls = []
    monkeypatch.setattr(app, 'PY', app.sys.executable)
    monkeypatch.setattr(app.gen, 'TemporaryDirectory', lambda **kw: _FakeDirectory())
    monkeypatch.setattr(app, '_inputs', lambda screen, **kw: ({}, {'contract': app.contract()}))
    monkeypatch.setattr(app.cu, '_snapshot', lambda path, sources, reg: None)
    monkeypatch.setattr(app, '_command', lambda snapshot, mode: [mode])

    def run(args, **kwargs):
        assert app.gen.ID == app.ID and app.gen.APP == app.APP and app.gen.KNOWN_N == 268
        calls.extend(args)
        if args == ['smoke']:
            raise RuntimeError('stub renderer failure')

    monkeypatch.setattr(app.gen.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='stub renderer failure'):
        app.preflight()
    assert calls == ['catalog', 'smoke']
    assert (app.gen.ID, app.gen.APP, app.gen._command, app.gen._bound_inputs) == original


class _FakeDirectory:
    def __enter__(self):
        return '/test_snapshot_parent'

    def __exit__(self, *args):
        return False


def test_generate_binds_registered_adapter_and_validates_returned_commitment(monkeypatch):
    inherited = app.gen.ID, app.gen.APP, app.gen.KNOWN_N, app.gen._known
    experiment = {'protocol_sha256': 'protocol', 'generation_contract': app.contract()}
    preflight = {'catalog': 'verified', 'renderer': 'verified'}
    receipt = {'status': app.cu.STATUS, 'batch_id': app.ID, 'families': 32, 'frames': 3904,
               'dedup': {'known_families': 268, 'new_families': 32, 'no_replacement': True},
               'formal_payload_scores_or_key_mounted': False, 'unknown_history_excluded': False,
               **app.cu.FLAGS}

    def generate(bound_experiment, bound_preflight):
        assert app.gen.ID == app.ID and app.gen.APP == app.APP and app.gen.KNOWN_N == 268
        assert app.gen._known is app._known
        assert (bound_experiment, bound_preflight) == (experiment, preflight)
        return receipt

    monkeypatch.setattr(app.gen, 'generate', generate)
    assert app.generate(experiment, preflight) is receipt
    assert (app.gen.ID, app.gen.APP, app.gen.KNOWN_N, app.gen._known) == inherited

    receipt['dedup'] = {**receipt['dedup'], 'no_replacement': False}
    with pytest.raises(ValueError, match='Generation receipt differs'):
        app.generate(experiment, preflight)
    assert (app.gen.ID, app.gen.APP, app.gen.KNOWN_N, app.gen._known) == inherited
