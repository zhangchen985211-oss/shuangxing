"""Generation wiring only: synthetic commitments, no worker or sampling calls."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
from types import SimpleNamespace

import pytest

import v4_ua_bridge_pair_generation as pair
from v4_1_batch import Catalog, COORDINATES


cu, gen, affine = pair.cu, pair.gen, pair.previous
META_FILES = ('generation_qa.json', 'lineage.json')


def _hash(blob):
    return sha256(blob).hexdigest()


def _write(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    path.chmod(0o600)
    return _hash(blob)


def _receipt(registration_sha256):
    return {'status': cu.STATUS, 'batch_id': affine.ID, 'families': 16, 'frames': 1952,
            'registration_sha256': registration_sha256, 'formal_payload_scores_or_key_mounted': False,
            'unknown_history_excluded': False, **cu.FLAGS,
            'dedup': {'known_families': 380, 'new_families': 16, 'no_replacement': True,
                      'recorded_id_conflicts': 0, 'stream_conflicts': 0, 'orbit_conflicts': 0}}


def test_contract_keeps_all_render_slots_and_changes_only_identity_and_arm_order():
    slots = tuple((n, i, .3 if i < 4 else 3.) for n in (6, 8) for i in range(8))
    assert pair.SLOTS == affine.SLOTS == slots
    assert pair.KNOWN == affine.KNOWN + len(slots) == 396
    contract = pair.contract()
    assert contract == {**affine.contract(), 'batch_id': 'v4_ua_bridge_pair_v1',
                        'namespace': 'shuangxing/v4/fresh-dev/ua-adjacent-bridge-pair/v1',
                        'arms_in_slot_order': [['UA', 'UAB'], ['UAB', 'UA']] * 8}
    assert contract['slots'] == [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in slots]
    assert contract['no_replacement'] is True and contract['observation_or_score_based_sampling'] is False
    assert 'observation_stratification' not in contract
    assert pair.SCREEN == 'shuangxing_v4_ua_bridge_pair_v1_guarded_v2'
    assert pair.RUN.name == 'v4_ua_bridge_pair_v1_guarded_v2'
    assert pair.STAGE != pair.DATA and pair.PUBLIC == pair.DATA / 'payload/anonymous_stage'


@pytest.fixture
def commitments(tmp_path, monkeypatch):
    """Real hash checks over a small synthetic live tree and parent snapshot."""
    run = tmp_path / 'runs' / affine.ID
    snapshot = run / 'generation_snapshot'
    monkeypatch.setattr(pair, 'ROOT', tmp_path)
    monkeypatch.setattr(affine, 'RUN', run)
    uf = affine.previous
    full, append = uf.prior, uf.prior.prior
    factorial = append.factorial
    frozen = {}
    for module in (affine, uf, full, append, factorial, factorial.prev, gen, cu, cu.catalog_audit, cu.renderer):
        name = f'scripts/{module.__name__}.py'
        monkeypatch.setattr(module, '__file__', str(tmp_path / name))
        blob = name.encode()
        frozen[name] = _write(tmp_path / name, blob)
        _write(snapshot / name, blob)
    registration = {'contract': affine.contract(), 'known_exclusion_families': 380,
                    'python': pair.sys.version, 'numpy': pair.version('numpy'),
                    'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
                    'frozen_sha256': frozen, 'worker_timeouts_s': {'catalog': 60, 'smoke': 60,
                                                                  'generation': 600, 'read_only_verifier': 120}}
    reg_blob = cu._bytes(registration)
    reg_file, receipt_file = run / 'generation_registration.json', run / 'generation_receipt.json'
    snapshot_reg = snapshot / cu.NEW_REGISTRATION.name
    reg_hash = _write(reg_file, reg_blob)
    _write(snapshot_reg, reg_blob)
    pins = {reg_file.name: reg_hash, receipt_file.name: _write(receipt_file, cu._bytes(_receipt(reg_hash)))}
    monkeypatch.setattr(pair, 'PINS', pins)
    experiment = {'generation_contract': pair.contract(),
                  'protocol_sha256': _write(tmp_path / pair.PROTOCOL, b'synthetic protocol'),
                  'source_sha256': {pair.APP: _write(tmp_path / pair.APP, b'synthetic adapter')}}
    return (experiment, frozen, {'registration': reg_file, 'receipt': receipt_file, 'snapshot_reg': snapshot_reg,
                                 'snapshot_source': snapshot / affine.APP, 'host_source': tmp_path / affine.APP})


def test_inputs_bind_ancestor_snapshot_protocol_experiment_and_preflight(commitments):
    experiment, frozen, _ = commitments
    preflight = {'summary_sha256': _hash(b'synthetic preflight receipt')}
    sources, reg = pair._inputs(pair.SCREEN, experiment=experiment, preflight=preflight)
    assert reg['contract'] == pair.contract() and reg['known_exclusion_families'] == 396
    assert reg['previous_generation_sha256'] == pair.PINS
    assert reg['full_source_catalog_coverage'] is False and reg['formal_payload_scores_or_key_mounted'] is False
    assert reg['experiment_contract'] == experiment and reg['engineering_preflight_sha256'] == preflight
    assert reg['frozen_sha256'] == {**frozen, pair.APP: experiment['source_sha256'][pair.APP],
                                   pair.PROTOCOL_SNAPSHOT: experiment['protocol_sha256'],
                                   pair.AFFINE_RECEIPT: pair.PINS['generation_receipt.json']}
    assert reg['frozen_sha256'] == {name: _hash(blob) for name, blob in sources.items()}


@pytest.mark.parametrize('defect', (None, 'extra_stdout', 'created_stage'))
def test_preflight_captures_only_isolated_probes_and_never_publishes(commitments, tmp_path, monkeypatch, defect):
    experiment, _, _ = commitments
    data, stage = tmp_path / 'new_batch', tmp_path / '.new_batch.incomplete'
    monkeypatch.setattr(pair, 'DATA', data)
    monkeypatch.setattr(pair, 'STAGE', stage)
    monkeypatch.setattr(pair, 'PY', pair.sys.executable)
    calls = []
    monkeypatch.setattr(pair, '_command', lambda snapshot, mode: (snapshot, mode))

    def run(argv, **kwargs):
        snapshot, mode = argv
        calls.append(argv)
        reg = json.loads((snapshot / cu.NEW_REGISTRATION.name).read_bytes())
        assert reg['screen'] == 'engineering_preflight' and reg['contract'] == pair.contract()
        assert kwargs == {'check': True, 'timeout': 60, 'stdin': pair.subprocess.DEVNULL,
                          'stdout': pair.subprocess.PIPE}
        assert not data.exists() and not stage.exists()
        stdout = pair.PREFLIGHT_STDOUT[mode]
        if defect == 'created_stage':
            stage.mkdir()
        if defect == 'extra_stdout':
            stdout += b'unexpected extra line\n'
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(pair.subprocess, 'run', run)
    if defect:
        with pytest.raises(ValueError, match='Unexpected isolated catalog stdout' if defect == 'extra_stdout'
                           else 'must not create a new batch or stage'):
            pair.preflight(experiment)
        assert [mode for _, mode in calls] == ['catalog']
    else:
        probes = pair.preflight(experiment)
        assert [mode for _, mode in calls] == ['catalog', 'smoke']
        assert probes == {mode: {'stdout': stdout.decode('ascii'), 'stdout_sha256': _hash(stdout)}
                          for mode, stdout in pair.PREFLIGHT_STDOUT.items()}
        pair.check_preflight_evidence(probes)
        probes['catalog']['stdout_sha256'] = '0' * 64
        with pytest.raises(ValueError, match='stdout hash differs'):
            pair.check_preflight_evidence(probes)
    assert all(not snapshot.parent.exists() for snapshot, _ in calls)
    assert not data.exists() and stage.exists() == (defect == 'created_stage')


@pytest.mark.parametrize('entry', ('registration', 'receipt', 'snapshot_reg', 'snapshot_source', 'host_source'))
def test_inputs_reject_changed_generation_commitments(commitments, entry):
    _, _, paths = commitments
    _write(paths[entry], b'changed bytes')
    with pytest.raises(ValueError, match='Catalog source or commitment differs'):
        pair._inputs(pair.SCREEN, experiment=None, preflight=None)


@pytest.mark.parametrize('entry', ('generation_contract', 'protocol_sha256', 'source_sha256', 'preflight'))
def test_inputs_reject_unbound_experiment_or_missing_preflight(commitments, entry):
    experiment, _, _ = commitments
    preflight = {'summary_sha256': _hash(b'synthetic preflight receipt')}
    if entry == 'preflight':
        preflight = {}
    else:
        experiment = {**experiment, entry: {pair.APP: 'wrong hash'}}
    with pytest.raises(ValueError, match='Experiment or preflight differs'):
        pair._inputs(pair.SCREEN, experiment=experiment, preflight=preflight)


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    # The immediate predecessor has 380 already-known families; bind only its
    # synthetic catalog and plan replay. Exercise the real receipt/QA hash checks.
    base = Catalog(({},) * 380, frozenset({'S0000'}), (10,), (20,), {'history': 'unknown'})
    rows = [{'n': n, 'index': i, 'baseline_km': b, 'opaque_id': f'S{seq:04d}',
             'seeds': {d: seq * 100 + k for k, d in enumerate(cu.DOMAINS)}}
            for seq, (n, i, b) in enumerate(pair.SLOTS, 1)]
    seed, reg_hash = 30, _hash(b'affine generation registration')
    receipt = _receipt(reg_hash)
    lineage = {'batch_id': affine.ID, 'namespace': affine.NAMESPACE, 'coordinates': COORDINATES,
               'rows': rows, 'opaque_id_seed': seed, 'checks': receipt['dedup']}
    frozen, meta = tmp_path / 'frozen', tmp_path / 'metadata'
    qa_path, lineage_path = (meta / name for name in META_FILES)
    receipt.update(lineage_sha256=_write(lineage_path, cu._bytes(lineage)), anonymous_manifest_sha256='public digest')
    qa = {key: receipt[key] for key in ('registration_sha256', 'frames', 'lineage_sha256', 'anonymous_manifest_sha256',
                                       *cu.FLAGS)}
    receipt['generation_qa_sha256'] = _write(qa_path, cu._bytes(qa))
    receipt_path = frozen / pair.AFFINE_RECEIPT
    pins = {'generation_registration.json': reg_hash,
            'generation_receipt.json': _write(receipt_path, cu._bytes(receipt))}
    monkeypatch.setattr(pair, 'PINS', pins)
    monkeypatch.setattr(cu, 'FROZEN', frozen)
    monkeypatch.setattr(pair, 'AFFINE_META', meta)
    statvfs = os.statvfs
    monkeypatch.setattr(os, 'statvfs', lambda p: SimpleNamespace(f_flag=os.ST_RDONLY) if p == meta else statvfs(p))
    design = object()

    def known(d):
        assert d is design
        return base

    replay = dict(receipt['dedup'])

    def check_plan(known_catalog, new_rows, id_seed):
        assert known_catalog is base and new_rows == tuple(rows) and id_seed == seed
        assert (cu.BATCH, cu.SLOTS, cu.NAMESPACE) == (affine.ID, affine.SLOTS, affine.NAMESPACE)
        return replay

    monkeypatch.setattr(affine, '_known', known)
    monkeypatch.setattr(cu, '_check_plan', check_plan)
    return SimpleNamespace(base=base, rows=tuple(rows), seed=seed, receipt=receipt, design=design,
                           paths={'receipt': receipt_path, 'qa': qa_path, 'lineage': lineage_path}, replay=replay)


def test_catalog_replays_and_appends_all_affine_ids_and_streams(ledger):
    inherited_worker = gen.ID, gen._known, gen._bound_inputs, gen._command, cu.renderer._plan, cu.renderer._verify
    with pair._scope(), gen._bind(cu, BATCH=pair.ID, NAMESPACE=pair.NAMESPACE, SLOTS=pair.SLOTS):
        assert (gen.ID, gen.KNOWN_N, gen._known, gen._bound_inputs, gen._command) == (
            pair.ID, 396, pair._known, pair._inputs, pair._command)
        assert (cu.renderer._plan, cu.renderer._verify) == inherited_worker[-2:]
        result = gen._known(ledger.design)
        assert (cu.BATCH, cu.NAMESPACE) == (pair.ID, pair.NAMESPACE)
    assert (gen.ID, gen._known, gen._bound_inputs, gen._command, cu.renderer._plan, cu.renderer._verify) == inherited_worker
    assert len(result.rows) == 396 and result.rows == ledger.base.rows + ledger.rows
    assert result.reserved_ids == ledger.base.reserved_ids | {row['opaque_id'] for row in ledger.rows}
    new_streams = (ledger.seed, *(row['seeds'][d] for row in ledger.rows for d in cu.DOMAINS))
    assert len(new_streams) == 113 and result.seeds == ledger.base.seeds + new_streams
    assert result.forbidden_root_values == ledger.base.forbidden_root_values and result.evidence == ledger.base.evidence


@pytest.mark.parametrize('entry, message', (('receipt', 'not bound to the pinned registration'),
                                            ('qa', 'Catalog source or commitment differs'),
                                            ('lineage', 'Catalog source or commitment differs'),
                                            ('replay', 'Affine exclusion replay differs')))
def test_catalog_rejects_mismatched_binding_or_replay(ledger, entry, message):
    if entry == 'receipt':
        # Even if the receipt bytes are pinned, their registration link must agree.
        modified = {**ledger.receipt, 'registration_sha256': 'different registration'}
        pair.PINS['generation_receipt.json'] = _write(ledger.paths[entry], cu._bytes(modified))
    elif entry == 'replay':
        ledger.replay['recorded_id_conflicts'] = 1
    else:
        _write(ledger.paths[entry], b'changed bytes')
    original = cu.BATCH, cu.SLOTS, cu.NAMESPACE, gen.ID, gen._known
    with pytest.raises(ValueError, match=message), pair._scope():
        pair._known(ledger.design)
    assert (cu.BATCH, cu.SLOTS, cu.NAMESPACE, gen.ID, gen._known) == original


@pytest.mark.parametrize('mode', ('catalog', 'smoke', 'generate', 'verify'))
def test_worker_argv_mounts_only_allowlisted_lineage_and_the_matching_stage(monkeypatch, mode):
    uf = affine.previous
    full, append = uf.prior, uf.prior.prior
    factorial = append.factorial
    expand = factorial.prev
    folders = ((cu.ROOT / cu.catalog_audit.SEALED_ROOT / 'bundle', cu.PROVENANCE),
               (cu.FIRST_DATA, cu.PREVIOUS), (cu.CL_DATA, cu.CONSUMED), (gen.CU_DATA, gen.CU_META),
               (expand.PILOT_DATA, expand.PILOT_META), (expand.DATA, factorial.PREV_META),
               (factorial.DATA, append.FACTORIAL_META), (append.DATA, full.M_META), (full.DATA, uf.PREV_META),
               (uf.DATA, affine.ARCHIVED_META), (affine.DATA, pair.AFFINE_META))
    lineage_mounts = {source / 'private' / name: target / name for source, target in folders for name in META_FILES
                      if mode != 'smoke'}
    snapshot = Path('/synthetic_generation_snapshot')
    stage = Path('/synthetic_new_stage') if mode in ('generate', 'verify') else None
    prefix = Path(pair.sys.prefix)
    runtime = prefix.resolve()
    probes = set()

    def fake_lstat(path):
        assert path in lineage_mounts, f'Unexpected metadata probe: {path}'
        probes.add(path)
        return SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_nlink=1)

    def fake_resolve(path):
        assert path == prefix or path in lineage_mounts, f'Unexpected path resolution: {path}'
        return runtime if path == prefix else path

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'lstat', fake_lstat)
        patch.setattr(Path, 'is_file', lambda path: bool(fake_lstat(path)))
        patch.setattr(Path, 'resolve', fake_resolve)
        with pair._scope():
            argv = pair._command(snapshot, mode, stage)
    assert probes == set(lineage_mounts)
    assert argv[-3:] == [f'/frozen/{pair.APP}', '--worker', mode]
    assert str(cu.FROZEN / affine.APP) not in argv
    expected = [('--ro-bind', str(p), str(p)) for p in ('/usr', '/lib', '/lib64')]
    expected += [('--ro-bind', str(runtime), '/runtime'), ('--ro-bind', str(snapshot), '/frozen')]
    expected += [('--ro-bind', str(src), str(dst)) for src, dst in lineage_mounts.items()]
    if stage:
        expected += [('--bind' if mode == 'generate' else '--ro-bind', str(stage), str(cu.NEW_STAGE))]
    mounts = [tuple(argv[i:i+3]) for i, arg in enumerate(argv) if arg in ('--ro-bind', '--bind')]
    assert sorted(mounts) == sorted(expected)
    assert all(argv.index(str(dst)) < argv.index('--remount-ro') for dst in lineage_mounts.values())


@pytest.mark.parametrize('kind', ('symlink', 'hardlink', 'directory', 'group-readable'))
def test_worker_argv_rejects_nonprivate_or_linked_affine_files(tmp_path, monkeypatch, kind):
    data = tmp_path / 'affine'
    path = data / 'private' / META_FILES[0]
    _write(path, b'dummy metadata')
    if kind in ('symlink', 'directory'):
        path.unlink()
    if kind == 'symlink':
        target = tmp_path / 'target.json'
        _write(target, b'dummy metadata')
        path.symlink_to(target)
    elif kind == 'hardlink':
        (tmp_path / 'linked.json').hardlink_to(path)
    elif kind == 'directory':
        path.mkdir(mode=0o700)
    else:
        path.chmod(0o640)
    monkeypatch.setattr(affine, 'DATA', data)
    monkeypatch.setattr(affine, '_command', lambda *args: ['--remount-ro', '/', str(cu.FROZEN / affine.APP)])
    with pytest.raises(ValueError, match='Affine provenance not private and regular'):
        pair._command(tmp_path / 'snapshot', 'catalog')


@pytest.fixture
def guarded_generation_workspace(tmp_path, monkeypatch):
    """Exercise the real frozen generator with only its subprocess boundary faked."""
    import run_v4_ua_bridge_pair as runner

    root = tmp_path
    run = root / 'runs' / 'v4_ua_bridge_pair_v1_guarded_v2'
    run.mkdir(parents=True, mode=0o700)
    run.chmod(0o700)
    _write(run / pair.EXECUTION_LOCK, b'')
    data_parent = root / 'data' / 'v4_fresh_dev'
    data_parent.mkdir(parents=True, mode=0o700)
    data = data_parent / pair.ID
    stage = data.with_name(f'.{pair.ID}.incomplete')
    public = data / 'payload' / 'anonymous_stage'

    for module, name, value in (
        (pair, 'ROOT', root), (pair, 'RUN', run), (pair, 'DATA', data),
        (pair, 'STAGE', stage), (pair, 'PUBLIC', public), (pair, 'PY', pair.sys.executable),
        (runner, 'ROOT', root), (runner, 'RUN', run), (runner, 'DATA', data), (runner, 'PUBLIC', public),
        (gen, 'ROOT', root), (gen, 'PY', pair.sys.executable),
    ):
        monkeypatch.setattr(module, name, value)

    monkeypatch.setenv('STY', f'123.{pair.SCREEN}')
    from v4_f0_worker import THREAD_ENV
    for name in THREAD_ENV:
        monkeypatch.setenv(name, '1')

    experiment = {
        'generation_contract': pair.contract(),
        'protocol_sha256': _write(root / pair.PROTOCOL, b'synthetic guarded-v2 protocol'),
        'source_sha256': {pair.APP: _write(root / pair.APP, b'synthetic guarded-v2 adapter')},
    }
    checked_preflight = {'summary_sha256': _hash(b'synthetic verified preflight')}
    pins = {}
    for name in ('engineering_generation.json', 'engineering_preflight.json', 'presampling_registration.json'):
        pins[name] = _write(run / name, f'synthetic pin: {name}'.encode())

    runner_events = []
    verifier_kwargs = []
    worker_events = []
    monkeypatch.setattr(runner, 'execution_contract', lambda: (runner_events.append('contract') or experiment))

    def verified_presampling(exp, **kwargs):
        runner_events.append('presampling')
        verifier_kwargs.append(kwargs)
        assert exp == experiment
        # Transitional shim lets the state-machine assertions run against the
        # in-flight legacy call; a separate contract test requires the rollout
        # API to call this with no keyword and consume its three-value result.
        if kwargs:
            assert kwargs == {'generation_started': True}
            return pins, checked_preflight
        return experiment, pins, checked_preflight

    monkeypatch.setattr(runner, '_verified_presampling', verified_presampling)

    frozen_name = 'scripts/synthetic_frozen_generation_source.py'
    frozen_blob = b'frozen generation fixture; never executed as a worker'
    registration_template = {
        'contract': pair.contract(), 'screen': None, 'python': pair.sys.version,
        'numpy': pair.version('numpy'), 'frozen_sha256': {frozen_name: _hash(frozen_blob)},
        'previous_generation_sha256': dict(pair.PINS), 'known_exclusion_families': pair.KNOWN,
        'full_source_catalog_coverage': False, 'formal_payload_scores_or_key_mounted': False,
        'worker_timeouts_s': {'catalog': 60, 'smoke': 60, 'generation': 600, 'read_only_verifier': 120},
        'experiment_contract': experiment, 'engineering_preflight_sha256': pins,
    }

    def bound_inputs(screen, *, experiment, preflight):
        assert experiment == registration_template['experiment_contract']
        assert preflight == pins
        return {frozen_name: frozen_blob}, {**registration_template, 'screen': screen}

    monkeypatch.setattr(pair, '_inputs', lambda screen, *, experiment, preflight:
                        bound_inputs(screen, experiment=experiment, preflight=preflight))
    # Keep gen.generate real, but avoid bwrap and every real renderer/worker process.
    monkeypatch.setattr(pair, '_command', lambda snapshot, mode, worker_stage=None:
                        [mode, '' if worker_stage is None else str(worker_stage)])
    monkeypatch.setattr(gen.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=2**50))
    worker_control = {'interrupt_next_generate': False}

    def make_public_skeleton(worker_stage):
        worker_stage.mkdir(parents=True, exist_ok=True, mode=0o700)
        _write(worker_stage / 'anonymous_manifest.json', b'{"synthetic":true}\n')
        _write(worker_stage / 'public_roster.json', b'{"families":16}\n')
        (worker_stage / 'payload' / 'anonymous_stage').mkdir(parents=True, mode=0o700)

    def receipt_for(worker_stage):
        reg_hash = _hash((run / pair.GEN_REG).read_bytes())
        return {
            'status': cu.STATUS, 'batch_id': pair.ID, 'families': len(pair.SLOTS),
            'frames': 2 * len(pair.SLOTS) * len(cu.TIMES), 'registration_sha256': reg_hash,
            'formal_payload_scores_or_key_mounted': False, 'unknown_history_excluded': False,
            **cu.FLAGS,
            'dedup': {'known_families': pair.KNOWN, 'new_families': len(pair.SLOTS),
                      'no_replacement': True, 'recorded_id_conflicts': 0,
                      'stream_conflicts': 0, 'orbit_conflicts': 0},
            'anonymous_manifest_sha256': _hash((worker_stage / 'anonymous_manifest.json').read_bytes()),
            'public_roster_sha256': _hash((worker_stage / 'public_roster.json').read_bytes()),
        }

    def fake_worker(argv, **kwargs):
        mode, stage_text = argv
        worker_events.append(mode)
        assert kwargs['check'] is True and kwargs['stdin'] is pair.gen.subprocess.DEVNULL
        worker_stage = Path(stage_text)
        if mode == 'generate':
            assert kwargs['timeout'] == 600 and 'stdout' not in kwargs
            assert worker_stage == stage and worker_stage.is_dir()
            make_public_skeleton(worker_stage)
            if worker_control['interrupt_next_generate']:
                worker_control['interrupt_next_generate'] = False
                raise RuntimeError('synthetic interruption after staged output; worker was not run')
            return SimpleNamespace(stdout=b'')
        assert mode == 'verify' and kwargs['timeout'] == 120
        assert kwargs['stdout'] is pair.gen.subprocess.PIPE
        assert worker_stage in (stage, data) and worker_stage.is_dir()
        return SimpleNamespace(stdout=cu._bytes(receipt_for(worker_stage)))

    monkeypatch.setattr(gen.subprocess, 'run', fake_worker)
    return SimpleNamespace(
        root=root, run=run, data=data, stage=stage, public=public, experiment=experiment,
        preflight=checked_preflight, pins=pins, runner_events=runner_events,
        verifier_kwargs=verifier_kwargs, worker_events=worker_events, worker_control=worker_control,
        generate=lambda: pair.generate(experiment, checked_preflight),
    )


def _interrupt_after_stage(workspace):
    workspace.worker_control['interrupt_next_generate'] = True
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        workspace.generate()
    assert (workspace.run / pair.GEN_REG).is_file()
    assert (workspace.run / pair.GEN_SNAPSHOT).is_dir()
    assert workspace.stage.is_dir() and not workspace.data.exists()


def test_guarded_v2_clean_generation_runs_real_frozen_generate_then_verifies(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    receipt = workspace.generate()

    assert workspace.runner_events == ['contract', 'presampling']
    assert workspace.worker_events == ['generate', 'verify']
    assert receipt == pair.load(workspace.run / pair.GEN_RECEIPT)
    assert workspace.data.is_dir() and not workspace.stage.exists()
    assert (workspace.run / pair.GEN_SNAPSHOT / 'scripts' / 'synthetic_frozen_generation_source.py').is_file()


def test_guarded_v2_registered_stage_recovery_only_verifies(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    _interrupt_after_stage(workspace)
    workspace.worker_events.clear()

    receipt = workspace.generate()

    assert workspace.worker_events == ['verify']
    assert workspace.data.is_dir() and not workspace.stage.exists()
    assert receipt == pair.load(workspace.run / pair.GEN_RECEIPT)


def test_guarded_v2_moved_data_without_receipt_recovers_by_verify_only(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    workspace.generate()
    (workspace.run / pair.GEN_RECEIPT).unlink()
    workspace.worker_events.clear()

    receipt = workspace.generate()

    assert workspace.worker_events == ['verify']
    assert workspace.data.is_dir() and not workspace.stage.exists()
    assert receipt == pair.load(workspace.run / pair.GEN_RECEIPT)


def test_guarded_v2_generation_calls_reconstructed_verifier_without_legacy_keyword(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    workspace.generate()

    assert workspace.verifier_kwargs == [{}]
    assert workspace.worker_events == ['generate', 'verify']


def test_guarded_v2_valid_receipt_is_rechecked_without_worker(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    first = workspace.generate()
    workspace.worker_events.clear()
    workspace.runner_events.clear()

    second = workspace.generate()

    assert second == first
    assert workspace.runner_events == ['contract', 'presampling']
    assert workspace.worker_events == []


def test_guarded_v2_legal_receipt_with_data_stage_mixture_fails_closed(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    workspace.generate()
    workspace.stage.mkdir(mode=0o700)
    workspace.worker_events.clear()

    with pytest.raises(ValueError, match='both data and stage'):
        workspace.generate()

    assert workspace.worker_events == []


def test_guarded_v2_registration_without_stage_or_data_fails_closed(guarded_generation_workspace):
    workspace = guarded_generation_workspace
    _interrupt_after_stage(workspace)
    shutil.rmtree(workspace.stage)
    workspace.worker_events.clear()

    with pytest.raises(ValueError, match='Missing generation stage'):
        workspace.generate()

    assert workspace.worker_events == []


@pytest.mark.parametrize('snapshot_damage', ('missing', 'empty', 'extra_empty_dir', 'bytes'))
def test_guarded_v2_incomplete_or_tampered_snapshot_fails_closed(
        guarded_generation_workspace, snapshot_damage):
    workspace = guarded_generation_workspace
    _interrupt_after_stage(workspace)
    snapshot = workspace.run / pair.GEN_SNAPSHOT
    if snapshot_damage in ('missing', 'empty'):
        shutil.rmtree(snapshot)
        if snapshot_damage == 'empty':
            snapshot.mkdir(mode=0o700)
    elif snapshot_damage == 'extra_empty_dir':
        # Keep every frozen file intact: the directory inventory must also match.
        (snapshot / 'extra').mkdir(mode=0o700)
    else:
        frozen = snapshot / 'scripts' / 'synthetic_frozen_generation_source.py'
        _write(frozen, b'tampered frozen source bytes')
    workspace.worker_events.clear()

    with pytest.raises(ValueError, match='snapshot'):
        workspace.generate()

    assert workspace.worker_events == []


@pytest.mark.parametrize('orphan', ('data', 'stage', 'snapshot', 'receipt'))
def test_guarded_v2_output_without_registration_fails_closed(guarded_generation_workspace, orphan):
    workspace = guarded_generation_workspace
    if orphan == 'data':
        workspace.data.mkdir(mode=0o700)
    elif orphan == 'stage':
        workspace.stage.mkdir(mode=0o700)
    elif orphan == 'snapshot':
        (workspace.run / pair.GEN_SNAPSHOT).mkdir(mode=0o700)
    else:
        _write(workspace.run / pair.GEN_RECEIPT, b'{}\n')
    workspace.worker_events.clear()

    with pytest.raises(ValueError, match='without a generation registration'):
        workspace.generate()

    assert workspace.worker_events == []
