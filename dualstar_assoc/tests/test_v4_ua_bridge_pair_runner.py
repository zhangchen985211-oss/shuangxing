"""Exercise the engineering controller with synthetic artifacts, no real labels or workers."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess

import pytest

import run_v4_ua_bridge_pair as pair


CASES = {'S7995': ('candidate', 'candidate', 'skipped_admitted'),
         'S3932': ('refused', 'refused', 'no_link'),
         'S0767': ('refused', 'candidate', 'applied')}
ORDER = [('S7995', 'UA'), ('S7995', 'UAB'), ('S3932', 'UAB'), ('S3932', 'UA'),
         ('S0767', 'UA'), ('S0767', 'UAB')]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    run = tmp_path / 'runs' / pair.ID
    run.parent.mkdir()
    monkeypatch.setattr(pair, 'ROOT', tmp_path)
    monkeypatch.setattr(pair, 'RUN', run)
    for key in ('SMOKE', 'PRECHECK', 'GEN_CHECK', 'PRESAMPLING', 'PRED', 'REG', 'SCORE'):
        monkeypatch.setattr(pair, key, run / getattr(pair, key).name)
    data = tmp_path / 'new_batch'
    monkeypatch.setattr(pair, 'DATA', data)
    monkeypatch.setattr(pair.generation, 'STAGE', data.with_name('.new_batch.incomplete'))
    own_source = 'scripts/fixture_worker.py'
    (tmp_path / own_source).parent.mkdir()
    (tmp_path / own_source).write_bytes(b'# source fixture\n')
    monkeypatch.setattr(pair, 'APP', (own_source,))
    monkeypatch.setattr(pair.reusable, 'ROOT', tmp_path)
    monkeypatch.setenv('STY', f'123.{pair.generation.SCREEN}')

    previous_data = tmp_path / 'parent_batch'
    public = previous_data / 'payload/anonymous_stage'
    monkeypatch.setattr(pair.generation.previous, 'DATA', previous_data)
    monkeypatch.setattr(pair.generation.previous, 'PUBLIC', public)
    files = {}
    for sid in CASES:
        folder = public / sid / 'algorithm_input'
        folder.mkdir(parents=True)
        for name in pair.PUBLIC_FILES:
            path = folder / name
            path.write_bytes(f'{sid}/{name}'.encode())
            files[path.relative_to(public).as_posix()] = pair.digest(path)
    roster = [*(f'S{i:04}' for i in range(13)), *CASES]
    scene = {'arrays': {}, 'pairs': pair.worker.PAIRS, 'n': 6, 'baseline_km': .3}
    parent = tmp_path / 'parent_public_manifest.json'
    pair.save(parent, {'role': 'fresh_dev_only', 'release_authorized': False, 'roster': roster,
                       'scenes': dict.fromkeys(roster, scene),
                       'files': {**files, 'S0000/algorithm_input/A.npz': 'unused'}})
    monkeypatch.setattr(pair, 'PARENT_MANIFEST', parent)
    monkeypatch.setattr(pair, 'PARENT_MANIFEST_SHA', pair.digest(parent))
    exp = {'jobs': {arm: {'arm': arm} for arm in pair.ARMS}, 'runtime': {},
           'source_sha256': {own_source: pair.digest(tmp_path / own_source)},
           'generation_contract': pair.generation.contract(), 'protocol_sha256': '1' * 64,
           'resources': {'wall_s': 60., 'outer_s': 65.}, 'scoring': {'affine_wall_limit_s': 2.},
           'smoke_parent_public_manifest_sha256': pair.digest(parent), 'max_parallel_tasks': 1}

    # Keep the contract guard live while avoiding unrelated filesystem-pinned inputs.
    monkeypatch.setattr(pair, 'execution_contract', lambda: exp)

    events = []

    def generation_probes(experiment):
        assert experiment == exp
        events.append('generation')
        return {mode: pair.generation._stdout_evidence(mode, stdout)
                for mode, stdout in pair.generation.PREFLIGHT_STDOUT.items()}

    def fake_task(run, reg, manifest, item):
        sid, arm = item['opaque_id'], item['arm']
        events.append((sid, arm))
        assert manifest['files'] == files and reg['may_open_truth'] is reg['may_score'] is False
        assert pair.executor.DATA == previous_data and pair.executor.PUBLIC == public
        task = run / arm / sid
        task.mkdir(parents=True)
        (task / 'payload').mkdir()
        (task / 'worker.log').write_bytes(b'fixture worker\n')
        status = CASES[sid][pair.ARMS.index(arm)]
        state = 'control' if arm == 'UA' else CASES[sid][2]
        source = {'source': sid}
        tracking, admission = (None, source), {'admitted': status == 'candidate'}
        if state == 'applied':
            tracking = source, {'joined': sid}
        pred = None if status == 'refused' else {'input_hash': pair._sha(tracking[1]),
            'confirmation_policy': 'candidate_only', 'state': 'candidate_only',
            'diagnostics': {'affine_shortlist': {'wall_s': .2}}}
        result = {'arm': arm, 'opaque_id': sid, 'phase_s': {'fixture': .5}, 'prediction': pred,
                  'source_tracking': tracking[0], 'tracking': tracking[1], 'arrays': {}, 'frontend_refit': {},
                  'admission_before_bridge': {'admitted': CASES[sid][0] == 'candidate'}, 'admission': admission,
                  'randomness': None if pred is None else {'paired': sid}, 'output_policy': 'candidate_only',
                  'bridge_audit': {'state': state, 'links': [{'joined': True}] if state == 'applied' else [],
                                   'source_tracking_sha256': pair._sha(source),
                                   'effective_tracking_sha256': pair._sha(tracking[1])}}
        result_file = task / 'payload/result.json'
        pair.save(result_file, result)
        payload_hash = pair.digest(result_file)
        pair.save(task / 'verified_commit.json', {'result_sha256': payload_hash, 'disposition': status, 'wall_s': 1.})
        pair.save(task / 'terminal.json', {'opaque_id': sid, 'arm': arm, 'status': status, 'returncode': 0,
                  'process_wall_s': 1.2, 'verified_commit_wall_s': 1.1, 'error': None,
                  'payload_sha256': {'result.json': payload_hash}})

    def replay_fixture(run, sid, result, scene, reg, arm, *, public, app):
        assert run == pair.SMOKE and scene['n'] == 6 and app == pair.APP
        assert public == pair.generation.previous.PUBLIC and result['opaque_id'] == sid and result['arm'] == arm
        return 'candidate' if result['prediction'] is not None else 'refused'

    monkeypatch.setattr(pair.affine.old.runner, '_host_resources', lambda n: events.append(('resources', n)))
    monkeypatch.setattr(pair.generation, 'preflight', generation_probes)
    monkeypatch.setattr(pair, '_run_task', fake_task)
    monkeypatch.setattr(pair.validation, 'validate_result', replay_fixture)
    return exp, events


def _no_call(*args, **kwargs):
    pytest.fail('Read-only engineering replay executed a writer or worker')


def _inventory(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, None if p.is_dir() else p.read_bytes())
            for p in root.rglob('*')}


def test_preflight_runs_public_pairs_once_and_replays_read_only(workspace, monkeypatch):
    exp, events = workspace
    before = _inventory(pair.generation.previous.DATA)
    result = pair.preflight(exp)
    assert events == [('resources', 1), 'generation', *ORDER]
    assert result['smoke_tasks'] == 6 and result['output_policy'] == 'candidate_only'
    assert result['truth_opened'] is result['fresh_roster_drawn'] is result['may_score'] is False
    for sid, (ua, uab, bridge) in CASES.items():
        arms = result['public_fixtures'][sid]['arms']
        assert (arms['UA']['terminal'], arms['UAB']['terminal'], arms['UAB']['bridge_state']) == (ua, uab, bridge)
    assert {p.name for p in pair.RUN.iterdir()} == {'execution.lock', pair.SMOKE.name, pair.PRECHECK.name,
                                                  pair.GEN_CHECK.name}
    published = _inventory(pair.RUN)
    assert not pair.DATA.exists() and not pair.generation.STAGE.exists()
    assert result['generation_evidence_sha256'] == pair.digest(pair.GEN_CHECK)
    assert result['smoke_lock_sha256'] == pair.digest(pair.SMOKE / pair.LOCK)

    with monkeypatch.context() as patch:
        patch.delenv('STY')
        patch.setattr(pair, 'save', _no_call)
        patch.setattr(pair, '_batch_guard', _no_call)
        patch.setattr(pair, '_run_task', _no_call)
        patch.setattr(pair.generation, 'preflight', _no_call)
        assert pair.verify_preflight(exp) == result
    assert pair.preflight(exp) == result
    assert events == [('resources', 1), 'generation', *ORDER]
    assert _inventory(pair.RUN) == published
    assert _inventory(pair.generation.previous.DATA) == before


def test_checked_experiment_recomputes_and_rejects_caller_tampering(workspace, monkeypatch):
    exp, _ = workspace
    calls = []
    monkeypatch.setattr(pair, 'execution_contract', lambda: (calls.append('recomputed') or exp))
    changed = deepcopy(exp)
    changed['resources']['wall_s'] += 1

    with pytest.raises(ValueError, match='recomputed contract'):
        pair._checked_experiment(changed)

    assert calls == ['recomputed']
    assert pair._checked_experiment(exp) is exp
    assert calls == ['recomputed', 'recomputed']


def test_registration_is_write_once_and_verification_is_read_only(workspace, monkeypatch):
    exp, _ = workspace
    pair.preflight(exp)
    registration = pair.register(exp)
    assert pair.load(pair.PRESAMPLING) == registration
    before = _inventory(pair.RUN)

    with monkeypatch.context() as patch:
        patch.delenv('STY', raising=False)
        patch.setattr(pair, '_publish_bytes', _no_call)
        assert pair.verify_registration(exp) == registration

    assert _inventory(pair.RUN) == before
    with pytest.raises(ValueError, match='Caller experiment contract differs'):
        pair.register({**exp, 'max_parallel_tasks': 2})
    assert _inventory(pair.RUN) == before


def test_register_and_verifier_never_create_a_missing_execution_directory(workspace, monkeypatch, tmp_path):
    exp, _ = workspace
    missing = tmp_path / 'runs' / 'absent_guarded_v2'
    monkeypatch.setattr(pair, 'RUN', missing)
    for key in ('SMOKE', 'PRECHECK', 'GEN_CHECK', 'PRESAMPLING', 'PRED', 'REG', 'SCORE'):
        monkeypatch.setattr(pair, key, missing / getattr(pair, key).name)

    with pytest.raises(ValueError, match='Missing execution directory'):
        pair.register(exp)
    assert not missing.exists()
    with pytest.raises(ValueError, match='Missing execution directory'):
        pair.verify_registration(exp)
    assert not missing.exists()


def test_checkpoint_pending_requires_exact_bytes_and_never_reruns(workspace):
    exp, events = workspace
    pair.preflight(exp)
    reg, manifest = pair._smoke_manifest(exp)
    item = reg['ordered_tasks'][0]
    checkpoint = pair._checkpoint_path(pair.SMOKE, item)
    expected = checkpoint.read_bytes()
    checkpoint.unlink()
    pending = checkpoint.with_name(checkpoint.name + '.pending')
    pending.write_bytes(expected[:-1])
    events_before = list(events)

    with pytest.raises(ValueError, match='Pending checkpoint differs'):
        pair._recover_task(pair.SMOKE, reg, manifest, item, pair.generation.previous.PUBLIC)

    assert pending.read_bytes() == expected[:-1]
    assert not checkpoint.exists()
    assert events == events_before


def test_prediction_publication_recovers_after_order_without_rerunning(workspace):
    exp, events = workspace
    pair.preflight(exp)
    reg, manifest = pair._smoke_manifest(exp)
    lock_path, order_path = pair.SMOKE / pair.LOCK, pair.SMOKE / pair.ORDER
    lock_bytes, order_bytes = lock_path.read_bytes(), order_path.read_bytes()
    lock_path.unlink()
    order_path.unlink()
    pending_order = order_path.with_name(order_path.name + '.pending')
    pending_order.write_bytes(order_bytes)
    events_before = list(events)

    lock, _ = pair._publish_predictions(pair.SMOKE, reg, manifest,
                                        data=pair.generation.previous.DATA,
                                        public=pair.generation.previous.PUBLIC)

    assert order_path.read_bytes() == order_bytes
    assert not pending_order.exists()
    assert lock_path.read_bytes() == lock_bytes
    assert pair._matches(lock_path, lock)
    assert events == events_before


def test_truncated_pending_order_is_preserved_and_blocks_publication(workspace):
    exp, events = workspace
    pair.preflight(exp)
    reg, manifest = pair._smoke_manifest(exp)
    lock_path, order_path = pair.SMOKE / pair.LOCK, pair.SMOKE / pair.ORDER
    lock_path.unlink()
    order_bytes = order_path.read_bytes()
    order_path.unlink()
    pending_order = order_path.with_name(order_path.name + '.pending')
    pending_order.write_bytes(order_bytes[:-1])
    damaged = pending_order.read_bytes()
    events_before = list(events)

    with pytest.raises(ValueError, match='Publication differs; preserve it'):
        pair._publish_predictions(pair.SMOKE, reg, manifest,
                                  data=pair.generation.previous.DATA,
                                  public=pair.generation.previous.PUBLIC)

    assert pending_order.read_bytes() == damaged
    assert not order_path.exists() and not lock_path.exists()
    assert events == events_before


def test_truncated_pending_lock_is_preserved_without_rerunning_tasks(workspace):
    exp, events = workspace
    pair.preflight(exp)
    reg, manifest = pair._smoke_manifest(exp)
    lock_path = pair.SMOKE / pair.LOCK
    expected = lock_path.read_bytes()
    lock_path.unlink()
    pending_lock = lock_path.with_name(lock_path.name + '.pending')
    pending_lock.write_bytes(expected[:-1])
    damaged = pending_lock.read_bytes()
    events_before = list(events)

    with pytest.raises(ValueError, match='Publication differs; preserve it'):
        pair._publish_predictions(pair.SMOKE, reg, manifest,
                                  data=pair.generation.previous.DATA,
                                  public=pair.generation.previous.PUBLIC)

    assert pending_lock.read_bytes() == damaged
    assert not lock_path.exists()
    assert (pair.SMOKE / pair.ORDER).is_file()
    assert events == events_before


@pytest.mark.parametrize('damage', ('extra_file', 'empty_directory', 'symlink'))
def test_interrupted_history_changes_invalidate_the_smoke_lock(workspace, damage):
    exp, _ = workspace
    pair.preflight(exp)
    history = pair.SMOKE / 'interrupted'
    history.mkdir()
    if damage == 'extra_file':
        (history / 'unexpected').write_bytes(b'new evidence')
    elif damage == 'empty_directory':
        (history / 'new_directory').mkdir()
    else:
        (history / 'link').symlink_to(history / 'missing')

    with pytest.raises(ValueError, match='(Prediction lock differs|symbolic|canonical|artifact)'):
        pair.verify_preflight(exp)


@pytest.mark.parametrize('path', ('DATA', 'STAGE', 'PRESAMPLING', 'PRED', 'REG', 'SCORE', 'truth', 'score.json.pending'))
def test_preflight_rejects_out_of_scope_artifacts_before_any_work(workspace, path):
    exp, events = workspace
    target = (pair.generation.STAGE if path == 'STAGE' else getattr(pair, path, pair.RUN / path))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(target.parent / 'missing')  # A dangling symlink must still be rejected.
    with pytest.raises(ValueError, match='pre-sampling workspace'):
        pair.preflight(exp)
    assert not events and not os.path.lexists(pair.PRECHECK)


@pytest.mark.parametrize('defect, message', (
    ('unexpected_smoke_file', 'Unexpected artifacts'), ('public_frozen_symlink', 'noncanonical artifact'),
    ('changed_input', 'Artifact hash mismatch'), ('changed_lock', 'Prediction lock differs'),
    ('changed_worker_log', 'Checkpoint does not bind'), ('changed_probe_hash', 'stdout hash differs'),
))
def test_read_only_replay_rejects_tampering(workspace, defect, message):
    exp, _ = workspace
    pair.preflight(exp)
    if defect == 'unexpected_smoke_file':
        (pair.SMOKE / 'evaluation.json').touch()
    elif defect == 'public_frozen_symlink':
        target = pair.SMOKE / 'public_frozen.json'
        moved = pair.RUN.parent / target.name
        target.rename(moved)
        target.symlink_to(moved)
    elif defect == 'changed_input':
        (pair.generation.previous.PUBLIC / 'S7995/algorithm_input/A.npz').write_bytes(b'changed\n')
    elif defect == 'changed_lock':
        with (pair.SMOKE / pair.LOCK).open('ab') as stream:
            stream.write(b'\n')
    elif defect == 'changed_worker_log':
        (pair.SMOKE / 'UA/S7995/worker.log').write_bytes(b'changed\n')
    else:
        receipt = pair.load(pair.GEN_CHECK)
        receipt['probes']['smoke']['stdout_sha256'] = '0' * 64
        pair.GEN_CHECK.write_bytes(pair._bytes(receipt))
    with pytest.raises(ValueError, match=message):
        pair.verify_preflight(exp)


@pytest.mark.parametrize('defect, message', (
    ('state', 'smoke branch'), ('links', 'smoke branch'), ('policy', 'smoke candidate'),
    ('commit', 'resource gate'), ('process', 'resource gate'), ('affine', 'resource gate'),
))
def test_smoke_acceptance_is_branch_candidate_and_resource_gated(workspace, defect, message):
    exp, _ = workspace
    pair.preflight(exp)
    reg, manifest = pair._smoke_manifest(exp)
    lock, receipts = pair._verify_lock(pair.SMOKE, reg, manifest, data=pair.generation.previous.DATA,
                                       public=pair.generation.previous.PUBLIC)
    receipts = deepcopy(receipts)
    terminal, result, _ = receipts['UAB']['S0767']
    if defect == 'state':
        result['bridge_audit']['state'] = 'no_link'
    elif defect == 'links':
        result['bridge_audit']['links'].clear()
    elif defect == 'policy':
        result['prediction']['confirmation_policy'] = 'confirmed'
    elif defect == 'commit':
        terminal['verified_commit_wall_s'] = exp['resources']['wall_s']
    elif defect == 'process':
        terminal['process_wall_s'] = exp['resources']['outer_s']
    else:
        result['prediction']['diagnostics']['affine_shortlist']['wall_s'] = exp['scoring']['affine_wall_limit_s']
    with pytest.raises(ValueError, match=message):
        pair._smoke_evidence(exp, lock, receipts)


def test_flock_and_cli_cannot_start_generation_prediction_or_scoring(workspace, monkeypatch):
    exp, events = workspace
    with pair._batch_guard(), pytest.raises(BlockingIOError), pair._batch_guard():
        pytest.fail('Concurrent writer acquired the same engineering batch lock')

    for step in ('generate', 'predict', 'verify-predictions', 'score', 'verify'):
        with pytest.raises(SystemExit) as exc:
            pair.main([step])
        assert exc.value.code == 2
    monkeypatch.setattr(pair.generation, 'PY', pair.sys.executable)
    monkeypatch.setattr(pair, 'execution_contract', lambda: exp)
    monkeypatch.setenv('STY', '999.wrong_screen')
    with pytest.raises(ValueError, match='dedicated screen'):
        pair.main(['preflight'])
    monkeypatch.setenv('STY', f'123.{pair.generation.SCREEN}')
    monkeypatch.setenv(pair.THREAD_ENV[0], '2')
    with pytest.raises(ValueError, match='one numerical thread'):
        pair.main(['preflight'])
    assert not events


def test_screen_launcher_only_runs_engineering_steps():
    launcher = Path(__file__).resolve().parents[2] / pair.LAUNCHER
    subprocess.run(['bash', '-n', str(launcher)], check=True)
    env = {k: v for k, v in os.environ.items() if k != 'STY'}
    declined = subprocess.run(['bash', str(launcher)], env=env, capture_output=True, text=True)
    assert declined.returncode == 2 and 'engineering-only launcher' in declined.stderr
    invocations = [line.split()[-1] for line in launcher.read_text().splitlines() if f' {pair.ENTRY} ' in line]
    assert invocations == ['contract', 'preflight', 'verify-preflight']
