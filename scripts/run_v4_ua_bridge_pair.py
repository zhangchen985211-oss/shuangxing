"""Staged, no-label-until-verified runner for the preregistered UA/UAB pair."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

import run_v4_affine_trial as affine
import v4_ua_bridge_pair_generation as generation
import v4_ua_bridge_pair_validation as validation
import v4_ua_bridge_pair_scoring as scoring
import v4_ua_bridge_pair_worker as worker
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_reader import sequence_id
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_f0_worker import THREAD_ENV


ROOT, ID, RUN, DATA, PUBLIC = generation.ROOT, generation.ID, generation.RUN, generation.DATA, generation.PUBLIC
ARMS, SLOTS = worker.ARMS, generation.SLOTS
reusable, pilot, executor = affine.old.runner.reusable, affine.old.pilot, affine.old.executor
bind, save = generation.gen._bind, pilot._save_atomic
LOCK, ORDER = reusable.LOCK, reusable.ORDER
# The command-line runner intentionally stops at registration verification.
STEPS = ('contract', 'preflight', 'verify-preflight', 'register', 'verify-registration')
PRED, REG, SMOKE, PRECHECK, GEN_CHECK, PRESAMPLING, SCORE = (RUN / p for p in (
    'predictions', 'prediction_registration.json', 'engineering_smoke', generation.ENGINEERING_PREFLIGHT,
    generation.ENGINEERING_GENERATION, generation.PRESAMPLING, 'scoring'))
ENTRY = 'scripts/run_v4_ua_bridge_pair.py'
LAUNCHER = 'scripts/run_v4_ua_bridge_pair_screen.sh'
WORKER = 'scripts/v4_ua_bridge_pair_worker.py'
APP = (*affine.APP, WORKER, 'scripts/v4_tracklet_bridge_probe_v2.py', 'scripts/v4_paired_randomness.py',
       'scripts/audit_v4_affine_trial_postlock.py')
EXTRA_SOURCES = (ENTRY, LAUNCHER, generation.APP, generation.PROTOCOL,
                 'scripts/v4_ua_bridge_pair_validation.py', 'scripts/v4_ua_bridge_pair_scoring.py',
                 'dualstar_assoc/tests/test_v4_tracklet_bridge_probe_v2.py',
                 'dualstar_assoc/tests/test_v4_paired_randomness.py',
                 *(f'dualstar_assoc/tests/test_v4_ua_bridge_pair_{s}.py'
                   for s in ('generation', 'worker', 'validation', 'scoring', 'runner')))
PARENT_MANIFEST = generation.previous.RUN / 'predictions/public_manifest.json'
PARENT_MANIFEST_SHA = '828bad65f52ec61ed38a095accec4c3f08bbe7ba8a23fb32557823f8b57ea271'
PROTOCOL_SHA = '00259e5d60c0db1365e0385ef892f60f5d087062ec2e0e99d4457d81fb2fdf42'
SMOKE_CASES = {
    'S7995': {'UA': 'candidate', 'UAB': 'candidate', 'bridge': 'skipped_admitted'},
    'S3932': {'UA': 'refused', 'UAB': 'refused', 'bridge': 'no_link'},
    'S0767': {'UA': 'refused', 'UAB': 'candidate', 'bridge': 'applied'},
}
PUBLIC_FILES = ('A.npz', 'B.npz', 'camera.json')
LOCK_KIND = 'fresh_dev_ua_bridge_pair_public_predictions_v1'
SMOKE_KIND = 'ua_bridge_pair_public_engineering_smoke_v1'
SMOKE_LOCK_KIND = 'ua_bridge_pair_public_engineering_smoke_lock_v1'
PREFLIGHT_KIND = 'ua_bridge_pair_engineering_preflight_v1'
TERMINAL_FIELDS = set('opaque_id arm status returncode process_wall_s verified_commit_wall_s error payload_sha256'.split())


def _sha(value):
    return sha256(canonical_json(value)).hexdigest()


def _bytes(value):
    # Same byte format as the shared write-once artifact publisher.
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def _exists(path):
    return os.path.lexists(path)


def _names(path):
    require(path.is_dir() and path.resolve() == path, f'Missing or noncanonical directory: {path}')
    return {p.name for p in path.iterdir()}


def _read(path):
    require(generation.regular_artifact(path), f'Missing or noncanonical artifact: {path}')
    return load(path)


def _matches(path, value):
    return generation.regular_artifact(path) and path.read_bytes() == _bytes(value)


def _wall(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _screen():
    return generation.valid_screen(os.environ.get('STY'))


def _checked_experiment(exp):
    """Reject caller-supplied plans unless they match the live frozen contract."""
    expected = execution_contract()
    require(isinstance(exp, dict) and _bytes(exp) == _bytes(expected),
            'Caller experiment contract differs from the recomputed contract')
    return expected


def execution_contract():
    check_hashes(generation.previous.RUN, generation.PINS)
    check_hashes(ROOT, {generation.PROTOCOL: PROTOCOL_SHA})
    check_hashes(PARENT_MANIFEST.parent, {PARENT_MANIFEST.name: PARENT_MANIFEST_SHA})
    parent = load(generation.previous.RUN / 'generation_registration.json')['experiment_contract']
    check_hashes(ROOT, parent['source_sha256'])
    require(set(affine.APP) <= parent['source_sha256'].keys() and len(APP) == len(set(APP)),
            'Original UA worker allowlist differs')
    jobs = {a: worker.job_config(a) for a in ARMS}
    runtime = executor._runtime()
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    require(jobs['UA'] == parent['jobs']['UA']
            and {k: ('UA' if k == 'arm' else v) for k, v in jobs['UAB'].items() if k != 'bridge'} == jobs['UA']
            and runtime == parent['runtime'] and resources == parent['resources']
            and worker.BUDGET_S == executor.WALL == scoring.GATE['commit_wall_limit_s'] == 60.
            and affine.SCENE_CAP_S == scoring.GATE['affine_wall_limit_s'] == 2.
            and (worker.EXPERIMENT_ID, worker.PAIRED_RANDOMNESS_PROTOCOL, worker.SEED_FAMILY, worker.GLOBAL_SEED)
            == (ID, 'scene_locked_common_random_numbers_v1', 'g0-v4-covariant-beam-v1', 20261119),
            'Frozen UA job, paired RNG, runtime or resource contract differs')
    gen = generation.contract()
    require(gen['slots'] == [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in SLOTS]
            and gen['arms_in_slot_order'] == [list(ARMS if not i % 2 else ARMS[::-1]) for _, i, _ in SLOTS]
            and len(SLOTS) == scoring.FAMILIES == 16, 'Paired slot contract differs')
    return {'batch_id': ID, 'role': 'same_generator_independent_synthetic_development_only',
            'protocol_sha256': PROTOCOL_SHA, 'parent_generation_sha256': dict(generation.PINS),
            'formal_test_receipt_sha256_only': affine.FORMAL_SHA, 'generation_contract': gen,
            'source_sha256': {**parent['source_sha256'],
                              **{p: digest(ROOT / p) for p in (*APP, *EXTRA_SOURCES)}},
            'jobs': jobs, 'runtime': runtime, 'resources': resources, 'worker_allowlist': list(APP),
            'paired_rng': {'protocol': worker.PAIRED_RANDOMNESS_PROTOCOL, 'seed_family': worker.SEED_FAMILY,
                           'global_seed': worker.GLOBAL_SEED},
            'max_parallel_tasks': 1, 'fresh_tasks': len(SLOTS) * len(ARMS), 'known_families': generation.KNOWN,
            'smoke_parent_public_manifest_sha256': PARENT_MANIFEST_SHA, 'smoke_cases': SMOKE_CASES,
            'scoring': dict(scoring.GATE), 'output_policy': 'candidate_only',
            'predictor_uses': ['anonymous_images', 'exposure_timestamps', 'camera_intrinsics'],
            'may_modify_formal_results': False, 'may_confirm_identity': False}


def layout(scenes):
    ids = [sequence_id(s['opaque_id']) for s in scenes]
    require(len(ids) == len(set(ids)) and all(type(s['index']) is int and 0 <= s['index'] < 8 for s in scenes),
            'Invalid paired task roster or indices')
    pairs = ((sid, arm) for sid, s in zip(ids, scenes, strict=True)
             for arm in (ARMS if not s['index'] % 2 else ARMS[::-1]))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(pairs, 1)]


def _base_registration(kind, exp, scenes):
    return {'kind': kind, 'batch_id': ID, 'role': 'fresh_dev_only', 'scenes': scenes,
            'roster': [s['opaque_id'] for s in scenes], 'jobs': exp['jobs'], 'runtime': exp['runtime'],
            'source_sha256': exp['source_sha256'], 'experiment_contract_sha256': _sha(exp),
            'ordered_tasks': layout(scenes), 'may_open_truth': False, 'may_score': False,
            'release_authorized': False, 'output_policy': 'candidate_only', **exp['resources']}


@contextmanager
def _scope(run, data, public):
    with bind(reusable, ID=ID, REG=REG, APP=APP, ARMS=ARMS, RUN=run), \
         bind(executor, RUN=run, APP=APP, WORKER=WORKER, DATA=data, PUBLIC=public):
        yield


def _manifest_pins(manifest, reg, public):
    roster = reg['roster']
    files = {f'{sid}/algorithm_input/{name}' for sid in roster for name in PUBLIC_FILES}
    require(set(manifest) == {'role', 'release_authorized', 'roster', 'scenes', 'files'}
            and manifest['roster'] == roster and manifest['role'] == 'fresh_dev_only'
            and manifest['release_authorized'] is False and set(manifest['scenes']) == set(roster)
            and set(manifest['files']) == files and set(roster) <= _names(public), 'Anonymous manifest roster differs')
    for row in reg['scenes']:
        sid = row['opaque_id']
        scene = manifest['scenes'][sid]
        require(set(scene) == {'arrays', 'pairs', 'n', 'baseline_km'} and scene['pairs'] == worker.PAIRS
                and all(scene[k] == row[k] for k in ('n', 'baseline_km'))
                and _names(public / sid) == {'algorithm_input'}
                and _names(public / sid / 'algorithm_input') == set(PUBLIC_FILES), 'Anonymous scene allowlist differs')
    check_hashes(public, manifest['files'])


def _smoke_manifest(exp):
    require(digest(PARENT_MANIFEST) == exp['smoke_parent_public_manifest_sha256'] == PARENT_MANIFEST_SHA,
            'Known public smoke manifest differs from the pinned parent')
    parent = load(PARENT_MANIFEST)
    roster = list(SMOKE_CASES)
    require(len(parent['roster']) == len(set(parent['roster'])) == 16
            and set(roster) <= set(parent['roster']) == set(parent['scenes']), 'Known smoke scenes are absent')
    manifest = {**parent, 'roster': roster, 'scenes': {s: parent['scenes'][s] for s in roster},
                'files': {p: h for p, h in parent['files'].items() if p.partition('/')[0] in SMOKE_CASES}}
    scenes = [{'opaque_id': s, 'index': i, **{k: manifest['scenes'][s][k] for k in ('n', 'baseline_km')}}
              for i, s in enumerate(roster)]
    reg = _base_registration(SMOKE_KIND, exp, scenes)
    _manifest_pins(manifest, reg, generation.previous.PUBLIC)
    return reg, manifest


def _fresh_manifest(reg):
    require(_names(PUBLIC) == set(reg['roster'])
            and digest(DATA / 'anonymous_manifest.json') == reg['public_manifest_sha256'],
            'Registered anonymous input manifest differs')
    with _scope(PRED, DATA, PUBLIC):
        manifest = executor._manifest(reg)
    _manifest_pins(manifest, reg, PUBLIC)
    return manifest


def _snapshot_setup(run, reg, manifest):
    metadata = {'launch.json', 'public_frozen.json', 'public_manifest.json', *(f'{a}_job.json' for a in ARMS)}
    required = {'app', *metadata}
    optional = {'checkpoints', 'interrupted', LOCK, ORDER, LOCK + '.pending', ORDER + '.pending', *ARMS}
    names = _names(run)
    require(required <= names <= required | optional, 'Unexpected artifacts in paired prediction directory')
    for name in metadata:
        path = run / name
        require(generation.regular_artifact(path), f'Missing or noncanonical artifact: {path}')
    for name in names & {'app', 'checkpoints', 'interrupted', *ARMS}:
        _names(run / name)
    reusable._setup(run, reg, manifest)
    launch = _read(run / 'launch.json')
    require(set(launch) == {'screen', 'registration_sha256', 'host_namespaces'}
            and generation.valid_screen(launch['screen']),
            'Unexpected paired prediction launch')


def _checkpoint_path(run, item):
    return run / 'checkpoints' / f'{item["ordinal"]:03}.json'


def _progress(run, reg, *, complete):
    """Enforce a checkpoint prefix and at most one active task, in slot order."""
    order = reg['ordered_tasks']
    require(order == layout(reg['scenes']) and reg['roster'] == [r['opaque_id'] for r in reg['scenes']],
            'Invalid registered schedule')
    names = _names(run / 'checkpoints')
    count = 0
    for item in order:
        if _checkpoint_path(run, item).name not in names:
            break
        count += 1
    allowed = {_checkpoint_path(run, i).name for i in order[:count]}
    if not complete and count < len(order):
        allowed.add(_checkpoint_path(run, order[count]).name + '.pending')
    require(names <= allowed and (not complete or count == len(order)), 'Checkpoint roster is incomplete or not a prefix')
    for arm in ARMS:
        expected = {i['opaque_id'] for i in order[:count] if i['arm'] == arm}
        active = {i['opaque_id'] for i in order[count:count+1] if i['arm'] == arm} if not complete else set()
        p = run / arm
        actual = _names(p) if _exists(p) else set()
        require(expected <= actual <= expected | active, 'Task roster is incomplete or ran out of order')


def _receipt(run, reg, manifest, item, public, *, pending=False):
    arm, sid = item['arm'], item['opaque_id']
    task = run / arm / sid
    terminal_name = 'terminal.json.pending' if pending else 'terminal.json'
    terminal_path = task / terminal_name
    terminal = _read(terminal_path)
    detail = f'{arm}/{sid}'
    require(isinstance(terminal, dict) and terminal.get('status') != 'receipt_invalid'
            and (not pending or _matches(terminal_path, terminal)),
            f'Invalid worker receipt; cannot publish or retry: {detail}')
    payload = task / 'payload'
    names = _names(payload)
    commit_path = task / 'verified_commit.json'
    committed = _exists(commit_path)
    require(_names(task) == {terminal_name, 'payload', 'worker.log'} | ({commit_path.name} if committed else set())
            and names <= {'result.json', 'result.pending'} and len(names) <= 1,
            f'Unexpected task artifacts: {detail}')
    digest(task / 'worker.log')
    status, code = terminal['status'], terminal['returncode']
    wall, verified = terminal['process_wall_s'], terminal['verified_commit_wall_s']
    hashes = {name: digest(payload / name) for name in names}
    require(set(terminal) == TERMINAL_FIELDS and terminal['arm'] == arm and terminal['opaque_id'] == sid
            and status in pilot.STATES and terminal['error'] is None
            and (code is None or type(code) is int) and _wall(wall)
            and terminal['payload_sha256'] == hashes, f'Malformed terminal receipt: {detail}')
    result = replay = None
    if committed:
        commit = _read(commit_path)
        require(set(commit) == {'result_sha256', 'disposition', 'wall_s'} and names == {'result.json'}
                and code == 0 and commit['result_sha256'] == hashes['result.json']
                and _wall(commit['wall_s']) and _wall(verified) and commit['wall_s'] <= verified <= wall,
                f'Invalid verified submission: {detail}')
        result = load(payload / 'result.json')
        replay = validation.validate_result(run, sid, result, manifest['scenes'][sid], reg, arm, public=public, app=APP)
        require(replay == commit['disposition'] and sum(result['phase_s'].values()) <= verified
                and terminal['status'] == (replay if verified < reg['wall_s'] else 'wall_timeout'),
                f'Replay or commit deadline differs: {detail}')
        if status == 'wall_timeout':
            # This submission was not accepted before the deadline; its bytes
            # are checked, but it cannot contribute prediction edges.
            result = replay = None
    else:
        require(verified is None and (status == 'wall_timeout' and wall >= reg['wall_s']
                or status == 'worker_error' and code not in (0, None)), f'Missing valid task submission: {detail}')
    checked = validation.CheckedReceipt(terminal, result, replay)
    validation.check_terminal_status(checked, detail)
    return checked


def _run_task(run, reg, manifest, item):
    validator = lambda r, sid, result, scene, job, arm: validation.validate_result(
        r, sid, result, scene, job, arm, public=executor.PUBLIC, app=APP)

    def publish(path, value):
        # A crash cannot expose a half-written terminal as a submitted task.
        require(not _exists(path) and not _exists(path.with_suffix(path.suffix + '.pending')),
                'Attempt to overwrite a worker submission')
        save(path, value)

    with bind(executor, _validate_result=validator, write=publish):
        executor._run_scene(item['arm'], item['opaque_id'], run, manifest, reg)


def _recover_task(run, reg, manifest, item, public):
    checkpoint = _checkpoint_path(run, item)
    pending_checkpoint = checkpoint.with_suffix('.json.pending')
    task = run / item['arm'] / item['opaque_id']
    terminal = task / 'terminal.json'
    pending_terminal = terminal.with_suffix('.json.pending')
    if not _exists(terminal):
        require(not _exists(checkpoint) and not _exists(pending_checkpoint), 'Checkpoint exists without a submitted terminal')
        if _exists(pending_terminal):
            # Recover only a complete, semantically validated terminal. Do not
            # rerun a possibly submitted task if its pending terminal is corrupt.
            receipt = _receipt(run, reg, manifest, item, public, pending=True)
            pending_terminal.rename(terminal)
        else:
            if _exists(task):
                _names(task)
                require(not any(_exists(task / name) for name in ('verified_commit.json', 'verified_commit.json.pending')),
                        'Interrupted verified submission lacks a terminal; will not rerun it')
                history = run / 'interrupted'
                history.mkdir(exist_ok=True)
                archive = Path(mkdtemp(prefix=f'{item["ordinal"]:03}-', dir=history))
                task.rename(archive / 'unfinished_task')
            _run_task(run, reg, manifest, item)
            receipt = _receipt(run, reg, manifest, item, public)
    else:
        receipt = _receipt(run, reg, manifest, item, public)
    expected = pilot._checkpoint(run, item['ordinal'], item['arm'], item['opaque_id'])
    if _exists(checkpoint):
        require(not _exists(pending_checkpoint) and _matches(checkpoint, expected), 'Committed checkpoint differs')
    else:
        if _exists(pending_checkpoint):
            require(generation.regular_artifact(pending_checkpoint)
                    and pending_checkpoint.read_bytes() == _bytes(expected),
                    'Pending checkpoint differs; preserve it and refuse recovery')
            pending_checkpoint.rename(checkpoint)
        else:
            save(checkpoint, expected)
    return receipt


def _prediction_value(run, reg, receipts):
    order = reg['ordered_tasks']
    shared = validation.paired_receipts(receipts, reg['roster'])
    checkpoints = {}
    for item in order:
        path = _checkpoint_path(run, item)
        require(_matches(path, pilot._checkpoint(run, item['ordinal'], item['arm'], item['opaque_id'])),
                f'Checkpoint does not bind its task: {path.name}')
        checkpoints[path.name] = digest(path)
    views = {a: {} for a in ARMS}
    for arm in ARMS:
        for sid, receipt in receipts[arm].items():
            term, row, _ = receipt
            views[arm][sid] = {'terminal': term['status'], 'view': None if row is None else {
                'bridge_state': row['bridge_audit']['state'],
                'original_tracking_sha256': row['bridge_audit']['source_tracking_sha256'],
                'effective_tracking_sha256': row['bridge_audit']['effective_tracking_sha256'],
                'original_admission_sha256': _sha(row['admission_before_bridge']),
                'effective_admission_sha256': _sha(row['admission']),
                'candidate_input_sha256': row['prediction']['input_hash'] if row['prediction'] else None,
                'randomness_sha256': _sha(row['randomness']) if row['randomness'] is not None else None,
            }}
    return {**reusable._lock_value(run, reg, order, shared),
            'kind': SMOKE_LOCK_KIND if reg['kind'] == SMOKE_KIND else LOCK_KIND,
            'checkpoint_sha256': checkpoints, 'public_files_sha256': load(run / 'public_manifest.json')['files'],
            'job_sha256': {a: digest(run / f'{a}_job.json') for a in ARMS}, 'task_views': views,
            'interrupted_tree': _interrupted_tree(run),
            'output_policy': 'candidate_only'}


def _order_bytes(order):
    return b''.join(canonical_json(row) + b'\n' for row in order)


def _interrupted_tree(run):
    history = run / 'interrupted'
    return generation.artifact_tree(history) if _exists(history) else None


def _publish_predictions(run, reg, manifest, *, data, public):
    lock_path = run / LOCK
    if _exists(lock_path):
        return _verify_lock(run, reg, manifest, data=data, public=public)
    order_path = run / ORDER
    with _scope(run, data, public):
        if not _exists(run):
            reusable._snapshot(run, reg, manifest)
        _snapshot_setup(run, reg, manifest)
        _interrupted_tree(run)
        finishing = any(_exists(p) for p in (order_path, _pending(order_path), _pending(lock_path)))
        if not finishing:
            (run / 'checkpoints').mkdir(exist_ok=True)
        _progress(run, reg, complete=finishing)
        receipts = {a: {} for a in ARMS}
        # Keep the actual worker invocation in this loop; no executor pool,
        # cache, or cross-arm worker reuse. The caller holds the batch flock.
        for item in reg['ordered_tasks']:
            receipts[item['arm']][item['opaque_id']] = _recover_task(run, reg, manifest, item, public)
        _progress(run, reg, complete=True)
        _manifest_pins(manifest, reg, public)
        # The lock commits the digest of execution_order.jsonl, so publish the
        # byte-exact order first. If interrupted here, the complete checkpoints
        # make the next pass a read-only recovery rather than a worker rerun.
        _check_publication(order_path, _order_bytes(reg['ordered_tasks']))
        _publish_bytes(order_path, _order_bytes(reg['ordered_tasks']), resume=True)
        lock = _prediction_value(run, reg, receipts)
        # A corrupt or truncated pending lock is evidence, not a reason to
        # repair it. The already-published order remains a truthful commitment.
        _check_publication(lock_path, _bytes(lock))
        _publish_bytes(lock_path, _bytes(lock), resume=True)
    return lock, receipts


def _verify_lock(run, reg, manifest, *, data, public):
    """No writer, worker launch, or truth input is reachable from this path."""
    require(not any(_exists(run / (p + '.pending')) for p in (LOCK, ORDER)), 'Pending publication in a locked run')
    lock_path = run / LOCK
    pinned_lock = digest(lock_path)
    with _scope(run, data, public):
        _snapshot_setup(run, reg, manifest)
        _manifest_pins(manifest, reg, public)
        _progress(run, reg, complete=True)
        require(digest(run / ORDER) == sha256(_order_bytes(reg['ordered_tasks'])).hexdigest(),
                'Locked execution order differs')
        receipts = {a: {} for a in ARMS}
        for item in reg['ordered_tasks']:
            receipts[item['arm']][item['opaque_id']] = _receipt(run, reg, manifest, item, public)
        lock = _prediction_value(run, reg, receipts)
        require(_matches(lock_path, lock) and digest(lock_path) == pinned_lock, 'Prediction lock differs from replay')
    return lock, receipts


def _presampling_boundary(*, registered=False, generation_started=False):
    batch_paths = (DATA, generation.STAGE)
    forbidden = [_pending(path) for path in batch_paths]
    if not generation_started:
        forbidden.extend(batch_paths)
    existing = [p.name for p in forbidden if _exists(p)]
    if _exists(RUN):
        allowed = {generation.EXECUTION_LOCK, SMOKE.name, GEN_CHECK.name, PRECHECK.name}
        if registered:
            allowed.add(PRESAMPLING.name)
        if generation_started:
            allowed.update({generation.GEN_REG, generation.GEN_SNAPSHOT, generation.GEN_RECEIPT})
        existing.extend(sorted(_names(RUN) - allowed))
    require(not existing, f'Engineering preflight requires a pre-sampling workspace: {existing}')


def _generation_evidence(exp):
    require(not _exists(GEN_CHECK.with_suffix('.json.pending')), 'Pending generation engineering receipt')
    receipt = _read(GEN_CHECK)
    require(set(receipt) == {'contract_sha256', 'probes'} and receipt['contract_sha256'] == _sha(exp)
            and _matches(GEN_CHECK, receipt), 'Generation engineering receipt differs')
    generation.check_preflight_evidence(receipt['probes'])
    return digest(GEN_CHECK)


def _smoke_evidence(exp, lock, receipts):
    require(lock['kind'] == SMOKE_LOCK_KIND and lock['roster'] == list(SMOKE_CASES)
            and lock['terminal_rows'] == len(SMOKE_CASES) * len(ARMS)
            and lock['truth_opened'] is False and lock['output_policy'] == 'candidate_only',
            'Wrong prediction lock for engineering smoke')
    rows = {}
    for sid, expected in SMOKE_CASES.items():
        anchor = lock['shared_tracking_sha256'][sid]
        require(anchor is not None, f'Missing shared source tracking: {sid}')
        rows[sid] = {'original_tracking_sha256': anchor, 'arms': {}}
        for arm in ARMS:
            detail = f'{arm}/{sid}'
            terminal, result, replayed = receipts[arm][sid]
            require(result is not None and terminal['status'] == replayed == expected[arm],
                    f'Unexpected cold-start smoke terminal: {detail}: {terminal["status"]}')
            state = 'control' if arm == 'UA' else expected['bridge']
            audit = result['bridge_audit']
            require(audit['state'] == state and bool(audit['links']) == (state == 'applied')
                    and result['output_policy'] == 'candidate_only', f'Unexpected smoke branch: {detail}')
            wall, process = terminal['verified_commit_wall_s'], terminal['process_wall_s']
            pred = result['prediction']
            require((pred is None and replayed == 'refused')
                    or (replayed == 'candidate' and pred and pred['confirmation_policy'] == 'candidate_only'
                        and pred['state'] == 'candidate_only'), f'Unexpected smoke candidate output: {detail}')
            affine_wall = pred['diagnostics']['affine_shortlist']['wall_s'] if pred else None
            require(_wall(wall) and wall < exp['resources']['wall_s']
                    and _wall(process) and process < exp['resources']['outer_s']
                    and (affine_wall is None or 0 <= affine_wall < exp['scoring']['affine_wall_limit_s']),
                    f'Cold-start resource gate failed: {detail}')
            rows[sid]['arms'][arm] = {'terminal': replayed, 'bridge_state': state, 'links': len(audit['links']),
                                     'verified_commit_wall_s': wall, 'process_wall_s': process, 'affine_wall_s': affine_wall}
    return rows


def _preflight_value(exp, reg, manifest):
    generator_sha = _generation_evidence(exp)
    lock, receipts = _verify_lock(SMOKE, reg, manifest, data=generation.previous.DATA, public=generation.previous.PUBLIC)
    return {'kind': PREFLIGHT_KIND, 'contract_sha256': _sha(exp), 'known_exclusion_families': generation.KNOWN,
            'generation_evidence_sha256': generator_sha, 'smoke_lock_sha256': digest(SMOKE / LOCK),
            'smoke_tasks': lock['terminal_rows'], 'public_fixtures': _smoke_evidence(exp, lock, receipts),
            'truth_opened': False, 'fresh_roster_drawn': False, 'may_score': False, 'output_policy': 'candidate_only'}


def _verify_preflight_unlocked(exp, *, generation_started=False):
    """Recompute the engineering receipt from the public lock, without launching a worker."""
    _presampling_boundary(registered=_exists(PRESAMPLING), generation_started=generation_started)
    require(not _exists(PRECHECK.with_suffix('.json.pending')), 'Pending engineering preflight receipt')
    require(not _exists(GEN_CHECK.with_suffix('.json.pending')), 'Pending generation engineering receipt')
    reg, manifest = _smoke_manifest(exp)
    value = _preflight_value(exp, reg, manifest)
    require(_matches(PRECHECK, value), 'Published engineering preflight differs from replay')
    _presampling_boundary(registered=_exists(PRESAMPLING), generation_started=generation_started)
    return value


def _registration_value(exp, preflight_value):
    return {
        'kind': 'ua_bridge_pair_presampling_registration_v1',
        'batch_id': ID,
        'role': 'fresh_dev_only',
        'experiment_contract_sha256': _sha(exp),
        'generation_contract_sha256': _sha(exp['generation_contract']),
        'protocol_sha256': exp['protocol_sha256'],
        'source_sha256': exp['source_sha256'],
        'engineering_generation_sha256': preflight_value['generation_evidence_sha256'],
        'engineering_preflight_sha256': digest(PRECHECK),
        'engineering_preflight_replay_sha256': _sha(preflight_value),
        'resources': dict(exp['resources']),
        'output_policy': 'candidate_only',
        'may_open_truth': False,
        'may_score': False,
        'release_authorized': False,
        'slots': exp['generation_contract']['slots'],
        'arms_in_slot_order': exp['generation_contract']['arms_in_slot_order'],
        'paths': {'run': RUN.relative_to(ROOT).as_posix(),
                  'data': DATA.relative_to(ROOT).as_posix(),
                  'stage': generation.STAGE.relative_to(ROOT).as_posix()},
    }


def _validate_registration(expected):
    require(not _exists(_pending(PRESAMPLING)), 'Pending pre-sampling registration')
    require(_exists(PRESAMPLING), 'Missing pre-sampling registration')
    require(_matches(PRESAMPLING, expected),
            'Pre-sampling registration differs from the replayed engineering gate')


def _pending(path):
    return path.with_name(path.name + '.pending')


def _check_publication(path, expected):
    pending = _pending(path)
    require(not (_exists(path) and _exists(pending)), f'Ambiguous publication: {path.name}')
    for candidate in (path, pending):
        if _exists(candidate):
            require(generation.regular_artifact(candidate) and candidate.read_bytes() == expected,
                    f'Publication differs; preserve it and refuse recovery: {candidate.name}')


def _publish_bytes(path, expected, *, resume=False):
    """Write under the exclusive guard; only checked, byte-exact pending output may resume."""
    pending = _pending(path)
    if resume:
        _check_publication(path, expected)
        if _exists(path):
            return
    else:
        require(not _exists(path) and not _exists(pending), f'Publication already exists: {path.name}')
    if not _exists(pending):
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(expected)
            stream.flush()
            os.fsync(stream.fileno())
    _check_publication(path, expected)
    require(not _exists(path), f'Publication already exists: {path.name}')
    # An exact pending file could have survived a crash before its first fsync.
    fd = os.open(pending, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    pending.rename(path)
    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    require(generation.regular_artifact(path) and path.read_bytes() == expected,
            'Published artifact differs from the checked byte sequence')


def _verify_presampling_registration(exp, *, generation_started=False):
    value = _verify_preflight_unlocked(exp, generation_started=generation_started)
    registration = _registration_value(exp, value)
    _validate_registration(registration)
    return {'engineering_preflight': value, 'registration': registration}


def _verified_presampling(exp):
    """Reconstruct the checked experiment and evidence for the locked generation path."""
    evidence = _verify_presampling_registration(exp, generation_started=True)
    reg = evidence['registration']
    pins = {GEN_CHECK.name: reg['engineering_generation_sha256'],
            PRECHECK.name: reg['engineering_preflight_sha256'], PRESAMPLING.name: digest(PRESAMPLING)}
    return exp, pins, evidence['engineering_preflight']


def verify_preflight(exp):
    """Recompute engineering evidence under a shared, non-creating lock."""
    with generation.batch_guard(RUN, write=False):
        return _verify_preflight_unlocked(_checked_experiment(exp))


def verify_registration(exp):
    with generation.batch_guard(RUN, write=False):
        return _verify_presampling_registration(_checked_experiment(exp))['registration']


def register(exp):
    """Freeze pre-sampling commitments only; this command never samples or scores."""
    generation.require_host(writer=True)
    # Registration can never be the operation that creates the run directory/lock.
    with generation.batch_guard(RUN, write=True):
        exp = _checked_experiment(exp)
        require(not any(_exists(p) for p in (DATA, generation.STAGE)),
                'Registration requires that no new batch or stage exists')
        preflight_value = _verify_preflight_unlocked(exp)
        registration = _registration_value(exp, preflight_value)
        if _exists(PRESAMPLING):
            _validate_registration(registration)
        else:
            _publish_bytes(PRESAMPLING, _bytes(registration))
        return registration


def _batch_guard():
    return generation.batch_guard(RUN, write=True, create=not _exists(RUN))


def preflight(exp):
    generation.require_host(writer=True)
    _presampling_boundary()
    with _batch_guard():
        exp = _checked_experiment(exp)
        _presampling_boundary()
        if _exists(PRECHECK):
            return _verify_preflight_unlocked(exp)
        reg, manifest = _smoke_manifest(exp)
        affine.old.runner._host_resources(exp['max_parallel_tasks'])
        if not _exists(GEN_CHECK):
            probes = generation.preflight(exp)
            generation.check_preflight_evidence(probes)
            _presampling_boundary()
            save(GEN_CHECK, {'contract_sha256': _sha(exp), 'probes': probes})
        _generation_evidence(exp)
        _publish_predictions(SMOKE, reg, manifest, data=generation.previous.DATA, public=generation.previous.PUBLIC)
        value = _preflight_value(exp, reg, manifest)
        check_hashes(ROOT, exp['source_sha256'])
        _presampling_boundary()
        save(PRECHECK, value)
        require(_matches(PRECHECK, value), 'Published preflight receipt is not the checked byte sequence')
        return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=STEPS)
    step = parser.parse_args(argv).step
    require(sys.executable == generation.PY, 'Use the registered shuangxing environment')
    require(step not in ('preflight', 'register') or _screen(), f'Use the dedicated screen {generation.SCREEN}')
    require(step == 'contract' or all(os.environ.get(k) == '1' for k in THREAD_ENV),
            'Use one numerical thread for the public engineering checks')
    exp = execution_contract()
    if step == 'contract':
        print('UA_BRIDGE_PAIR_CONTRACT', _sha(exp), flush=True)
    elif step == 'preflight':
        preflight(exp)
        print('UA_BRIDGE_PAIR_ENGINEERING_PASSED', digest(PRECHECK), flush=True)
    elif step == 'verify-preflight':
        verify_preflight(exp)
        print('UA_BRIDGE_PAIR_ENGINEERING_VERIFIED', digest(PRECHECK), flush=True)
    elif step == 'register':
        register(exp)
        print('UA_BRIDGE_PAIR_PRESAMPLING_REGISTERED', digest(PRESAMPLING), flush=True)
    else:
        verify_registration(exp)
        print('UA_BRIDGE_PAIR_PRESAMPLING_VERIFIED', digest(PRESAMPLING), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
