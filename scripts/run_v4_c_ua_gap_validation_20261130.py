"""Stage the independent synthetic C/UA/G28 validation. This runner never scores."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import re
import stat
import subprocess
import sys

import register_v4_c_ua_gap_validation_20261130 as protocol
import run_v4_c_ua_pair as parent
import v4_c_ua_gap_policy_20261130 as policy
import v4_c_ua_gap_validation_generation_20261130 as generation
from v4_candidate_artifacts import check_hashes, digest, load, require


ROOT, RUN, DATA, STAGE, PUBLIC = (generation.ROOT, generation.RUN, generation.DATA,
                                  generation.STAGE, generation.PUBLIC)
ID, NAMESPACE, ARMS, SLOTS, KNOWN = (generation.ID, generation.NAMESPACE, generation.ARMS,
                                    generation.SLOTS, generation.KNOWN)
bridge = generation.prior.bridge
artifacts, reusable, executor, bind = parent.artifacts, parent.reusable, parent.executor, parent.bind
LOCK, ORDER, SHARED = parent.LOCK, parent.ORDER, parent.SHARED
ENTRY = 'scripts/run_v4_c_ua_gap_validation_20261130.py'
SCORER = 'scripts/run_v4_c_ua_gap_validation_scoring_20261130.py'
LAUNCHER = 'scripts/run_v4_c_ua_gap_validation_screen_20261130.sh'
POLICY_SOURCE = 'scripts/v4_c_ua_gap_policy_20261130.py'
TESTS = tuple(f'dualstar_assoc/tests/test_v4_c_ua_gap_{suffix}.py' for suffix in (
    'policy', 'validation_generation', 'validation_runner', 'validation_scoring'))
PROTOCOL_REGISTRATION_SHA = 'deb506e077af103b1f09a1ea76910e5d66963677e614425ca3e6dde7bfdfb925'
PARENT_REG = 'runs/v4_c_ua_pair_v1/presampling_registration.json'
OLD_SMOKE = parent.SMOKE
SMOKE_ROOT, SMOKE_PUBLIC = parent.affine.frozen.PUBLIC_ROOT, parent.affine.frozen.PUBLIC_CAMERA
SMOKE, GEN_CHECK, PRECHECK, PRESAMPLING, PRED, REG, RAW_VERIFY, POLICY_LOCK, SCORE = (
    RUN / name for name in ('engineering_smoke', bridge.ENGINEERING_GENERATION, bridge.ENGINEERING_PREFLIGHT,
                            bridge.PRESAMPLING, 'predictions', 'prediction_registration.json',
                            'raw_prediction_verification.json', 'ua_g28_policy_frozen.json', 'scoring'))
SMOKE_KIND = f'{ID}_public_engineering_smoke'
LOCK_KIND = f'{ID}_raw_public_lock'
VERIFY_KIND = f'{ID}_readonly_verification'
STEPS = ('contract', 'preflight', 'verify-preflight', 'register', 'verify-registration',
         'generate', 'predict', 'verify-raw', 'lock-policy', 'verify')
WRITES = {'preflight', 'register', 'generate', 'predict', 'lock-policy'}


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _check_paths():
    fixed = (ROOT / 'runs' / f'20261130_{ID}', ROOT / 'data/v4_fresh_dev' / ID)
    require((RUN, DATA) == fixed == (protocol.RUN, protocol.DATA) == (generation.RUN, generation.DATA)
            and PUBLIC == generation.PUBLIC == DATA / 'payload/anonymous_stage'
            and STAGE == generation.STAGE == DATA.with_name(f'.{ID}.incomplete')
            and all(p.resolve() == p for p in (RUN, DATA, STAGE, PUBLIC))
            and ID != parent.ID and NAMESPACE != generation.prior.NAMESPACE,
            'Unexpected G28 batch paths or namespace')


def _protocol_record():
    # Unlike the protocol-only CLI, this check remains valid after DATA is committed.
    reg, side = RUN / 'registration.json', RUN / 'registration.sha256'
    require(all(bridge.regular_artifact(path) for path in (reg, side)), 'Missing canonical G28 protocol registration')
    require(digest(reg) == PROTOCOL_REGISTRATION_SHA
            and side.read_bytes() == f'{PROTOCOL_REGISTRATION_SHA}  registration.json\n'.encode('ascii'),
            'G28 protocol registration pin differs')
    saved = load(reg)
    require(saved['batch_id'] == ID and saved['namespace'] == NAMESPACE and saved['execution_ready'] is False,
            'Unexpected G28 protocol identity')
    return saved


def _bootstrap_lock(run):
    """Allow initial lock creation only over the two already frozen protocol files."""
    lock = bridge.EXECUTION_LOCK
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700
                and os.path.samestat(info, run.lstat()), 'G28 run directory must be private and canonical')
        if lock in os.listdir(fd):  # Another preflight may have created it.
            return
        require(set(os.listdir(fd)) == {'registration.json', 'registration.sha256'},
                'Cannot bootstrap execution lock over additional artifacts')
        _protocol_record()
        try:
            new = os.open(lock, os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        except FileExistsError:
            pass  # The common guard checks the visible lock before use.
        else:
            try:
                os.fsync(new)
            finally:
                os.close(new)
            os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def batch_guard(run, *, write, create=False):
    """Use one batch-local guard. Read stages cannot create it."""
    _check_paths()
    require(run == RUN and (not create or write), 'G28 guard refuses a foreign path or read-only creation')
    generation.require_host(writer=write)
    if create and not os.path.lexists(run / bridge.EXECUTION_LOCK):
        _bootstrap_lock(run)
    with bridge.batch_guard(run, write=write):
        _protocol_record()
        yield


def execution_contract():
    generation.require_host()
    _check_paths()
    saved = _protocol_record()
    evidence = saved['evidence_sha256']
    registrar = _rel(protocol.ENTRY)
    formal = parent.previous.FORMAL_PINS
    check_hashes(ROOT, {**evidence, **formal, registrar: saved['registration_writer_sha256']})
    old_record = load(ROOT / PARENT_REG)
    old = old_record['execution_contract']
    check_hashes(ROOT, old['source_sha256'])
    require(old['batch_id'] == parent.ID and old_record['known_exclusion_families'] == 444,
            'Unexpected historical C/UA contract')

    jobs = {arm: parent.worker.job_config(arm) for arm in ARMS}
    runtime = executor._runtime()
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    require(jobs == old['jobs'] and runtime == old['runtime'] and resources == old['resources']
            and set(parent.APP) <= old['source_sha256'].keys(), 'Frozen worker or resource contract differs')

    _, gen = generation._inputs('engineering_preflight')
    gen_sources = gen['frozen_sha256']
    design, rule = saved['design'], saved['threshold_rule']
    cells = Counter((n, b) for n, _, b in SLOTS)
    starts = Counter((n, b) for n, i, b in SLOTS if generation.arm_order(i)[0] == 'C')
    require(gen['contract']['slots'] == design['slots']
            and cells == {(n, b): 8 for n in (6, 8) for b in (.3, 3.)}
            and starts == {cell: 4 for cell in cells}
            and len(SLOTS) == design['families'] == 32 and list(ARMS) == design['arms']
            and len(SLOTS) * len(ARMS) == design['paired_prediction_tasks'] == 64
            and KNOWN == gen['known_exclusion_families'] == design['minimum_prior_exclusion_families'] == 476
            and gen['full_source_catalog_coverage'] is False and design['unknown_history_excluded'] is False
            and design['derived_scoring_view'] == policy.POLICY_ID
            and rule['operator'] == '<' and rule['field'] == 'UA.prediction.top2_gap'
            and rule['threshold'] == policy.THRESHOLD == 28.0 and rule['solver_rerun'] is False,
            'Batch design, exclusion count or fixed policy differs')

    # Pin the actual C/UA smoke, not old['smoke_source_sha256'], which refers to its predecessor.
    precheck_path = OLD_SMOKE.parent / bridge.ENGINEERING_PREFLIGHT
    check_hashes(ROOT, {_rel(precheck_path): old_record['engineering_preflight_sha256']})
    smoke_sources = {'public_manifest.json': old['smoke_source_sha256']['public_manifest.json'],
                     LOCK: load(precheck_path)['smoke_lock_sha256']}
    check_hashes(OLD_SMOKE, smoke_sources)
    sources = dict(old['source_sha256'])
    extra = {ENTRY, SCORER, LAUNCHER, POLICY_SOURCE, registrar, generation.PROTOCOL, *TESTS}
    extra.update(p for p in gen_sources if p.startswith('scripts/'))
    sources.update({p: digest(ROOT / p) for p in sorted(extra - sources.keys())})
    require(all(sources[p] == h for p, h in gen_sources.items() if p.startswith('scripts/'))
            and sources[generation.PROTOCOL] == evidence[generation.PROTOCOL] == gen_sources[generation.PROTOCOL_SNAPSHOT],
            'Frozen renderer, host adapter or protocol differs')

    return {
        'kind': f'{ID}_execution_contract', 'batch_id': ID, 'namespace': NAMESPACE,
        'scope': saved['scope'], 'families': len(SLOTS), 'tasks': len(SLOTS) * len(ARMS),
        'known_exclusion_families': KNOWN, 'unknown_history_excluded': False,
        'paths': {name: _rel(p) for name, p in (
            ('run', RUN), ('data', DATA), ('stage', STAGE), ('public', PUBLIC), ('predictions', PRED),
            ('policy_lock', POLICY_LOCK), ('scoring', SCORE))},
        'protocol_sha256': sources[generation.PROTOCOL], 'protocol_registration_sha256': PROTOCOL_REGISTRATION_SHA,
        'prior_evidence_sha256': evidence, 'frozen_formal_receipt_sha256': formal,
        'source_sha256': sources, 'generation_contract': gen['contract'], 'generation_source_sha256': gen_sources,
        'generation_worker_timeouts_s': gen['worker_timeouts_s'], 'worker_allowlist': list(parent.APP),
        'runtime': runtime, 'python_executable': generation.PY, 'resources': resources,
        'jobs': jobs, 'arms': {arm: job['solver'] for arm, job in jobs.items()},
        'max_parallel_families': old['max_parallel_families'], 'smoke_source_sha256': smoke_sources,
        'smoke_roster': list(parent.affine.SMOKE_CASES), 'smoke_parallel_families': 1,
        'policy': {**rule, 'kind': policy.KIND, 'id': policy.POLICY_ID, 'rule': policy.RULE,
                   'source_sha256': sources[POLICY_SOURCE]},
        'scoring': {'primary': saved['primary_contrast'], 'secondary': saved['secondary_contrasts'],
                    'metric_protocol': old['scoring']['protocol'], 'selected_exposures': old['scoring']['selected_exposures'],
                    'commit_wall_limit_s': old['scoring']['commit_wall_limit_s'],
                    'affine_wall_limit_s': old['scoring']['affine_wall_limit_s']},
        'output_policy': 'candidate_only',
        'phase_order': ['preflight', 'register', 'generate', 'predict', 'verify-raw', 'lock-policy',
                        'verify', 'authorize', 'score', 'replay'],
    }


def _checked_experiment(exp):
    expected = execution_contract()
    require(isinstance(exp, dict) and artifacts._bytes(exp) == artifacts._bytes(expected),
            'Caller contract differs from the G28 execution contract')
    return expected


def _require_absent(paths, message):
    require(not any(os.path.lexists(p) or os.path.lexists(artifacts._pending(p)) for p in paths),
            message)


def _no_prediction_artifacts():
    _require_absent((PRED, REG, RAW_VERIFY, POLICY_LOCK, SCORE), 'Cannot start generation after prediction or scoring')


def _no_fresh_artifacts():
    _no_prediction_artifacts()
    _require_absent((DATA, STAGE, *(RUN / p for p in (bridge.GEN_REG, bridge.GEN_SNAPSHOT, bridge.GEN_RECEIPT))),
                    'Engineering preflight and registration must precede generation')


def _matches(path, value, message):
    require(not os.path.lexists(artifacts._pending(path)) and artifacts._matches(path, value), message)


def publish(path, value):
    require(path.is_relative_to(RUN) and path.resolve() == path and path.parent.is_dir(),
            'Refuse publication outside canonical G28 run paths')
    parent.publish(path, value)


def _layout(scenes):
    tasks = ((scene['opaque_id'], arm) for scene in scenes for arm in generation.arm_order(scene['index']))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(tasks, 1)]


def _base_registration(kind, exp, scenes):
    require(kind in (ID, SMOKE_KIND) and exp['batch_id'] == ID and exp['namespace'] == NAMESPACE,
            'Unexpected G28 prediction registration identity')
    roster = [row['opaque_id'] for row in scenes]
    require(len(roster) == len(set(roster)) and all(re.fullmatch(r'S[0-9]{4}', sid) for sid in roster),
            'Invalid anonymous prediction roster')
    return {'kind': kind, 'batch_id': ID, 'namespace': NAMESPACE, 'role': 'fresh_dev_only',
            'scenes': scenes, 'roster': roster, 'ordered_tasks': _layout(scenes),
            **{k: exp[k] for k in ('jobs', 'arms', 'scoring', 'runtime', 'source_sha256', 'output_policy')},
            **exp['resources'], 'experiment_contract_sha256': artifacts._sha(exp),
            'may_open_truth': False, 'may_score': False, 'release_authorized': False}


@contextmanager
def _prediction_scope(run, reg):
    require((run, reg['kind']) in ((SMOKE, SMOKE_KIND), (PRED, ID)) and run.resolve() == run
            and reg['batch_id'] == ID and reg['namespace'] == NAMESPACE,
            'Attempt to mix registered smoke, fresh output or historical paths')
    data, public = (SMOKE_ROOT, SMOKE_PUBLIC) if run == SMOKE else (DATA, PUBLIC)
    with bind(reusable, ID=ID, REG=REG, APP=parent.APP, ARMS=ARMS, RUN=run), \
         bind(executor, RUN=run, APP=parent.APP, WORKER=parent.WORKER, DATA=data, PUBLIC=public,
              _validate_result=parent.validate_result):
        yield public


def _task_path(folder, task):
    return folder / f'{task["ordinal"]:03}.json'


def _task_artifacts(scene):
    names = artifacts._names(scene)
    files = {'terminal.json', 'worker.log'}
    require(files | {'payload'} <= names <= files | {'payload', 'verified_commit.json'},
            'Unexpected public task artifacts')
    payload = artifacts._names(scene / 'payload')
    require(payload <= {'result.json', 'result.pending'}
            and all(bridge.regular_artifact(scene / name) for name in names - {'payload'})
            and all(bridge.regular_artifact(scene / 'payload' / name) for name in payload),
            'Noncanonical public task artifacts')


def _once(run, reg, manifest, task):
    """Write the one-attempt fence before invoking the worker; never replace a missing terminal."""
    sid, arm, ordinal = task['opaque_id'], task['arm'], task['ordinal']
    start = _task_path(run / 'starts', task)
    checkpoint = _task_path(run / 'checkpoints', task)
    scene = run / arm / sid
    if os.path.lexists(start):
        _matches(start, task, f'Invalid start fence: {arm}/{sid}')
        require(bridge.regular_artifact(scene / 'terminal.json'),
                f'Interrupted attempted task; will not rerun {arm}/{sid}')
    else:
        require(not any(os.path.lexists(p) for p in (artifacts._pending(start), scene, checkpoint,
                                                     artifacts._pending(checkpoint))), 'Ambiguous unstarted task')
        publish(start, task)
        executor._run_scene(arm, sid, run, manifest, reg)
    _task_artifacts(scene)
    publish(checkpoint, reusable.pilot._checkpoint(run, ordinal, arm, sid))


def _prediction_value(run, reg, manifest):
    order, roster = _layout(reg['scenes']), reg['roster']
    tasks = {f'{i:03}.json' for i in range(1, len(order) + 1)}
    require(reg['ordered_tasks'] == order and len(order) == len(ARMS) * len(roster)
            and all(artifacts._names(run / name) == tasks for name in ('starts', 'checkpoints'))
            and all(artifacts._names(run / arm) == set(roster) for arm in ARMS), 'Incomplete public task set')
    require(bridge.regular_artifact(run / ORDER) and (run / ORDER).read_bytes() == artifacts._order_bytes(order),
            'Public task order differs')
    for task in order:
        _matches(_task_path(run / 'starts', task), task, 'Raw prediction start fence differs')
        require(bridge.regular_artifact(_task_path(run / 'checkpoints', task)), 'Noncanonical public checkpoint')
        _task_artifacts(run / task['arm'] / task['opaque_id'])
    receipts = reusable._read_receipts(run, reg, manifest, replay_public_worker=True)
    anchors = parent.paired_receipts(receipts, roster)
    lock = parent.lock_value(run, reg, order, anchors)
    lock.update(kind=SMOKE_KIND if run == SMOKE else LOCK_KIND, batch_id=ID, namespace=NAMESPACE,
                output_policy='candidate_only', start_sha256={name: digest(run / 'starts' / name) for name in sorted(tasks)})
    return lock, receipts


def _public_setup(run, reg, manifest, *, complete):
    metadata = {'launch.json', 'public_frozen.json', 'public_manifest.json', *(f'{a}_job.json' for a in ARMS)}
    base = {'app', *metadata}
    progress = {'starts', 'checkpoints', *ARMS, ORDER, LOCK}
    names = artifacts._names(run)
    require(names == base | progress if complete else base <= names <= base | progress | {ORDER + '.pending', LOCK + '.pending'},
            'Incomplete or unexpected public prediction artifacts')
    require(all(bridge.regular_artifact(run / name) for name in metadata), 'Noncanonical public launch metadata')
    reusable._setup(run, reg, manifest)
    require(generation.valid_screen(artifacts._read(run / 'launch.json')['screen']), 'Wrong G28 launch screen')


def _verify_public(run, reg, manifest):
    with _prediction_scope(run, reg) as public:
        artifacts._manifest_pins(manifest, reg, public)
        _public_setup(run, reg, manifest, complete=True)
        lock, receipts = _prediction_value(run, reg, manifest)
        _matches(run / LOCK, lock, 'Raw public predictions differ from replay')
        return lock, receipts


def _predict_public(run, reg, manifest, parallel):
    with _prediction_scope(run, reg) as public:
        artifacts._manifest_pins(manifest, reg, public)
        if not os.path.lexists(run):
            reusable._snapshot(run, reg, manifest)
        _public_setup(run, reg, manifest, complete=False)
        for name in ('starts', 'checkpoints', *ARMS):
            folder = run / name
            folder.mkdir(mode=0o700, exist_ok=True)
            artifacts._names(folder)  # Reject directory aliases before writing.
        order = reg['ordered_tasks']
        artifacts._publish_bytes(run / ORDER, artifacts._order_bytes(order), resume=True)

        def family(tasks):
            for task in tasks:
                _once(run, reg, manifest, task)

        groups = [order[i:i + len(ARMS)] for i in range(0, len(order), len(ARMS))]
        if parallel == 1:
            for tasks in groups:
                family(tasks)
        else:
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                list(pool.map(family, groups))
        lock, _ = _prediction_value(run, reg, manifest)
        publish(run / LOCK, lock)


def _policy_rows(ua, roster):
    require(set(ua) == set(roster), 'UA public receipts differ from the registered roster')
    rows = []
    for sid in roster:
        terminal, result = ua[sid]
        status = terminal['status']
        require((terminal['opaque_id'], terminal['arm']) == (sid, 'UA'), 'Non-UA or mismatched policy input')
        pred = None
        if status == 'candidate':
            candidate = result.get('prediction') if isinstance(result, dict) else None
            require(isinstance(candidate, dict), f'Candidate {sid} is missing its saved prediction')
            pred = {key: candidate.get(key) for key in ('state', 'top2_gap')}
        rows.append({'opaque_id': sid, 'terminal': status, 'prediction': pred})
    return rows


def _smoke_inputs(exp):
    check_hashes(OLD_SMOKE, exp['smoke_source_sha256'])
    manifest = artifacts._read(OLD_SMOKE / 'public_manifest.json')
    require(manifest['roster'] == exp['smoke_roster'], 'Historical public fixture roster differs')
    scenes = [{'opaque_id': sid, 'index': i, **{k: manifest['scenes'][sid][k] for k in ('n', 'baseline_km')}}
              for i, sid in enumerate(manifest['roster'])]
    return _base_registration(SMOKE_KIND, exp, scenes), manifest


def _generation_evidence(exp, actual):
    require(actual == {key: value.decode('ascii') for key, value in generation.PROBE_OUTPUT.items()},
            'No verified catalog/renderer probes for the G28 batch')
    return {'kind': f'{ID}_generation_probes', 'experiment_contract_sha256': artifacts._sha(exp),
            'probes': actual, 'known_exclusion_families': KNOWN, 'fresh_roster_drawn': False}


def _preflight_value(exp):
    probes = artifacts._read(GEN_CHECK)
    _matches(GEN_CHECK, _generation_evidence(exp, probes['probes']), 'Generation probe evidence differs')
    reg, manifest = _smoke_inputs(exp)
    lock, receipts = _verify_public(SMOKE, reg, manifest)
    original = artifacts._read(OLD_SMOKE / LOCK)
    rows = {}
    for sid in reg['roster']:
        require(lock[SHARED][sid] == original[SHARED][sid] and lock[SHARED][sid], 'Public fixture pairing differs')
        rows[sid] = {}
        for arm in ARMS:
            terminal, result = receipts[arm][sid]
            pins = original['scene_artifacts'][arm][sid]
            current = OLD_SMOKE / arm / sid
            check_hashes(current, {name: pins[name] for name in ('terminal.json', 'payload/result.json')})
            expected = load(current / 'payload/result.json')
            expected_terminal = load(current / 'terminal.json')
            require(terminal['status'] == expected_terminal['status'] in ('candidate', 'refused', 'undetermined')
                    and 0 < terminal['verified_commit_wall_s'] < reg['wall_s']
                    and all(result.get(k) == expected.get(k) for k in ('arrays', 'tracking', 'admission', 'frontend_refit')),
                    f'Public engineering fixture differs: {arm}/{sid}')
            pred, reference = result['prediction'], expected['prediction']
            require(parent.affine.old._winner(pred) == parent.affine.old._winner(reference)
                    and (pred is None or pred['top2_gap'] == reference['top2_gap']),
                    f'Frozen engineering output differs: {arm}/{sid}')
            audit = pred['diagnostics'].get('affine_shortlist') if pred is not None else None
            if audit is not None:
                old_audit = reference['diagnostics']['affine_shortlist']
                require(0 <= audit['wall_s'] < reg['scoring']['affine_wall_limit_s']
                        and all(audit[k] == old_audit[k] for k in ('selection', 'selected_original_ranks')),
                        f'Public engineering shortlist differs: {arm}/{sid}')
            rows[sid][arm] = {'status': terminal['status'], 'commit_wall_s': terminal['verified_commit_wall_s'],
                              'affine_wall_s': audit['wall_s'] if audit is not None else None}
    smoke_sha = digest(SMOKE / LOCK)
    policy_smoke = policy.make_policy_lock(batch_id=ID, roster=reg['roster'], raw_prediction_lock_sha256=smoke_sha,
                                          registration_sha256=PROTOCOL_REGISTRATION_SHA,
                                          rows=_policy_rows(receipts['UA'], reg['roster']))
    return {'status': 'PASS_ENGINEERING_PREFLIGHT', 'batch_id': ID, 'namespace': NAMESPACE,
            'experiment_contract_sha256': artifacts._sha(exp), 'generation_probes_sha256': digest(GEN_CHECK),
            'known_exclusion_families': KNOWN, 'smoke_lock_sha256': smoke_sha, 'smoke_cases': rows,
            'smoke_policy_counts': policy_smoke['counts'], 'truth_opened_by_prediction': False, 'fresh_roster_drawn': False}


def _verified_preflight(exp):
    require(bridge.regular_artifact(PRECHECK), 'Missing completed G28 engineering preflight')
    receipt = _preflight_value(exp)
    _matches(PRECHECK, receipt, 'G28 engineering preflight differs from replay')
    return receipt


def preflight(exp):
    _no_fresh_artifacts()
    with batch_guard(RUN, write=True, create=True):
        exp = _checked_experiment(exp)
        _no_fresh_artifacts()
        if os.path.lexists(PRECHECK):
            return _verified_preflight(exp)
        require(not os.path.lexists(PRESAMPLING), 'Presampling exists without a complete preflight')
        parent.runner._host_resources(exp['max_parallel_families'])
        if not os.path.lexists(GEN_CHECK):
            publish(GEN_CHECK, _generation_evidence(exp, generation.preflight(exp)))
        else:
            _matches(GEN_CHECK, _generation_evidence(exp, artifacts._read(GEN_CHECK)['probes']), 'Invalid catalog evidence')
        _no_fresh_artifacts()
        reg, manifest = _smoke_inputs(exp)
        if not os.path.lexists(SMOKE / LOCK):
            _predict_public(SMOKE, reg, manifest, exp['smoke_parallel_families'])
        receipt = _preflight_value(exp)
        _no_fresh_artifacts()
        _checked_experiment(exp)
        publish(PRECHECK, receipt)
        return receipt


def _presampling_value(exp, gate):
    return {'kind': f'{ID}_presampling', 'batch_id': ID, 'namespace': NAMESPACE,
            'execution_contract': exp, 'engineering_preflight_sha256': digest(PRECHECK),
            'engineering_generation_sha256': gate['generation_probes_sha256'],
            'planned_terminal_rows': exp['tasks'], 'known_exclusion_families': KNOWN,
            'output_policy': 'candidate_only', 'fresh_roster_drawn': False}


def _verified_presampling(exp):
    """Called while locked; return the exact preflight and file pins expected by the generator."""
    require(bridge.regular_artifact(PRESAMPLING), 'Missing G28 presampling registration; do not generate')
    gate = _verified_preflight(exp)
    _matches(PRESAMPLING, _presampling_value(exp, gate), 'G28 presampling registration differs from replay')
    return exp, {path.name: digest(path) for path in (GEN_CHECK, PRECHECK, PRESAMPLING)}, gate


def register(exp):
    with batch_guard(RUN, write=True):
        exp = _checked_experiment(exp)
        _no_fresh_artifacts()
        gate = _verified_preflight(exp)
        publish(PRESAMPLING, _presampling_value(exp, gate))
        _verified_presampling(exp)
        return {'status': 'PRESAMPLING_REGISTERED_NOT_SAMPLED', 'presampling_sha256': digest(PRESAMPLING)}


def _prediction_inputs(exp):
    exp, pins, _ = _verified_presampling(exp)
    receipt = generation.verify_generation(exp, pins)
    require(not os.path.lexists(STAGE), 'Cannot predict from an incomplete generation stage')
    scenes = artifacts._read(DATA / 'public_roster.json')
    fields = ('n', 'index', 'baseline_km')
    require(isinstance(scenes, list) and all(set(row) == {'opaque_id', *fields} for row in scenes)
            and tuple(tuple(row[k] for k in fields) for row in scenes) == SLOTS, 'Fresh roster differs from registered slots')
    reg = _base_registration(ID, exp, scenes)
    require(artifacts._names(PUBLIC) == set(reg['roster']), 'Fresh public roster differs')
    reg.update(generation_registration_sha256=receipt['registration_sha256'],
               generation_receipt_sha256=digest(RUN / bridge.GEN_RECEIPT),
               public_roster_sha256=receipt['public_roster_sha256'], generation_qa_sha256=receipt['generation_qa_sha256'],
               public_manifest_sha256=receipt['anonymous_manifest_sha256'], presampling_sha256=pins[PRESAMPLING.name])
    with _prediction_scope(PRED, reg) as public:
        for sid in reg['roster']:
            require(artifacts._names(public / sid) == {'algorithm_input'}
                    and artifacts._names(public / sid / 'algorithm_input') == set(artifacts.PUBLIC_FILES),
                    'Unexpected fresh public directory contents')
        manifest = executor._manifest(reg)
    return reg, manifest


def _locked_raw(exp):
    reg, manifest = _prediction_inputs(exp)
    _matches(REG, reg, 'Missing or changed G28 prediction registration')
    lock, receipts = _verify_public(PRED, reg, manifest)
    require(lock['terminal_rows'] == exp['tasks'] and lock['truth_opened'] is False
            and lock['registration_sha256'] == digest(REG), 'Incomplete or unbound raw public predictions')
    report = {'kind': f'{VERIFY_KIND}_raw', 'batch_id': ID, 'namespace': NAMESPACE,
              'families': len(reg['roster']), 'tasks': lock['terminal_rows'],
              'prediction_lock_sha256': digest(PRED / LOCK), 'prediction_registration_sha256': digest(REG),
              'presampling_sha256': reg['presampling_sha256'], 'generation_receipt_sha256': reg['generation_receipt_sha256'],
              'truth_opened': False, 'output_policy': 'candidate_only'}
    return reg, lock, receipts, report


def predict(exp):
    with batch_guard(RUN, write=True):
        exp = _checked_experiment(exp)
        require(not any(os.path.lexists(p) for p in (SCORE, RAW_VERIFY, POLICY_LOCK)),
                'Prediction is closed after policy locking or scoring')
        reg, manifest = _prediction_inputs(exp)
        require(os.path.lexists(REG) or not os.path.lexists(PRED), 'Prediction artifacts exist without registration')
        publish(REG, reg)
        if not os.path.lexists(PRED / LOCK):
            parent.runner._host_resources(exp['max_parallel_families'])
            _predict_public(PRED, reg, manifest, exp['max_parallel_families'])
        return _locked_raw(exp)[-1]


def _policy_value(exp, reg, ua, raw_report):
    require(raw_report['batch_id'] == ID and raw_report['presampling_sha256'] == reg['presampling_sha256'],
            'Unexpected raw lock or presampling registration for UA_G28')
    lock = policy.make_policy_lock(batch_id=ID, roster=reg['roster'], rows=_policy_rows(ua, reg['roster']),
                                   raw_prediction_lock_sha256=raw_report['prediction_lock_sha256'],
                                   registration_sha256=reg['presampling_sha256'])
    return {**lock, 'namespace': NAMESPACE, 'protocol_sha256': exp['protocol_sha256'],
            'protocol_registration_sha256': exp['protocol_registration_sha256'],
            'prediction_registration_sha256': raw_report['prediction_registration_sha256'],
            'policy_source_sha256': exp['policy']['source_sha256']}


def independent_verification(step):
    require(step in ('verify-raw', 'verify'), 'Not a read-only verification step')
    return subprocess.run([generation.PY, '-B', '-u', str(ROOT / ENTRY), step], cwd=ROOT,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True).stdout


def lock_policy(exp):
    generation.require_host(writer=True)
    independent = independent_verification('verify-raw')
    with batch_guard(RUN, write=True):
        exp = _checked_experiment(exp)
        require(not os.path.lexists(SCORE), 'Scoring started before policy locking')
        reg, _, receipts, raw_report = _locked_raw(exp)
        require(independent == artifacts._bytes(raw_report), 'Independent raw prediction verification differs')
        locked_policy = _policy_value(exp, reg, receipts['UA'], raw_report)
        publish(RAW_VERIFY, raw_report)
        publish(POLICY_LOCK, locked_policy)
        return {'status': 'PUBLIC_G28_POLICY_LOCKED', 'policy_lock_sha256': digest(POLICY_LOCK),
                'counts': locked_policy['counts']}


def locked(exp):
    """Rebuild both locks from raw public artifacts before any scoring metadata is read."""
    reg, raw, receipts, raw_report = _locked_raw(exp)
    _matches(RAW_VERIFY, raw_report, 'Missing or changed independent raw verification')
    locked_policy = _policy_value(exp, reg, receipts['UA'], raw_report)
    _matches(POLICY_LOCK, locked_policy, 'UA_G28 policy lock differs from verified raw UA')
    report = {**raw_report, 'kind': VERIFY_KIND, 'policy_lock_sha256': digest(POLICY_LOCK),
              'policy_source_sha256': exp['policy']['source_sha256'], 'raw_verification_sha256': digest(RAW_VERIFY)}
    return reg, raw, locked_policy, receipts, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=STEPS)
    step = parser.parse_args(argv).step
    generation.require_host(writer=step in WRITES)
    exp = execution_contract()
    if step == 'contract':
        result = {'batch_id': ID, 'families': exp['families'], 'tasks': exp['tasks'],
                  'known_exclusion_families': KNOWN, 'experiment_contract_sha256': artifacts._sha(exp)}
    elif step in ('preflight', 'register', 'predict', 'lock-policy'):
        result = {'preflight': preflight, 'register': register, 'predict': predict, 'lock-policy': lock_policy}[step](exp)
    elif step == 'generate':
        with batch_guard(RUN, write=False):
            _, _, gate = _verified_presampling(_checked_experiment(exp))
        # The generator acquires its own exclusive guard and replays these pins.
        result = generation.generate(exp, gate)
    else:
        with batch_guard(RUN, write=False):
            exp = _checked_experiment(exp)
            if step == 'verify-preflight':
                result = _verified_preflight(exp)
            elif step == 'verify-registration':
                _, pins, _ = _verified_presampling(exp)
                result = {'status': 'PRESAMPLING_VERIFIED', 'presampling_sha256': pins[PRESAMPLING.name]}
            else:
                result = (locked(exp) if step == 'verify' else _locked_raw(exp))[-1]
    check_hashes(ROOT, exp['prior_evidence_sha256'])
    check_hashes(ROOT, exp['frozen_formal_receipt_sha256'])
    sys.stdout.buffer.write(artifacts._bytes(result))


if __name__ == '__main__':
    os.umask(0o077)
    main()
