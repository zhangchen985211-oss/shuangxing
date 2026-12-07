"""One-scene supervision and full-role prediction lock, with no truth reader."""

from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
from time import monotonic
from zoneinfo import ZoneInfo

from audit_v4_1_g2_preflight import scene_view
import run_v4_1_dev_preflight as view
import run_v4_1_full_dev as dev
from run_v4_1_sealed_batch import create, dump, sync_dir
from dualstar.io.v4_reader import read_public_sequence
from v4_1_dev_public_probe import public_arrays
from v4_1_select_inputs import checked_file
from v4_1_select_worker import BUDGET_S, FILE_BYTES, MEMORY_BYTES, PAIRS, TIMESTAMPS, frozen_job
from v4_candidate_artifacts import ROOT, digest, load, require
from v4_f0_worker import namespace_ids, pair_windows

LOCK = 'predictions_frozen.json'
WORKER = 'scripts/v4_1_select_worker.py'
EXTRA = (WORKER, 'dualstar_assoc/dualstar/f0_exact.py', 'dualstar_assoc/dualstar/f0_background_exact.py')
APP = (*dev.APP, *EXTRA)
COMPLETIONS = {'candidate', 'refused', 'undetermined', 'solver_timeout', 'worker_error', 'wall_timeout'}
PAYLOAD = {'result.json', 'result.pending'}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='milliseconds')


def context():
    return {'at': now(), 'uid': os.geteuid(), 'pid': os.getpid(), 'screen': os.environ.get('STY'), 'external_release': False}


def snapshot(run, pins):
    root = run / 'app'
    root.mkdir(mode=0o700)
    for rel in APP:
        path = root / rel
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        create(path, (ROOT / rel).read_bytes())
        require(digest(path) == pins[rel], 'Worker source changed before snapshot')


def command(run, source, payload):
    argv = view._command(WORKER, APP, run / 'job.json', payload, scene=source)
    code = {f'/app/{p}': str(run / 'app' / p) for p in APP}
    for i, flag in enumerate(argv[:-2]):
        if flag == '--ro-bind' and argv[i+2] in code:
            argv[i+1] = code.pop(argv[i+2])
    require(not code, 'Missing worker snapshot bind')
    i = argv.index('/usr/bin/prlimit')
    argv.insert(i+1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    return argv


def public_sequence(inputs, sid):
    seq = read_public_sequence(inputs.public, sid)
    require(seq.camera.width == seq.camera.height == 512 and all(e.timestamps_s.tolist() == TIMESTAMPS for e in (seq.a, seq.b)),
            'Public full exposure grid differs')
    require(pair_windows(seq, frozen_job()['exposures'])[0]['pairs'] == PAIRS, 'Original exposure pairing differs')
    return seq


def validate_result(run, sid, result, seq):
    require(set(result) == {'opaque_id', 'job_sha256', 'isolation', 'arrays', 'resources', 'phase_s', 'tracking',
                            'admission', 'prediction', 'failure'}
            and result['opaque_id'] == sid and result['job_sha256'] == digest(run / 'job.json')
            and result['arrays'] == public_arrays(seq), 'Wrong job, scene or public arrays')
    # Keep the previously exercised mount validator; explicitly account for three new binds.
    iso = result['isolation']
    extra = {f'/app/{rel}' for rel in EXTRA}
    mounts = [(p, set(opts.split(','))) for p, opts in iso['mounts'] if p in extra]
    require(len(mounts) == len(extra) and {p for p, _ in mounts} == extra
            and all('ro' in modes and 'rw' not in modes for _, modes in mounts), 'Exact worker code mounts differ')
    dev.check_isolation(sid, {**iso, 'mounts': [m for m in iso['mounts'] if m[0] not in extra]},
                        load(run / 'launch.json')['host_namespaces'])
    res = result['resources']
    require(res['address_space_limits'] == [MEMORY_BYTES] * 2 and res['file_size_limits'] == [FILE_BYTES] * 2
            and set(res['library_threads']) == {1} and res['opencv_threads'] == 1
            and 0 < res['worker_peak_rss_kib'] <= MEMORY_BYTES // 1024, 'Cold resource receipt differs')
    cfg = frozen_job()
    track = result['tracking']
    require(track['opaque_id'] == sid and track['windows'] == pair_windows(seq, cfg['exposures'])
            and [(f['camera'], f['frame'], f['timestamp_s']) for f in track['frames']] ==
            [(s, i, float(2*i)) for s in ('A', 'B') for i in range(22, 39)], 'F0 frames or windows differ')
    batch, decision = dev.admitted(track, seq.camera, cfg)
    pred, failure = result['prediction'], result['failure']
    require(decision == result['admission'], 'Admission replay differs')
    if batch is None:
        require(pred is None and failure is None, 'Association without admission')
        return 'refused'
    if failure is not None:
        require(pred is None and failure == 'WORKER_ERROR', 'Invalid admitted worker failure')
        return 'worker_error'
    require(pred is not None, 'Missing admitted result')
    dev.replay_pose(pred, batch, cfg['solver'])
    if pred['diagnostics']['timed_out']:
        return 'solver_timeout'
    return 'candidate' if pred['state'] == 'candidate_only' else 'undetermined'


def payload_hashes(folder):
    require(folder.is_dir() and folder.resolve() == folder, 'Invalid scene output directory')
    files = set(p.name for p in folder.iterdir())
    require(len(files) <= 1 and files <= PAYLOAD, 'Unexpected worker artifact')
    # A killed worker can leave an empty pending file. It is hashed but never parsed.
    paths = [checked_file(folder / p) for p in sorted(files)]
    require(all(p.stat().st_size <= FILE_BYTES for p in paths), 'Oversized worker artifact')
    return {p.name: digest(p) for p in paths}


def public_access(run, inputs, sid, grant_sha):
    return {'assigned_role': inputs.role, 'opaque_id': sid, 'grant_sha256': grant_sha, 'purpose': 'verify_and_mount_one_public_scene',
            'public_sha256': inputs.rows[sid]['public_sha256'], 'worker_job_sha256': digest(run / 'job.json')}


def run_scene(run, inputs, sid, grant_sha):
    folder = run / 'cold' / sid
    folder.mkdir(mode=0o700)
    payload = folder / 'payload'
    payload.mkdir(mode=0o700)
    dump(folder / 'input_contact.json', {**public_access(run, inputs, sid, grant_sha), **context()})
    pins = inputs.rows[sid]['public_sha256']
    code = wall = proc_wall = None
    try:
        with (folder / 'worker.log').open('xb') as log:
            # Includes pinned input validation before spawn, child startup/read/solve,
            # host replay after exit and durable commit; OS page cache is not purged.
            start = monotonic()
            stop = start + BUDGET_S
            source = scene_view(inputs.public, sid, pins)
            argv = command(run, source, payload)
            remaining = stop - monotonic()
            status = 'wall_timeout'
            if remaining > 0:
                try:
                    code = subprocess.run([*argv, str(stop)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                          timeout=remaining, check=False).returncode
                except subprocess.TimeoutExpired:
                    pass
            proc_wall = monotonic() - start
            require(code in (None, 0), 'Worker did not produce a verifiable execution (integrity stop)')
            artifacts = payload_hashes(payload)
            if code == 0 and proc_wall < BUDGET_S:
                require(set(artifacts) == {'result.json'}, 'Worker result is missing or pending')
                path = payload / 'result.json'
                scene_view(inputs.public, sid, pins)
                seq = public_sequence(inputs, sid)
                disposition = validate_result(run, sid, load(path), seq)
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
                sync_dir(payload)
                dump(folder / 'verified_commit.json', {'disposition': disposition, 'result_sha256': artifacts[path.name]})
                wall = monotonic() - start
                status = disposition if wall < BUDGET_S else 'wall_timeout'
    except Exception as exc:
        dump(folder / 'terminal.json', {'opaque_id': sid, 'status': 'integrity_stop', 'issue': str(exc),
                                       'returncode': code, 'start_to_exit_or_kill_s': proc_wall})
        raise
    doc = {'opaque_id': sid, 'status': status, 'returncode': code, 'start_to_exit_or_kill_s': proc_wall,
           'start_to_verified_commit_s': wall, 'payload_sha256': artifacts}
    dump(folder / 'terminal.json', doc)
    return doc


def prediction_document(run, inputs):
    require(not (run / 'stopped.json').exists(), 'Stopped attempt cannot score')
    cold = run / 'cold'
    require(cold.is_dir() and cold.resolve() == cold and {p.name for p in cold.iterdir()} == set(inputs.rows),
            'Incomplete or excess role terminals')
    require(load(run / 'inputs.json') == inputs.document() and load(run / 'job.json') == frozen_job(), 'Role or worker job changed')
    paths = ['inputs.json', 'job.json', 'launch.json', 'grant.json', 'registration.json']
    for sid in inputs.rows:
        folder = cold / sid
        names = {p.name for p in folder.iterdir()}
        expected = {'payload', 'worker.log', 'terminal.json', 'input_contact.json'}
        require(folder.resolve() == folder and expected <= names <= expected | {'verified_commit.json'}, 'Incomplete or excess scene artifacts')
        terminal = load(checked_file(folder / 'terminal.json', 2**20))
        require(terminal['status'] in COMPLETIONS and terminal['opaque_id'] == sid, 'Invalid role terminal')
        paths.extend(f'cold/{sid}/{p}' for p in sorted(names - {'payload'}))
        paths.extend(f'cold/{sid}/payload/{p}' for p in payload_hashes(folder / 'payload'))
    return {'assigned_role': inputs.role, 'roster': list(inputs.rows), 'files_sha256': {p: digest(checked_file(run / p)) for p in paths}}


def seal_predictions(run, inputs):
    dump(run / LOCK, prediction_document(run, inputs))
    return digest(run / LOCK)


def verify_terminal(run, inputs, sid):
    folder = run / 'cold' / sid
    row = inputs.rows[sid]
    term = load(folder / 'terminal.json')
    grant_sha = digest(run / 'grant.json')
    contact = load(folder / 'input_contact.json')
    require(all(contact[k] == v for k, v in public_access(run, inputs, sid, grant_sha).items()), 'Public contact does not bind the scene')
    scene_view(inputs.public, sid, row['public_sha256'])
    hashes = payload_hashes(folder / 'payload')
    require(hashes == term['payload_sha256'], 'Terminal payload pins differ')
    wall, proc = term['start_to_verified_commit_s'], term['start_to_exit_or_kill_s']
    require(type(proc) in (int, float) and math.isfinite(proc) and proc >= 0, 'Invalid process clock')
    path = folder / 'verified_commit.json'
    if not path.exists():
        require(term['status'] == 'wall_timeout' and wall is None
                and (term['returncode'] is None or term['returncode'] == 0 and proc >= BUDGET_S),
                'No verified commit or verified timeout')
        return term, None
    commit = load(path)
    require(hashes == {'result.json': commit['result_sha256']} and term['returncode'] == 0
            and type(wall) in (int, float) and math.isfinite(wall) and 0 <= proc < BUDGET_S and proc <= wall,
            'Inconsistent per-scene commit or clocks')
    result = load(folder / 'payload/result.json')
    disp = validate_result(run, sid, result, public_sequence(inputs, sid))
    require(disp == commit['disposition'] and term['status'] == (disp if wall < BUDGET_S else 'wall_timeout'),
            'Terminal disposition or deadline could not be verified')
    return term, result if wall < BUDGET_S else None


def verify_predictions(run, inputs):
    path = checked_file(run / LOCK, 2**20)
    sha = digest(path)
    require(load(path) == prediction_document(run, inputs), 'Incomplete or modified role prediction lock')
    rows = {sid: verify_terminal(run, inputs, sid) for sid in inputs.rows}
    require(digest(path) == sha, 'Role prediction lock changed during public replay')
    return sha, rows


def run_role(run, inputs, reg, grant):
    run.mkdir(mode=0o700)  # Never overwrite or retry a consumed role.
    sync_dir(run.parent)
    try:
        start = monotonic()
        dump(run / 'registration.json', reg)
        dump(run / 'grant.json', grant)
        dump(run / 'launch.json', {**context(), 'host_namespaces': namespace_ids()})
        dump(run / 'job.json', frozen_job())
        dump(run / 'inputs.json', inputs.document())
        snapshot(run, reg['sources_sha256'])
        (run / 'cold').mkdir(mode=0o700)
        g = digest(run / 'grant.json')
        for i, sid in enumerate(inputs.rows, 1):
            doc = run_scene(run, inputs, sid, g)
            wall = doc['start_to_verified_commit_s']
            suffix = f'{wall:.3f} s verified' if wall is not None else 'no verified commit'
            print(f'{inputs.role} {i}/{len(inputs.rows)}: {doc["status"]}; {suffix}', flush=True)
        lock_sha = seal_predictions(run, inputs)
        dump(run / 'role_wall.json', {'start_to_prediction_lock_s': monotonic() - start, 'prediction_lock_sha256': lock_sha})
        print(f'{inputs.role}: complete role prediction lock {lock_sha[:12]}; no truth read', flush=True)
    except BaseException as exc:
        dump(run / 'stopped.json', {**context(), 'status': 'INTEGRITY_OR_SYSTEM_STOP_NO_SCORE', 'reason': type(exc).__name__})
        raise
