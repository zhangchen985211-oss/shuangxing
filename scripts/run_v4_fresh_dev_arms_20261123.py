"""Register, run, and verify the four fresh-development prediction arms."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import run_v4_1_dev_preflight as base
import run_v4_1_full_dev as dev
from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.io.v4_reader import read_public_sequence
from dualstar.io.v4_candidate import canonical_json
from v4_1_dev_public_probe import public_arrays
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, namespace_ids, pair_windows
import v4_fresh_dev_arms as arms
import v4_fresh_dev_arm_worker as worker
import v4_fresh_dev_arm_scoring as scoring

ROOT = Path(__file__).resolve().parents[1]
BATCH = '20261123_v4_fresh_dev_v1'
ID = '20261123_v4_fresh_dev_arms_v1'
SCREEN = 'shuangxing_v4_fresh_dev_arms_20261123'
DATA = ROOT / 'data/v4_fresh_dev' / BATCH
PUBLIC = DATA / 'payload/anonymous_stage'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
LOCK = 'predictions_frozen.json'
WORKER = 'scripts/v4_fresh_dev_arm_worker.py'
MEMORY = dev.MEMORY_BYTES
WALL = dev.BUDGET_S
OUTER = 65.
FILE_BYTES = 64 * 2**20

APP = (*dev.APP, WORKER, 'scripts/v4_fresh_dev_arms.py',
       'dualstar_assoc/dualstar/f0_exact.py', 'dualstar_assoc/dualstar/f0_background_exact.py',
       'dualstar_assoc/dualstar/baselines/g0_v4_seed_trace.py',
       'dualstar_assoc/dualstar/baselines/g0_v4_k3_joint.py')
APP = tuple(dict.fromkeys(APP))


def _runtime():
    versions = dev.versions()
    versions.pop('executable')
    return versions


def _source_hashes():
    paths = (*APP, 'scripts/run_v4_fresh_dev_arms_20261123.py',
             'scripts/run_v4_fresh_dev_arms_scoring_20261123.py', 'scripts/v4_fresh_dev_arm_scoring.py',
             'scripts/run_v4_fresh_dev_arms_screen_20261123.sh',
             'scripts/run_v4_fresh_dev_arms_score_screen_20261123.sh',
             'scripts/run_v4_fresh_dev_arms_smoke_screen_20261123.sh',
             'scripts/run_v4_fresh_dev_arms_regression_screen_20261123.sh',
             'scripts/v4_1_dev_evaluate.py', 'scripts/v4_1_g1_entry_qa.py',
             'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py',
             'dualstar_assoc/dualstar/search/assignment.py',
             'dualstar_assoc/tests/test_v4_candidate_metrics.py',
             'dualstar_assoc/tests/test_v4_fresh_dev_arms.py',
             'dualstar_assoc/tests/test_v4_fresh_dev_scoring.py')
    return {path: digest(ROOT / path) for path in dict.fromkeys(paths)}


def _registration():
    receipt_path = Path('runs/20261123_v4_fresh_dev_v1/generation_receipt.json')
    receipt = load(ROOT / receipt_path)
    require(digest(ROOT / receipt_path) == '1bbfcdf0106fb6b0998f2bac27ab377a57677dc1df398e305aaa0df5e37ce63c'
            and receipt['status'] == 'FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED'
            and receipt['families'] == 12 and receipt['frames'] == 1464
            and receipt['formal_payload_scores_or_key_mounted'] is False
            and receipt['solver_invoked'] is False and receipt['scoring_authorized'] is False,
            'Fresh development batch is not a verified unscored input')
    require(digest(DATA / 'private/lineage.json') == receipt['lineage_sha256']
            and digest(DATA / 'private/generation_qa.json') == receipt['generation_qa_sha256']
            and digest(DATA / 'anonymous_manifest.json') == receipt['anonymous_manifest_sha256'],
            'Fresh generation metadata differs from its verified receipt')
    lineage = load(DATA / 'private/lineage.json')
    rows = lineage['rows']
    expected = tuple((n, i, .3 if i < 3 else 3.0) for n in (6, 8) for i in range(6))
    require(len(rows) == 12 and tuple((r['n'], r['index'], r['baseline_km']) for r in rows) == expected,
            'Fresh roster or strata changed')
    ids = [r['opaque_id'] for r in rows]
    require(len(ids) == len(set(ids)) and all((PUBLIC / sid / 'algorithm_input').is_dir() for sid in ids),
            'Fresh public roster is incomplete')
    scenes = [{'opaque_id': r['opaque_id'], 'n': r['n'], 'index': r['index'], 'baseline_km': r['baseline_km']}
              for r in rows]
    job = {arm: worker.job_config(arm) for arm in arms.ARMS}
    return {'kind': ID, 'role': 'fresh_dev_only', 'batch_id': BATCH, 'roster': ids, 'scenes': scenes,
            'arms': {arm: arms.configuration(arm) for arm in arms.ARMS}, 'jobs': job,
            'scoring': scoring.configuration(arms.ARMS),
            'wall_s': WALL, 'outer_s': OUTER, 'memory_bytes': MEMORY, 'file_bytes': FILE_BYTES,
            'public_root': DATA.relative_to(ROOT).as_posix(),
            'public_manifest_sha256': digest(DATA / 'anonymous_manifest.json'),
            'generation_receipt_sha256': digest(ROOT / receipt_path), 'source_sha256': _source_hashes(),
            'runtime': _runtime(),
            'may_open_truth': False, 'may_score': False, 'release_authorized': False}


def _manifest(reg):
    rows, files = {}, {}
    expected = load(DATA / 'anonymous_manifest.json')
    for scene in reg['scenes']:
        sid = scene['opaque_id']
        sequence = read_public_sequence(PUBLIC, sid)
        pairs = pair_windows(sequence, dev.job_config()['exposures'])[0]['pairs']
        require(sequence.camera.width == sequence.camera.height == 512
                and sequence.a.timestamps_s.tolist() == dev.TIMESTAMPS
                and sequence.b.timestamps_s.tolist() == dev.TIMESTAMPS
                and pairs == dev.PAIRS, 'Fresh public schedule changed')
        rows[sid] = {'arrays': public_arrays(sequence), 'pairs': pairs, 'n': scene['n'],
                     'baseline_km': scene['baseline_km']}
        for name in ('A.npz', 'B.npz', 'camera.json'):
            relative = f'{sid}/algorithm_input/{name}'
            files[relative] = digest(PUBLIC / relative)
            require(files[relative] == expected[f'anonymous_stage/{relative}'], 'Generated public input changed')
    require(set(expected) == {f'anonymous_stage/{name}' for name in files}, 'Public roster manifest differs')
    return {'role': 'fresh_dev_only', 'release_authorized': False, 'roster': reg['roster'],
            'files': files, 'scenes': rows}


def _check_isolation(sid, iso, host):
    mounts = {path: set(opts.split(',')) for path, opts in iso['mounts']}
    ro = {'/', '/config.json', '/runtime', *base.SYSTEM_RO, *(f'/app/{p}' for p in APP), f'/input/{sid}'}
    rw = {'/dev', '/proc', '/tmp', '/output'}
    require(iso['backend'] == 'bwrap_unshare_all' and iso['read_only'] == dict.fromkeys(READ_ONLY, True)
            and iso['writable'] == {'/output': True, '/tmp': True}
            and iso['unavailable'] == dict.fromkeys(('/home/DATA', '/eval', f'/input/{sid}/evaluation_only'), True)
            and iso['thread_environment'] == dict.fromkeys(THREAD_ENV, '1')
            and set(host) == set(iso['namespaces']) == set(NAMESPACES)
            and all(host[key] != iso['namespaces'][key] for key in NAMESPACES)
            and len(mounts) == len(iso['mounts']) and ro | rw <= mounts.keys()
            and all('ro' in mounts[path] and 'rw' not in mounts[path] for path in ro)
            and all('rw' in mounts[path] and 'ro' not in mounts[path] for path in rw)
            and all(path in ro | rw or path.startswith('/dev/') for path in mounts), 'Worker isolation differs')


def _replay_candidate(pred, batch, observations, expected_method):
    require(pred['confirmation_policy'] == 'candidate_only' and pred['state'] in ('candidate_only', 'undetermined')
            and pred['objective_version'] == joint.v1.VERSION and pred['method'] == expected_method
            and pred['scene_id'] == batch.scene_id and pred['input_hash'] == observations.input_hash,
            'Invalid candidate schema')
    require(type(pred['diagnostics']['timed_out']) is bool
            and ('SOLVER_TIMEOUT' in pred['reason_codes']) == pred['diagnostics']['timed_out'],
            'Candidate timeout flag differs')
    if pred['state'] == 'undetermined':
        require(not pred['predicted_mapping'] and pred['pose'] is None and pred['J'] is None and pred['q'] is None,
                'Undetermined candidate contains a witness')
        return
    edges = pred['predicted_mapping']
    require([edge[0] for edge in edges] == list(batch.ids_a)
            and sorted(edge[1] for edge in edges) == sorted(batch.ids_b), 'Candidate is not a full bijection')
    mapping = [batch.ids_b.index(edge[1]) for edge in edges]
    pose = pred['pose']
    require(isinstance(pose, dict) and set(pose) == {'R', 't'}, 'Candidate pose is missing')
    rotation, translation = np.asarray(pose['R'], dtype=float), np.asarray(pose['t'], dtype=float)
    require(rotation.shape == (3, 3) and translation.shape == (3,) and np.isfinite(rotation).all()
            and np.isfinite(translation).all() and np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-10)
            and abs(np.linalg.det(rotation) - 1.) <= 1e-10 and abs(np.linalg.norm(translation) - 1.) <= 1e-10,
            'Candidate pose witness is invalid')
    value, positive, _ = joint.v1._evaluate(rotation, translation, observations.observations(mapping))
    require(positive and np.isfinite(value.J) and np.isfinite(value.q)
            and np.isclose(value.J, pred['J'], rtol=1e-11, atol=1e-9)
            and np.isclose(value.q, pred['q'], rtol=1e-11, atol=1e-9), 'Candidate pose replay failed')


def _validate_result(run, sid, result, scene, reg, arm):
    job = reg['jobs'][arm]
    require(set(result) == {'opaque_id', 'arm', 'job_sha256', 'isolation', 'arrays', 'resources', 'phase_s',
                            'tracking', 'admission', 'prediction', 'sidecar', 'failure'}
            and result['opaque_id'] == sid and result['arm'] == arm
            and result['job_sha256'] == digest(run / f'{arm}_job.json') and result['arrays'] == scene['arrays'],
            'Worker received different public data or job')
    _check_isolation(sid, result['isolation'], load(run / 'launch.json')['host_namespaces'])
    resources = result['resources']
    require(resources['address_space_limits'] == [MEMORY] * 2 and resources['file_size_limits'] == [FILE_BYTES] * 2
            and set(resources['library_threads']) == {1} and resources['opencv_threads'] == 1
            and resources['versions'] == reg['runtime']
            and 0 < resources['worker_peak_rss_kib'] <= MEMORY // 1024, 'Worker resource receipt differs')
    tracking = result['tracking']
    require(tracking['opaque_id'] == sid and tracking['windows'][0]['pairs'] == dev.PAIRS
            and [(f['camera'], f['frame'], f['timestamp_s']) for f in tracking['frames']]
            == [(side, idx, float(2*idx)) for side in ('A', 'B') for idx in range(22, 39)], 'F0 frames differ')
    sequence = read_public_sequence(PUBLIC, sid)
    batch, decision = dev.admitted(tracking, sequence.camera, job)
    require(decision == result['admission'], 'Admission replay differs')
    if result['failure'] is not None:
        require(batch is not None and result['prediction'] is None and result['failure'] == 'WORKER_ERROR',
                'Invalid worker failure')
        return 'worker_error'
    prediction = result['prediction']
    if batch is None:
        require(prediction is None and result['sidecar'] is None, 'Prediction without admission')
        return 'refused'
    if arm in ('J', 'R'):
        document, missing = arms.middle_document(batch, tracking, sequence.camera)
        middle = result['sidecar']
        if document is None:
            require(prediction is None and middle == {'missing': missing}, 'Missing-middle receipt differs')
            return 'undetermined'
        require(middle == {'document': document}, 'Middle exposure provenance changed')
        bound = joint.attach_middle(batch, document)
        observations = bound
    else:
        require(result['sidecar'] is None, 'Unexpected K=2 sidecar')
        observations = batch
    require(prediction is not None, 'Missing admitted candidate result')
    _replay_candidate(prediction, batch, observations, reg['arms'][arm]['method'])
    if prediction is None or prediction['diagnostics']['timed_out']:
        return 'solver_timeout' if prediction and prediction['diagnostics']['timed_out'] else 'undetermined'
    return 'candidate' if prediction['state'] == 'candidate_only' else 'undetermined'


def _command(arm, run, output, scene, deadline):
    argv = base._command(WORKER, APP, run / f'{arm}_job.json', output, scene=scene)
    snapshots = {f'/app/{path}': str(run / 'app' / path) for path in APP}
    for index, flag in enumerate(argv[:-2]):
        if flag == '--ro-bind' and argv[index + 2] in snapshots:
            argv[index + 1] = snapshots.pop(argv[index + 2])
    require(not snapshots, 'Missing frozen worker source')
    index = argv.index('/usr/bin/prlimit')
    argv.insert(index + 1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    return [*argv, str(deadline), arm]


def _run_scene(arm, sid, run, manifest, reg):
    scene = run / arm / sid
    scene.mkdir(parents=True)
    output = scene / 'payload'
    output.mkdir()
    start = time.monotonic()
    code = None
    error = None
    commit_wall = None
    with (scene / 'worker.log').open('xb') as log:
        deadline = start + WALL
        try:
            pins = {path: expected for path, expected in manifest['files'].items() if path.startswith(sid + '/')}
            for path, expected in pins.items():
                require(digest(PUBLIC / path) == expected, 'Input changed before worker')
            proc = subprocess.run(_command(arm, run, output, PUBLIC / sid, deadline), stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT,
                                  timeout=max(.001, start + OUTER - time.monotonic()), check=False)
            code = proc.returncode
            if code == 0 and time.monotonic() < deadline:
                result_file = output / 'result.json'
                require({p.name for p in output.iterdir()} == {'result.json'}, 'Unexpected worker output')
                state = _validate_result(run, sid, load(result_file), manifest['scenes'][sid], reg, arm)
                write(scene / 'verified_commit.json', {'result_sha256': digest(result_file), 'disposition': state,
                                                       'wall_s': time.monotonic() - start})
                commit_wall = time.monotonic() - start
                status = state if commit_wall < WALL else 'wall_timeout'
            elif time.monotonic() >= deadline:
                status = 'wall_timeout'
            else:
                status = 'worker_error'
        except subprocess.TimeoutExpired:
            status = 'wall_timeout'
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError) as exc:
            status, error = 'receipt_invalid', str(exc)
    files = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
    require(set(files) <= {'result.json', 'result.pending'}, 'Unexpected worker artifact')
    terminal = {'opaque_id': sid, 'arm': arm, 'status': status, 'returncode': code,
                'process_wall_s': time.monotonic() - start, 'verified_commit_wall_s': commit_wall,
                'error': error, 'payload_sha256': files}
    write(scene / 'terminal.json', terminal)
    print(f'{arm}/{sid}: {status}; wall={terminal["process_wall_s"]:.3f}s', flush=True)
    require(status != 'receipt_invalid', f'{arm} execution failed for {sid}: {error}')
    return terminal


def _prepare():
    require(not any(os.path.lexists(path) for path in (RUN, REG)), 'Four-arm registration already exists')
    reg = _registration()
    write(REG, reg)
    print(f'Frozen four-arm registration: {REG.relative_to(ROOT)}')


def _run():
    require(os.environ.get('STY', '').partition('.')[2] == SCREEN
            and sys.executable == '/home/ps/anaconda3/envs/shuangxing/bin/python',
            'Use the dedicated four-arm screen and shuangxing environment')
    require(REG.is_file() and not RUN.exists(), 'Missing registration or existing run')
    reg = load(REG)
    require(_registration() == reg, 'Registered sources, configuration, or input metadata changed before run')
    RUN.mkdir(mode=0o700)
    write(RUN / 'launch.json', {'screen': os.environ['STY'], 'host_namespaces': namespace_ids(),
                                'registration_sha256': digest(REG)})
    for path in APP:
        destination = RUN / 'app' / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / path).read_bytes())
        require(digest(destination) == reg['source_sha256'][path], 'Worker source changed during snapshot')
    write(RUN / 'public_manifest.json', _manifest(reg))
    for arm in arms.ARMS:
        write(RUN / f'{arm}_job.json', reg['jobs'][arm])
    manifest = load(RUN / 'public_manifest.json')
    write(RUN / 'public_frozen.json', {'registration_sha256': digest(REG),
                                       'manifest_sha256': digest(RUN / 'public_manifest.json')})
    rows = {(arm, sid): _run_scene(arm, sid, RUN, manifest, reg) for arm in arms.ARMS for sid in reg['roster']}
    allowed = {'candidate', 'refused', 'undetermined', 'solver_timeout', 'wall_timeout', 'worker_error'}
    require(all(row['status'] in allowed for row in rows.values()), 'Four-arm roster not complete')
    shared_tracking = {}
    for sid in reg['roster']:
        tracks = []
        for arm in arms.ARMS:
            folder = RUN / arm / sid
            result = folder / 'payload/result.json'
            commit = folder / 'verified_commit.json'
            if commit.is_file() and result.is_file() and load(folder / 'terminal.json')['status'] != 'wall_timeout':
                tracks.append(load(result)['tracking'])
        if len(tracks) == len(arms.ARMS):
            require(all(track == tracks[0] for track in tracks[1:]),
                    f'Arm-independent front-end tracking differs for {sid}')
            shared_tracking[sid] = sha256(canonical_json(tracks[0])).hexdigest()
        else:
            shared_tracking[sid] = None
    lock = {'registration_sha256': digest(REG), 'roster': reg['roster'], 'arms': list(arms.ARMS),
            'shared_tracking_sha256': shared_tracking,
            'scene_artifacts': {arm: {sid: {path.relative_to(RUN / arm / sid).as_posix(): digest(path)
                                            for path in (RUN / arm / sid).rglob('*') if path.is_file()}
                                     for sid in reg['roster']} for arm in arms.ARMS}}
    write(RUN / LOCK, lock)
    print(f'FOUR_ARM_PREDICTIONS_LOCKED: {len(reg["roster"])} scenes x {len(arms.ARMS)} arms; truth not opened; scoring not run', flush=True)


def _verify():
    reg = load(REG)
    require(_registration() == reg, 'Registered sources, runtime, configuration, or input metadata changed')
    lock = load(RUN / LOCK)
    require(lock['registration_sha256'] == digest(REG) and lock['roster'] == reg['roster']
            and lock['arms'] == list(arms.ARMS), 'Prediction lock differs from registration')
    frozen = load(RUN / 'public_frozen.json')
    require(frozen['registration_sha256'] == digest(REG)
            and frozen['manifest_sha256'] == digest(RUN / 'public_manifest.json'), 'Public lock changed')
    require(_manifest(reg) == load(RUN / 'public_manifest.json'), 'Frozen public inputs changed')
    for path in APP:
        require(digest(RUN / 'app' / path) == reg['source_sha256'][path], 'Worker source snapshot changed')
    for arm in arms.ARMS:
        require(load(RUN / f'{arm}_job.json') == reg['jobs'][arm], 'Arm job changed')
    shared_tracking = {}
    for arm in arms.ARMS:
        for sid in reg['roster']:
            folder = RUN / arm / sid
            files = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*') if p.is_file()}
            require(files == lock['scene_artifacts'][arm][sid], 'Scene artifact changed after lock')
            terminal = load(folder / 'terminal.json')
            require(terminal['opaque_id'] == sid and terminal['arm'] == arm
                    and terminal['status'] in ('candidate', 'refused', 'undetermined', 'solver_timeout',
                                               'wall_timeout', 'worker_error'), 'Invalid locked terminal')
            result_file, commit_file = folder / 'payload/result.json', folder / 'verified_commit.json'
            payload_hashes = {path.name: digest(path) for path in (folder / 'payload').iterdir() if path.is_file()}
            require(payload_hashes == terminal['payload_sha256'], 'Terminal payload hashes differ')
            if commit_file.is_file():
                commit, result = load(commit_file), load(result_file)
                state = _validate_result(RUN, sid, result, load(RUN / 'public_manifest.json')['scenes'][sid], reg, arm)
                require(commit['result_sha256'] == digest(result_file) and commit['disposition'] == state
                        and terminal['status'] in (state, 'wall_timeout'), 'Locked worker commit is invalid')
            else:
                require(terminal['status'] in ('worker_error', 'wall_timeout'),
                        'Missing worker commit for a completed terminal')
    for sid in reg['roster']:
        tracks = []
        for arm in arms.ARMS:
            folder = RUN / arm / sid
            if (folder / 'verified_commit.json').is_file() and load(folder / 'terminal.json')['status'] != 'wall_timeout':
                tracks.append(load(folder / 'payload/result.json')['tracking'])
        if len(tracks) == len(arms.ARMS):
            require(all(track == tracks[0] for track in tracks[1:]),
                    f'Locked shared tracking differs for {sid}')
            shared_tracking[sid] = sha256(canonical_json(tracks[0])).hexdigest()
        else:
            shared_tracking[sid] = None
    require(shared_tracking == lock['shared_tracking_sha256'], 'Shared tracking lock differs')
    print('Four-arm prediction lock replay verified; truth remains unopened')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=('prepare', 'run', 'verify'))
    step = parser.parse_args().step
    if step == 'prepare':
        _prepare()
    elif step == 'run':
        _run()
    else:
        _verify()


if __name__ == '__main__':
    os.umask(0o077)
    main()
