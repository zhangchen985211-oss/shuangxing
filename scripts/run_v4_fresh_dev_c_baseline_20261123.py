"""Run and lock the frozen K=2 norm_r2 arm on the fresh dev roster only."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_v4_1_dev_preflight as base
import run_v4_1_full_dev as dev
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import namespace_ids


ROOT = Path(__file__).resolve().parents[1]
BATCH = '20261123_v4_fresh_dev_v1'
ID = '20261123_v4_fresh_dev_c_v1'
SCREEN = 'shuangxing_v4_fresh_dev_c_20261123'
DATA = ROOT / 'data/v4_fresh_dev' / BATCH
PUBLIC = DATA / 'payload/anonymous_stage'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
LOCK = 'predictions_frozen.json'
WORKER = 'scripts/v4_1_full_dev_worker.py'
APP = dev.APP
MEMORY = dev.MEMORY_BYTES
WALL = dev.BUDGET_S


def _source_hashes():
    return {p: digest(ROOT / p) for p in dict.fromkeys((*APP, 'scripts/run_v4_fresh_dev_c_baseline_20261123.py'))}


def _registration():
    receipt = load(RUN.parent.parent / BATCH / 'generation_receipt.json') if False else load(RUN.parent.parent / BATCH / 'generation_receipt.json')
    require(receipt['status'] == 'FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED' and receipt['families'] == 12
            and receipt['frames'] == 1464 and receipt['formal_payload_scores_or_key_mounted'] is False,
            'Fresh development batch is not a verified uns cored input')
    lineage = load(DATA / 'private/lineage.json')
    rows = lineage['rows']
    require(len(rows) == 12 and tuple((r['n'], r['index'], r['baseline_km']) for r in rows) ==
            tuple((n, i, .3 if i < 3 else 3.0) for n in (6, 8) for i in range(6)),
            'Fresh roster or strata changed')
    ids = [r['opaque_id'] for r in rows]
    require(len(ids) == len(set(ids)) and all((PUBLIC / sid / 'algorithm_input').is_dir() for sid in ids),
            'Fresh public roster is incomplete')
    scenes = [{'opaque_id': r['opaque_id'], 'n': r['n'], 'index': r['index'], 'baseline_km': r['baseline_km']}
              for r in rows]
    return {'kind': ID, 'role': 'fresh_dev_only', 'batch_id': BATCH, 'roster': ids, 'scenes': scenes,
            'job': dev.job_config(), 'solver_arm': dev.ARM, 'wall_s': WALL, 'memory_bytes': MEMORY,
            'public_root': DATA.relative_to(ROOT).as_posix(), 'public_manifest_sha256': digest(DATA / 'anonymous_manifest.json'),
            'generation_receipt_sha256': digest(RUN.parent.parent / BATCH / 'generation_receipt.json'),
            'source_sha256': _source_hashes(), 'may_open_truth': False, 'may_score': False,
            'release_authorized': False}


def _manifest(reg):
    rows = {}
    files = {}
    for row in reg['scenes']:
        sid = row['opaque_id']
        seq = dev.read_public_sequence(PUBLIC, sid)
        require(seq.camera.width == seq.camera.height == 512 and
                all(x.timestamps_s.tolist() == dev.TIMESTAMPS for x in (seq.a, seq.b)), 'Fresh public schedule changed')
        pairs = base.pair(seq, reg['job']['exposures']) if hasattr(base, 'pair') else dev.PAIRS
        require(pairs == dev.PAIRS, 'Fresh exposure pair contract changed')
        rows[sid] = {'arrays': base.public_arrays(seq), 'pairs': pairs, 'n': row['n'], 'baseline_km': row['baseline_km']}
        for name in ('A.npz', 'B.npz', 'camera.json'):
            files[f'{sid}/algorithm_input/{name}'] = digest(PUBLIC / sid / 'algorithm_input' / name)
    return {'role': 'fresh_dev_only', 'release_authorized': False, 'roster': reg['roster'], 'files': files, 'scenes': rows}


def _run_scene(sid, run, manifest, reg, host):
    scene = run / 'cold' / sid
    scene.mkdir(parents=True)
    output = scene / 'payload'
    output.mkdir()
    argv = base._command(WORKER, APP, run / 'cold_job.json', output, scene=PUBLIC / sid)
    start = time.monotonic()
    status = 'worker_error'
    code = None
    error = None
    wall = None
    with (scene / 'worker.log').open('xb') as log:
        deadline = start + WALL
        try:
            proc = subprocess.run([*argv, str(deadline)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=max(0., deadline - time.monotonic()), check=False)
            code = proc.returncode
            if code == 0:
                result_path = output / 'result.json'
                require({p.name for p in output.iterdir()} == {'result.json'}, 'Unexpected C-arm worker output')
                result_sha = digest(result_path)
                result = load(result_path)
                state = dev.validate_result(run, sid, result, manifest['scenes'][sid], reg['job'])
                wall = time.monotonic() - start
                status = state if wall < WALL else 'wall_timeout'
                write(scene / 'verified_commit.json', {'result_sha256': result_sha, 'disposition': status, 'wall_s': wall})
            else:
                status = 'worker_error'
        except subprocess.TimeoutExpired:
            status = 'wall_timeout'
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError) as exc:
            status, error = 'receipt_invalid', str(exc)
    files = {p.name: digest(p) for p in sorted(output.iterdir())}
    terminal = {'opaque_id': sid, 'status': status, 'returncode': code, 'process_wall_s': time.monotonic() - start,
                'verified_commit_wall_s': wall, 'error': error, 'payload_sha256': files}
    write(scene / 'terminal.json', terminal)
    print(f'{sid}: {status}; wall={terminal["process_wall_s"]:.3f}s', flush=True)
    require(status not in {'worker_error', 'receipt_invalid'}, f'C-arm execution failed for {sid}: {error}')
    return terminal


def _run():
    require(os.environ.get('STY', '').partition('.')[2] == SCREEN and sys.executable == '/home/ps/anaconda3/envs/shuangxing/bin/python',
            'Use the dedicated C-arm screen and shuangxing environment')
    require(not any(os.path.lexists(p) for p in (RUN, REG)), 'C-arm attempt already exists; no rerun')
    reg = _registration()
    RUN.mkdir(mode=0o700)
    write(REG, reg)
    write(RUN / 'launch.json', {'screen': os.environ['STY'], 'host_namespaces': namespace_ids(), 'registration_sha256': digest(REG)})
    write(RUN / 'cold_job.json', reg['job'])
    manifest = _manifest(reg)
    write(RUN / 'public_manifest.json', manifest)
    write(RUN / 'public_frozen.json', {'registration_sha256': digest(REG), 'manifest_sha256': sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()})
    rows = [_run_scene(sid, RUN, manifest, reg, load(RUN / 'launch.json')['host_namespaces']) for sid in reg['roster']]
    require(all(row['status'] in {'candidate', 'refused', 'solver_timeout', 'wall_timeout'} for row in rows), 'C-arm roster not complete')
    lock = {'registration_sha256': digest(REG), 'roster': reg['roster'],
            'scene_artifacts': {sid: {p.relative_to(RUN / 'cold' / sid).as_posix(): digest(p)
                                     for p in (RUN / 'cold' / sid).rglob('*') if p.is_file()}
                               for sid in reg['roster']}}
    write(RUN / LOCK, lock)
    print(f'C_ARM_PREDICTIONS_LOCKED: {len(rows)} scenes; truth not opened; scoring not run', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) != 1:
        raise SystemExit('Unsupported invocation')
    _run()
