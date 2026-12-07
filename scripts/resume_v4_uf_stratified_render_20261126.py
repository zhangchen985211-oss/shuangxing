"""Restore the interrupted render from its already committed key and lineage.

Keep the interrupted payload and the entire registered experiment unchanged.
The isolated worker checks exact lineage bytes before rendering any frame.
"""

import fcntl
import json
import os
from pathlib import Path
import runpy
import secrets
import stat
import subprocess
import sys

import v4_uf_stratified_batch_20261126 as batch
from v4_candidate_artifacts import check_hashes, digest, load, require


ORIGINAL_SCREEN = '4108188.shuangxing_v4_uf_stratified_20261126'
RECOVERY_SCREEN = 'shuangxing_v4_uf_stratified_recovery_20261126'
MOUNT = Path('/interrupted_sampling')
WORKER = Path('/uf-resume.py')
FILES = ('root_key.bin', 'lineage.json')


def _replay_in_isolation():
    cu = batch.cu
    require(Path(__file__).resolve() == WORKER and os.statvfs(MOUNT).f_flag & os.ST_RDONLY
            and not Path('/home/DATA').exists() and {p.name for p in MOUNT.iterdir()} == set(FILES),
            'Recovery input must be allowlisted read-only in the isolated renderer')
    key = (MOUNT / FILES[0]).read_bytes()
    lineage = (MOUNT / FILES[1]).read_bytes()
    require(len(key) == 32 and 0 < len(lineage) < 2**21, 'Incomplete saved sampling state')
    original_record = cu.renderer._record
    key_reused = lineage_replayed = False

    def saved_token(n):
        nonlocal key_reused
        require(n == len(key) and not key_reused, 'Unexpected or repeated draw in recovery')
        key_reused = True
        return key

    def checked_record(path, value):
        nonlocal lineage_replayed
        if path == cu.NEW_STAGE / 'private/lineage.json':
            require(key_reused and not lineage_replayed and cu.renderer._bytes(value) == lineage,
                    'Interrupted lineage differs; no rendering or replacement')
            lineage_replayed = True
            print('UF_SAME_LINEAGE_REPLAYED_BEFORE_RENDER', flush=True)
        return original_record(path, value)

    entry = cu.FROZEN / batch.APP
    with batch.gen._bind(secrets, token_bytes=saved_token), batch.gen._bind(cu.renderer, _record=checked_record):
        sys.argv[:] = [str(entry), '--worker', 'generate']
        runpy.run_path(str(entry), run_name='__main__')
    require(key_reused and lineage_replayed, 'Saved sample did not bind the recovered render')


def _recover():
    import run_v4_uf_stratified_20261126 as trial

    screen = os.environ.get('STY', '')
    require(sys.executable == batch.PY and screen.partition('.')[2] == RECOVERY_SCREEN, 'Use the dedicated recovery screen')
    stage, run, root = batch.STAGE, batch.RUN, batch.ROOT
    guards = (root / 'runs' / f'.{batch.ID}.pipeline.lock', run / 'execution.lock')
    with guards[0].open('a') as pipeline, guards[1].open('a') as execution:
        for lock in (pipeline, execution):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg_path = run / 'generation_registration.json'
        reg = load(reg_path)
        require(reg['screen'] == ORIGINAL_SCREEN and stage.resolve() == stage and stage.is_dir()
                and not any(os.path.lexists(p) for p in (batch.DATA, run / 'generation_receipt.json', trial.PRED))
                and not (stage / 'private/generation_qa.json').exists(), 'Not the incomplete pre-prediction render')
        exp = trial.execution_contract()
        check = trial.preflight_evidence(exp)
        with trial.trial():
            require(load(trial.PRESAMPLING) == trial.runner._presampling(exp), 'Pre-sampling lock changed')
        _, bound = batch._inputs(ORIGINAL_SCREEN, experiment=exp, preflight=check)
        require(bound == reg, 'Recovery would change the registered inputs')
        snapshot = run / 'generation_snapshot'
        reg_sha = digest(reg_path)
        check_hashes(snapshot, {**reg['frozen_sha256'], batch.cu.NEW_REGISTRATION.name: reg_sha})
        inputs = {name: stage / 'private' / name for name in FILES}
        for path in inputs.values():
            st = path.lstat()
            require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                    and st.st_mode & 0o077 == 0, 'Interrupted sampling state is not private and regular')
        hashes = {k: digest(p) for k, p in inputs.items()}
        batch.check_strata(load(inputs['lineage.json'])['rows'])
        prefix = stage.with_name(f'.{batch.ID}.recovery-{screen.partition(".")[0]}')
        archived = stage.with_name(f'.{batch.ID}.interrupted-{ORIGINAL_SCREEN.partition(".")[0]}')
        require(not any(os.path.lexists(p) for p in (prefix, archived)), 'Recovery stage collision')
        note = {'batch_id': batch.ID, 'original_screen': ORIGINAL_SCREEN, 'recovery_screen': screen,
                'registration_sha256': reg_sha, 'sampling_sha256': hashes,
                'recovery_source_sha256': digest(Path(__file__).resolve()),
                'rerender_existing_roster_only': True, 'new_root_key_allowed': False,
                'interrupted_stage_archive': archived.relative_to(root).as_posix()}
        receipt_dir = run / 'recovery'
        receipt_dir.mkdir(mode=0o700, exist_ok=True)
        batch.cu._record(receipt_dir / f'{screen.partition(".")[0]}_start.json', note)
        prefix.mkdir(mode=0o700)
        cmd = batch._command(snapshot, 'generate', prefix)
        entry = f'{batch.cu.FROZEN}/{batch.APP}'
        require(cmd[-3:] == [entry, '--worker', 'generate'], 'Registered renderer command differs')
        cmd[-3:] = [str(WORKER), '--isolated']
        mounts = ['--ro-bind', str(Path(__file__).resolve()), str(WORKER), '--dir', str(MOUNT)]
        for name, path in inputs.items():
            mounts += ['--ro-bind', str(path), str(MOUNT / name)]
        i = cmd.index('--remount-ro')
        cmd[i:i] = mounts
        subprocess.run(cmd, check=True, timeout=reg['worker_timeouts_s']['generation'], stdin=subprocess.DEVNULL)
        check_hashes(prefix / 'private', hashes)
        # Complete the original read-only verification before promoting any recovered payload.
        verified = subprocess.run(batch._command(snapshot, 'verify', prefix), check=True, stdout=subprocess.PIPE,
                                  timeout=reg['worker_timeouts_s']['read_only_verifier'], stdin=subprocess.DEVNULL)
        receipt = json.loads(verified.stdout)
        batch._check_receipt(receipt, batch.ID, batch.KNOWN)
        require(receipt['registration_sha256'] == reg_sha and receipt['lineage_sha256'] == hashes['lineage.json'],
                'Recovered stage failed original binding')
        stage.rename(archived)
        prefix.rename(stage)
        batch.cu._record(receipt_dir / f'{screen.partition(".")[0]}_complete.json', {
            **note, 'verified_frames': receipt['frames'], 'verified_families': receipt['families'],
            'verified_same_lineage': True, 'fresh_roster_drawn': False})
        print('UF_RECOVERY_READY', receipt['families'], receipt['frames'], flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['--isolated']:
        _replay_in_isolation()
    else:
        require(sys.argv[1:] == [], 'Unexpected recovery arguments')
        _recover()
