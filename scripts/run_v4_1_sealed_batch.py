"""Launch G1 only, from an explicitly frozen policy and content-bound source copy."""

import argparse
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import stat
import subprocess
import sys
from zoneinfo import ZoneInfo

import audit_v4_1_g1_readiness as readiness
import v4_1_batch as batch
from dualstar.evaluation.process_supervisor import supervise
from v4_candidate_artifacts import ROOT, digest, load, require


PYTHON = '/home/ps/anaconda3/envs/shuangxing/bin/python'
NAME = 'shuangxing_v41_sealed_v1_20261120'
POLICY = 'docs/审查附件/v4.1正式批执行规格_v1.0.md'
SPEC_LOCK = ROOT / 'reports/20261120_v4_1_sealed_v1_registration.json'
PUBLIC_RECEIPT = ROOT / 'reports/v4_1_sealed_generation_receipt_20261120.json'
PARENT = ROOT / 'data/.v4_1_sealed'
ATTEMPT = PARENT / batch.BATCH_ID
WALL_BUDGET_S = 1200
VERIFY_S = 180
MIN_FREE = 25 * 2**30
PAYLOAD_BUDGET = 8 * 2**30
DISK_RUN_FLOOR = 10 * 2**30
PROCESS_FILE_BYTES = 64 * 2**20
SOURCE_DIR = ROOT / readiness.LEGACY
ARCHIVE_CHECKS = ('reports/20261120_v4_1_g1_readiness_v1_results.sha256',
                  'reports/20261120_v4_1_g1_entry_v2_results.sha256',
                  'reports/20261120_v4_1_g1_project_disk_probe_results.sha256')
SCRIPTS = ('v4_1_batch_worker.py', 'v4_1_batch.py', 'v4_1_full_dev_lineage.py', 'v4_1_dev_family.py',
           'v4_1_g1_entry.py', 'v4_1_g1_entry_qa.py', 'v4_1_g1_rendering.py', 'v4_1_g1_sampling.py',
           'v4_1_g1_exclusion.py', 'v4_candidate_artifacts.py')
PACKAGE = ('dualstar/__init__.py', 'dualstar/io/__init__.py', 'dualstar/io/v4_reader.py')
TOOL_NAMES = ('scripts/run_v4_1_sealed_batch.py', 'scripts/run_v4_1_sealed_batch_screen.sh',
              'dualstar_assoc/dualstar/evaluation/process_supervisor.py', 'dualstar_assoc/tests/test_v4_1_sealed_batch.py', POLICY)
SYSTEM_NAMES = ('/usr/bin/bwrap', '/usr/bin/prlimit')
THREADS = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'), '1')


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, data):
    with path.open('xb') as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    sync_dir(path.parent)


def dump(path, value):
    create(path, batch.json_bytes(value))


def _private_dir(p):
    require(p.resolve() == p, 'Private path may not traverse symlinks')
    st = p.stat()
    require(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid == os.geteuid(), 'Invalid private directory')


def _snapshot_sources():
    return ({f'scripts/{p}': f'scripts/{p}' for p in SCRIPTS}
            | {f'package/{p}': f'dualstar_assoc/{p}' for p in PACKAGE}
            | {f'legacy/src/{p}': f'{readiness.LEGACY}/src/{p}' for p in readiness.SOURCES}
            | {'metadata/manifest.json': f'{readiness.LEGACY}/{readiness.MANIFEST}', 'metadata/dev.json': readiness.FULL,
               'metadata/full_dev_receipt.json': readiness.FULL_RECEIPT})


def registration():
    require(sys.executable == PYTHON, 'Use the existing shuangxing environment')
    for name in ARCHIVE_CHECKS:
        subprocess.run(['/usr/bin/sha256sum', '--check', '--status', '--', name], cwd=ROOT, check=True)
    known = readiness.metadata(ROOT)
    require(known['known_base_family_union'] == 52, 'Local history does not match expected intake')
    files = {}
    for dest, src in _snapshot_sources().items():
        path = ROOT / src
        require(path.is_file() and path.resolve() == path, 'Invalid source snapshot file')
        files[dest] = digest(path)
        if src in known['metadata_and_receipt_sha256']:
            require(files[dest] == known['metadata_and_receipt_sha256'][src], 'Input drifted after metadata audit')
    architecture = {'qualifier': 'candidate_only_private_generation_not_a_score', 'n_families': len(batch.SLOTS),
                    'batch_id': batch.BATCH_ID, 'domain_namespace': batch.NAMESPACE, 'no_replacement': True, **batch.FLAGS}
    return {**architecture, 'legacy_generator_sha256': load(ROOT / readiness.FULL)['legacy']['generator_sha256'],
            'worker_snapshot_sha256': files, 'audit_metadata_sha256': known['metadata_and_receipt_sha256'],
            'tools_sha256': {name: digest(ROOT / name) for name in (*TOOL_NAMES, *ARCHIVE_CHECKS)},
            'system_tools_sha256': {name: digest(Path(name)) for name in SYSTEM_NAMES},
            'python_sha256': digest(Path(PYTHON).resolve(strict=True)), 'python': sys.version.split()[0],
            **{k: version(k) for k in ('numpy', 'scipy', 'pillow', 'threadpoolctl', 'psutil')},
            'qualification_criteria': {'archive_coverage': '52_known_control_families_under_versioned_policy',
                                       'historic_use_not_recorded': 'unknown', 'team_signoff_claimed': False},
            'budget': {'workers': 1, 'generation_wall_s': WALL_BUDGET_S, 'readonly_verify_wall_s': VERIFY_S,
                       'worker_address_space_bytes': 2**31, 'worker_file_size_limit_bytes': PROCESS_FILE_BYTES,
                        'nominal_payload_budget_bytes': PAYLOAD_BUDGET, 'minimum_project_free_at_start_bytes': MIN_FREE,
                       'minimum_free_while_running_bytes': DISK_RUN_FLOOR}}


def _check_registered():
    reg = registration()
    require(load(SPEC_LOCK) == reg and digest(SPEC_LOCK) == batch.commitment(reg), 'Frozen batch registration drifted')
    return reg


def snapshot(root, reg):
    root.mkdir(mode=0o700)
    sync_dir(root.parent)
    for dest, src in _snapshot_sources().items():
        data = (ROOT / src).read_bytes()
        require(sha256(data).hexdigest() == reg['worker_snapshot_sha256'][dest], 'Snapshot input drifted')
        target = root / dest
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        create(target, data)
    dump(root / 'registration.json', reg)
    for p in sorted((p for p in root.rglob('*') if p.is_dir()), key=lambda p: -len(p.parts)):
        sync_dir(p)
    sync_dir(root)


def command(attempt, mode):
    require(mode in ('catalog', 'generate', 'verify'), 'Wrong worker mode')
    cmd = ['/usr/bin/bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--unshare-user', '--cap-drop', 'ALL', '--clearenv']
    for p in ('/usr', '/lib', '/lib64'):
        cmd += ['--ro-bind', p, p]
    cmd += ['--ro-bind', str(Path(sys.prefix).resolve()), '/runtime', '--ro-bind', str(attempt / 'snapshot'), '/frozen',
            '--tmpfs', '/tmp', '--proc', '/proc', '--dev', '/dev']
    if mode != 'catalog':
        bind = '--bind' if mode == 'generate' else '--ro-bind'
        stage = 'bundle' if mode == 'verify' and (attempt / 'bundle').is_dir() else 'stage'
        cmd += ['--ro-bind', str(attempt / 'pre_seed_checks.json'), '/approval.json',
                bind, str(attempt / stage), '/stage', bind, str(attempt / 'events'), '/events']
    cmd += ['--remount-ro', '/', '--chdir', '/tmp']
    for k, v in {**THREADS, 'PATH': '/runtime/bin:/usr/bin', 'PYTHONPATH': '/frozen/package:/frozen/legacy/src',
                 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'TZ': 'Asia/Shanghai'}.items():
        cmd += ['--setenv', k, v]
    return cmd + ['/usr/bin/prlimit', f'--as={2**31}:{2**31}', f'--fsize={PROCESS_FILE_BYTES}:{PROCESS_FILE_BYTES}', '--',
                  '/runtime/bin/python', '-B', '/frozen/scripts/v4_1_batch_worker.py', mode]


def _disk():
    path = ROOT / 'data'
    require(path.resolve() == path and os.access(path, os.W_OK | os.X_OK), 'Project data directory is not writable')
    st = os.statvfs(path)
    free = st.f_bavail * st.f_frsize
    require(path.stat().st_dev == ROOT.stat().st_dev and free >= MIN_FREE and st.f_favail >= 10_000,
            'Project filesystem capacity floor not met')
    require(all(v == resource.RLIM_INFINITY or v >= PROCESS_FILE_BYTES for v in resource.getrlimit(resource.RLIMIT_FSIZE)),
            'Host file size limit incompatible with the worker')
    return {'free_bytes_before_run': free, 'available_inodes_before_run': st.f_favail, 'same_device': True,
            'nominal_payload_budget_bytes': PAYLOAD_BUDGET, 'floor_bytes': MIN_FREE, 'filesystem_free_is_quota': False}


def allocation_probe(attempt):
    # On the actual job filesystem and account, not /tmp. This tests present
    # allocatability, not a sustained quota or reservation during the batch.
    probe = attempt / '.bounded_allocation_probe'
    fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.posix_fallocate(fd, 0, PAYLOAD_BUDGET)
        st = os.fstat(fd)
        require(st.st_size == PAYLOAD_BUDGET and st.st_blocks * 512 >= PAYLOAD_BUDGET,
                'Allocation probe was sparse or incomplete')
        os.fsync(fd)
    finally:
        os.close(fd)
        probe.unlink()
        sync_dir(attempt)
    return PAYLOAD_BUDGET


def _process(attempt, mode, seconds):
    folder = attempt / f'{mode}_supervision'
    folder.mkdir(mode=0o700)
    sync_dir(attempt)
    result = supervise(command(attempt, mode), folder, wall_time_s=seconds, max_rss_mib=2048, cwd=attempt)
    sync_dir(attempt)
    require(result['reason'] == 'success' and result['worker_output_eligible_for_validation'] and result['cleanup']['complete'],
            f'{mode.upper()} stopped; retained supervisor and attempt records, no restart')
    return folder / 'stdout.log', result


def run(reg):
    require(os.environ.get('STY', '').endswith('.' + NAME), 'Use the named screen session for this batch')
    disk = _disk()
    require(not PUBLIC_RECEIPT.exists() and not PUBLIC_RECEIPT.is_symlink(), 'Completion receipt already exists')
    PARENT.mkdir(mode=0o700, exist_ok=True)
    _private_dir(PARENT)
    sync_dir(PARENT.parent)
    require(PARENT.stat().st_dev == (ROOT / 'data').stat().st_dev, 'Private runs must stay on the project disk')
    ATTEMPT.mkdir(mode=0o700)  # Exclusive: any failed run is left intact.
    _private_dir(ATTEMPT)
    sync_dir(PARENT)
    for p in ('stage', 'events'):
        (ATTEMPT / p).mkdir(mode=0o700)
    sync_dir(ATTEMPT)
    dump(ATTEMPT / 'attempt_started.json', {'registration_sha256': digest(SPEC_LOCK), 'batch_id': batch.BATCH_ID,
                                           'screen': os.environ['STY'], **disk, **batch.FLAGS})
    phase = 'snapshot'
    try:
        snapshot(ATTEMPT / 'snapshot', reg)
        phase = 'catalog'
        stdout, _ = _process(ATTEMPT, 'catalog', VERIFY_S)
        evidence = load(stdout)
        require(evidence['legacy_control_families'] == 50 and evidence['consumed_dev_families'] == 2
                and evidence['legacy_manifest_rows_replayed'] == 400 and evidence['legacy_payloads_opened'] is False,
                'Known archive intake did not pass')
        print('G1 catalog: 50 legacy + 2 consumed dev; manifest replay and frozen geometry digest passed', flush=True)
        phase = 'capacity'
        disk['allocation_probe_bytes'] = allocation_probe(ATTEMPT)
        dump(ATTEMPT / 'pre_seed_checks.json', {'catalog': evidence, 'project_disk': disk, 'registration_sha256': digest(SPEC_LOCK),
                                               'generation_authorized': True, 'human_signoff_claimed': False, **batch.FLAGS})
        phase = 'generate'
        _, gen = _process(ATTEMPT, 'generate', WALL_BUDGET_S)
        phase = 'verify'
        stdout, verification = _process(ATTEMPT, 'verify', VERIFY_S)
        receipt = load(stdout)
        require(receipt['status'] == 'BUNDLE_READ_ONLY_VERIFIED' and receipt['families'] == len(batch.SLOTS)
                and receipt['registration_sha256'] == digest(SPEC_LOCK) and receipt['archive'] == evidence
                and all(receipt[k] is False for k in batch.FLAGS), 'Unexpected read-only bundle audit')
        phase = 'commit'
        (ATTEMPT / 'stage').rename(ATTEMPT / 'bundle')
        sync_dir(ATTEMPT)
        sealed = {**receipt, 'status': 'G1_SEALED_GENERATION_PASSED_NO_RELEASE_OR_SCORING', 'generation_authorized': True,
                  'observed_at_shanghai': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                  'project_disk': disk, 'screen': os.environ['STY'], 'runtime': Path(sys.prefix).name,
                  'generation_worker_wall_s': round(gen['elapsed_s'], 3), 'audit_worker_wall_s': round(verification['elapsed_s'], 3),
                  'sampled_peak_combined_rss_mib': round(gen['sampled_peak_rss_mib'], 3), 'old_payloads_opened': False,
                  'human_signoff_claimed': False, 'public_release': False}
        dump(ATTEMPT / 'bundle_commit.json', sealed)
        dump(PUBLIC_RECEIPT, sealed)
        print(batch.json_bytes(sealed).decode(), end='', flush=True)
    except BaseException:
        try:
            dump(ATTEMPT / 'attempt_failed.json', {'status': 'G1_STOPPED_NO_REPLACEMENT', 'phase': phase, **batch.FLAGS})
        finally:
            print(f'G1 stopped in {phase}; no substitute attempt, no release or scoring', flush=True)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=('freeze', 'run', 'verify'))
    args = ap.parse_args()
    os.umask(0o077)
    if args.mode == 'freeze':
        dump(SPEC_LOCK, registration())
        print(f'Frozen G1 plan: {digest(SPEC_LOCK)}')
    elif args.mode == 'run':
        run(_check_registered())
    else:
        _check_registered()
        _private_dir(PARENT)
        _private_dir(ATTEMPT)
        receipt = load(PUBLIC_RECEIPT)
        require(receipt == load(ATTEMPT / 'bundle_commit.json') and not (ATTEMPT / 'attempt_failed.json').exists(), 'No valid commit')
        current = subprocess.run(command(ATTEMPT, 'verify'), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=VERIFY_S, check=True)
        verified = json.loads(current.stdout)
        require(verified['status'] == 'BUNDLE_READ_ONLY_VERIFIED' and all(receipt[k] == v for k, v in verified.items() if k != 'status'),
                'Read-only replay diverged from committed receipt')
        print('Verified sealed G1 batch: no re-rendering, no release, no scores.')


if __name__ == '__main__':
    main()
