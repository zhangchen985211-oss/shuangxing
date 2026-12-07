"""Probe the project filesystem using disposable byte files only.

No source data, generator, solver, formal output root, or approval material is
opened. Run with the existing project's dualstar_assoc on PYTHONPATH.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from datetime import datetime
from zoneinfo import ZoneInfo

from dualstar.evaluation.process_supervisor import supervise


ROOT = Path(__file__).resolve().parents[1]
INTERRUPTED = '''
import os
from pathlib import Path
import signal
import sys

path = Path(sys.argv[1])
with (path / 'fixture.partial').open('xb') as out:
    out.write(b'synthetic interrupted write\\n')
    out.flush()
    os.fsync(out.fileno())
fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(fd)
finally:
    os.close(fd)
print('synced incomplete fixture', flush=True)
os.kill(os.getpid(), signal.SIGKILL)
'''
ISOLATED = '''
import hashlib
from pathlib import Path
import sys

payload = Path('/input/fixture.bin')
assert hashlib.sha256(payload.read_bytes()).hexdigest() == sys.argv[1]
try:
    with payload.open('r+b'):
        raise AssertionError('fixture input is writable')
except OSError as exc:
    import errno
    assert exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM), exc
for unbound in (sys.argv[2], '/private/marker', '/other/marker'):
    try:
        Path(unbound).stat()
    except FileNotFoundError:
        continue
    raise AssertionError('unbound fixture path is visible')
with Path('/output/fixture.ok').open('xb') as out:
    out.write(b'fixture read-only input verified\\n')
'''


def require(condition, text):
    if not condition:
        raise RuntimeError(text)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_synced(path, data):
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)


def mode(path):
    return f'{stat.S_IMODE(path.stat().st_mode):04o}'


def probe():
    parent = ROOT / 'data'
    require(parent.is_dir() and not parent.is_symlink(), 'Expected the existing project data parent')
    require(ROOT.stat().st_dev == parent.stat().st_dev, 'Project root and data parent are on different devices')
    bwrap = shutil.which('bwrap')
    require(bwrap is not None, 'No isolation probe without bubblewrap')
    disk = os.statvfs(parent)
    original_umask = os.umask(0o077)
    try:
        with TemporaryDirectory(prefix='.v41-g1-project-disk-probe-', dir=parent) as name:
            scratch = Path(name)
            stage, public, private, other, worker, partial, log = (
                scratch / part for part in ('stage', 'anonymous', 'private', 'other', 'worker', 'incomplete', 'receipt')
            )
            require(mode(scratch) == '0700' and scratch.stat().st_uid == os.geteuid(), 'Test root is not owner-only')
            for d in (stage, private, other, worker, partial, log):
                d.mkdir(mode=0o700)
                require(mode(d) == '0700' and d.stat().st_dev == parent.stat().st_dev, 'Unexpected test subtree mode/device')
            sync_dir(scratch)
            sync_dir(parent)

            payload = bytes(range(256)) * 32768  # 8 MiB, not dataset content.
            digest = hashlib.sha256(payload).hexdigest()
            write_synced(stage / 'fixture.bin', payload)
            write_synced(private / 'marker', b'synthetic private marker\n')
            write_synced(other / 'marker', b'synthetic other input\n')
            require(mode(private / 'marker') == '0600', 'Test file is not owner-only')
            stage_identity = (stage.stat().st_dev, stage.stat().st_ino)
            stage.rename(public)  # Both locations are new, under the same test root.
            sync_dir(scratch)
            require(not stage.exists() and (public.stat().st_dev, public.stat().st_ino) == stage_identity,
                    'Staging directory did not move on the same filesystem')
            require(hashlib.sha256((public / 'fixture.bin').read_bytes()).hexdigest() == digest,
                    'Host readback after rename failed')

            runtime = Path(sys.prefix).resolve()
            python = Path(sys.executable).relative_to(sys.prefix)
            command = [bwrap, '--die-with-parent', '--new-session', '--unshare-all', '--unshare-user',
                       '--cap-drop', 'ALL', '--clearenv']
            for system_path in ('/usr', '/lib', '/lib64'):
                command.extend(('--ro-bind', system_path, system_path))
            command.extend(('--ro-bind', str(runtime), '/runtime', '--ro-bind', str(public), '/input',
                            '--bind', str(worker), '/output', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
                            '--remount-ro', '/', '--chdir', '/tmp', f'/runtime/{python}', '-I', '-S', '-B', '-c',
                            ISOLATED, digest, str(private / 'marker')))
            subprocess.run(command, stdin=subprocess.DEVNULL, timeout=20, check=True)
            require({p.name for p in worker.iterdir()} == {'fixture.ok'} and
                    (worker / 'fixture.ok').read_bytes() == b'fixture read-only input verified\n',
                    'Isolated worker output differs')

            result = supervise([sys.executable, '-I', '-S', '-B', '-c', INTERRUPTED, str(partial)],
                               log, wall_time_s=20, max_rss_mib=256, cwd=scratch)
            terminal = json.loads((log / 'terminal.json').read_text(encoding='utf-8'))
            require(result['reason'] == terminal['reason'] == 'worker_error' and
                    result['returncode'] == terminal['returncode'] == -signal.SIGKILL and
                    result['cleanup']['worker_reaped'] and result['cleanup']['complete'] and
                    not result['worker_output_eligible_for_validation'] and
                    not terminal['worker_output_eligible_for_validation'] and
                    mode(log / 'terminal.json') == '0600', 'Unexpected interrupted-worker receipt')
            require({p.name for p in partial.iterdir()} == {'fixture.partial'} and
                    (partial / 'fixture.partial').read_bytes() == b'synthetic interrupted write\n' and
                    (log / 'stdout.log').read_bytes() == b'synced incomplete fixture\n',
                    'Incomplete bytes or worker log did not survive process exit')
        require(not scratch.exists(), 'Temporary probe files were not removed')
    finally:
        os.umask(original_umask)

    return {
        'status': 'PROJECT_DISK_FIXTURE_PASSED_NO_AUTHORIZATION',
        'observed_at_shanghai': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        'screen': os.getenv('STY'), 'environment': Path(sys.prefix).name, 'python': sys.version.split()[0],
        'effective_uid': os.geteuid(), 'parent': 'data/', 'parent_mode': mode(parent), 'scratch_mode': '0700',
        'private_file_mode': '0600', 'workspace_and_scratch_same_device': True,
        'filesystem_available_bytes_before_probe': disk.f_bavail * disk.f_frsize,
        'filesystem_available_inodes_before_probe': disk.f_favail,
        'write_fsync_same_device_rename_sha256_readback_bytes': len(payload),
        'isolated_input_read_ok_write_denied': True, 'unbound_fixture_paths_absent': True,
        'isolated_output_write_ok': True, 'interrupt_signal': 'SIGKILL', 'interrupt_status': terminal['reason'],
        'incomplete_bytes_and_terminal_verified_after_exit': True, 'interrupted_output_eligible': False,
        'scratch_removed': True, 'tested_actual_formal_root': False, 'tested_host_power_loss': False,
        'tested_formal_quota_or_peak': False, 'tested_unconfined_same_uid_isolation': False,
        'generation_authorized': False, 'release_authorized': False, 'scoring_authorized': False,
    }


if __name__ == '__main__':
    print(json.dumps(probe(), indent=2, sort_keys=True, allow_nan=False))
