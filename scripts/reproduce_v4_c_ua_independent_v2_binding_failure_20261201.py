"""Reproduce the v2 CLI's __main__/module-import path failure without allowing generation."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

from v4_candidate_artifacts import ROOT, require

ID = 'v4_c_ua_independent_replication_v2'
RUN = ROOT / 'runs/20261130_v4_c_ua_independent_replication_v2'
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')


def snapshot():
    rows = {}
    for base in (RUN, DATA, STAGE):
        key = base.relative_to(ROOT).as_posix()
        if not os.path.lexists(base):
            rows[key] = 'ABSENT'
            continue
        for path in sorted(base.rglob('*')):
            relative = path.relative_to(ROOT).as_posix()
            if path.is_symlink():
                rows[relative] = 'SYMLINK:' + os.readlink(path)
            elif path.is_file():
                rows[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows


def reproduce():
    require(not any(os.path.lexists(path) for path in (DATA, STAGE,
            RUN / 'generation_registration.json', RUN / 'generation_receipt.json')),
            'v2 generation artifacts already exist; reproduction is no longer safe')
    before = snapshot()
    code = r'''
import runpy, sys
import v4_c_ua_independent_replication_generation_v2_20261130 as generation
generation.require_host = lambda **kwargs: None
def sentinel(*args, **kwargs):
    raise RuntimeError("LOW_LEVEL_GENERATOR_REACHED")
generation.gen.generate = sentinel
sys.argv = ["scripts/run_v4_c_ua_independent_replication_v2_20261130.py", "generate"]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
    env = os.environ.copy()
    env.update({
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONNOUSERSITE': '1',
        'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'PYTHONPATH': os.pathsep.join((str(ROOT / 'dualstar_assoc'), str(ROOT / 'scripts'),
                                      str(ROOT / 'reports'))),
        'STY': '123.shuangxing_v4_c_ua_independent_replication_v2',
    })
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, env=env,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    output = result.stdout
    after = snapshot()
    require(result.returncode != 0
            and 'Unexpected independent C/UA batch paths or namespace' in output
            and 'LOW_LEVEL_GENERATOR_REACHED' not in output,
            f'v2 binding failure did not reproduce safely: {output[-4000:]}')
    require(before == after and not any(os.path.lexists(path) for path in (DATA, STAGE)),
            'v2 reproduction changed the sampling namespace')
    return {'status': 'PASS_V2_BINDING_FAILURE_REPRODUCED_NO_WRITE',
            'failure_guard': 'Unexpected independent C/UA batch paths or namespace',
            'low_level_generator_reached': False, 'artifact_snapshot_unchanged': True}


if __name__ == '__main__':
    print(reproduce())
