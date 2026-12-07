"""Verify the frozen v3 pre-generation state-check defect without changing its artifacts."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

from v4_candidate_artifacts import ROOT, require

ID = 'v4_c_ua_independent_replication_v3'
RUN = ROOT / 'runs/20261201_v4_c_ua_independent_replication_v3'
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
            RUN / 'generation_registration.json', RUN / 'generation_receipt.json',
            RUN / 'predictions', RUN / 'scoring')),
            'v3 generated artifacts exist; state-failure reproduction is no longer safe')
    before = snapshot()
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
    })
    result = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/run_v4_c_ua_independent_replication_v3_20261201.py'),
                             'verify'], cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    after = snapshot()
    require(result.returncode != 0
            and 'AttributeError' in result.stdout
            and "has no attribute 'bridge'" in result.stdout,
            f'v3 state-check defect did not reproduce: {result.stdout[-4000:]}')
    require(before == after and not any(os.path.lexists(path) for path in (DATA, STAGE)),
            'v3 state-check reproduction changed the sampling namespace')
    return {'status': 'PASS_V3_STATE_FAILURE_REPRODUCED_NO_WRITE',
            'failure': "AttributeError: gap-validation generation has no attribute 'bridge'",
            'artifact_snapshot_unchanged': True, 'sample_data_absent': True}


if __name__ == '__main__':
    print(reproduce())
