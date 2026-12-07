#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_tca_joint_artificial_v2_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/test_tca_joint_b1.py
for step in prepare audit verify; do
  "$PY" scripts/audit_tca_joint_bound.py "$step"
done
"$PY" - <<'PY'
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from audit_tca_joint_bound import RUN, ROOT, _registered, _write

registration, _ = _registered()
with TemporaryDirectory(prefix='tca-joint-tests-') as path:
    dst = Path(path)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(ROOT / name, dst / name,
                        ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info'))
    env = {**os.environ, 'PYTHONPATH': f'{dst}/dualstar_assoc:{dst}/scripts'}
    started = perf_counter()
    command = [sys.executable, '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider',
               '--junitxml', str(dst / 'regression.xml'), 'dualstar_assoc/tests']
    subprocess.run(command, cwd=dst, env=env, check=True)
    import xml.etree.ElementTree as ET
    suites = ET.parse(dst / 'regression.xml').getroot()
    _write(RUN / 'regression.json', {'status': 'PASS', 'source_config_only': True,
                                   'tests': sum(int(x.get('tests', 0)) for x in suites),
                                   'failures': sum(int(x.get('failures', 0)) for x in suites),
                                   'errors': sum(int(x.get('errors', 0)) for x in suites),
                                   'wall_s': perf_counter()-started,
                                   'python': sys.executable})
_registered()
PY
