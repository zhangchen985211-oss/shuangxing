#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_tca_joint_zero_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/test_tca_joint_b1.py dualstar_assoc/tests/test_tca_joint_zero.py
for step in prepare audit verify; do
  "$PY" scripts/audit_tca_joint_zero.py "$step"
done
"$PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET
from audit_tca_joint_zero import RUN, ROOT, registered, _write

registered()
with TemporaryDirectory(prefix='tca-joint-zero-tests-') as path:
    dst=Path(path)
    for name in ('dualstar_assoc','scripts','docs','configs','env'):
        shutil.copytree(ROOT/name,dst/name,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.egg-info'))
    started=perf_counter()
    env={**os.environ,'PYTHONPATH':f'{dst}/dualstar_assoc:{dst}/scripts'}
    subprocess.run([sys.executable,'-m','pytest','-q','-o','addopts=','-p','no:cacheprovider',
                    '--junitxml',str(dst/'regression.xml'),'dualstar_assoc/tests'],cwd=dst,env=env,check=True)
    suites=ET.parse(dst/'regression.xml').getroot()
    _write(RUN/'regression.json',{'status':'PASS','tests':sum(int(s.get('tests',0)) for s in suites),
                                  'failures':sum(int(s.get('failures',0)) for s in suites),
                                  'errors':sum(int(s.get('errors',0)) for s in suites),
                                  'wall_s':perf_counter()-started,'source_config_only':True,'python':sys.executable})
registered()
PY
