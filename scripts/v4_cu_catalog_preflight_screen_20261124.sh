#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated C/U catalog preflight screen}"
[[ ${STY#*.} == shuangxing_v4_cu_catalog_preflight_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cu_catalog_preflight_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -u - <<'PYTEST'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
ignore = shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info')
with TemporaryDirectory(prefix='v4-cu-catalog-regression-') as temporary:
    clean = Path(temporary)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(root / name, clean / name, ignore=ignore)
    environment = {**os.environ, 'PYTHONPATH': ':'.join(str(clean / name) for name in
                   ('dualstar_assoc', 'dualstar_assoc/tests', 'scripts'))}
    subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider',
                    'dualstar_assoc/tests'], cwd=clean, env=environment, check=True)
PYTEST
"$PY" -B -u scripts/audit_v4_cl_uniform_refit_pilot_20261124.py verify
"$PY" -B -u scripts/audit_v4_cu_fresh_dev_catalog_20261124.py write
"$PY" -B -u scripts/audit_v4_cu_fresh_dev_catalog_20261124.py verify
printf 'V4_CU_CATALOG_PREFLIGHT_PIPELINE_VERIFIED\n'
