#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated repaired scoring regression screen}"
[[ ${STY#*.} == shuangxing_v4_fresh_dev_arms_score_fix_v2_tests_20261123 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261123_v4_fresh_dev_arms_score_fix_v2_regression_screen.log
mkdir -p runs/logs
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -B -u - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
ignores = shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info')
with TemporaryDirectory(prefix='v4-fresh-dev-score-fix-v2-') as tmp:
    clean = Path(tmp)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(root / name, clean / name, symlinks=False, ignore=ignores)
    env = {**os.environ, 'PYTHONPATH': ':'.join(str(clean / name) for name in
           ('dualstar_assoc', 'dualstar_assoc/tests', 'scripts'))}
    subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider',
                    'dualstar_assoc/tests'], cwd=clean, env=env, check=True)
PY
