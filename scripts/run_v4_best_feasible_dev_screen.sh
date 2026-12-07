#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261123_v4_best_feasible_dev_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
art=$(mktemp -d)
trap 'rc=$?; rm -f -- "$art/accept.json"; rmdir -- "$art"; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
printf '\n=== artificial and protocol tests ===\n'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/test_v4_best_feasible_dev.py
"$PY" scripts/v4_best_feasible_artificial.py "$art/accept.json"
"$PY" scripts/run_v4_best_feasible_dev.py prepare --artificial "$art/accept.json"
for step in predict score verify; do
  printf '\n=== %s ===\n' "$step"
  "$PY" scripts/run_v4_best_feasible_dev.py "$step"
done
printf '\n=== full source/config-only regression ===\n'
"$PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from run_v4_best_feasible_dev import REG
from v4_candidate_artifacts import check_hashes, load

root = Path.cwd()
with TemporaryDirectory(prefix='v4-best-feasible-tests-') as temp:
    copied = Path(temp)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(root / name, copied / name, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info'))
    check_hashes(copied, load(REG)['source_sha256'])
    env = {**os.environ, 'PYTHONPATH': f'{copied}/dualstar_assoc:{copied}/dualstar_assoc/tests:{copied}/scripts'}
    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider',
                    'dualstar_assoc/tests'], cwd=copied, env=env, check=True)
PY
