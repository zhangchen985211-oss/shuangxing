#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_v4_rank_cov_dev_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
art=$(mktemp -d)
trap 'rc=$?; rm -f -- "$art/accept.json"; rmdir -- "$art"; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
printf '\n=== artificial checks first ===\n'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/test_v4_rank_cov.py
PYTHONPATH="$PYTHONPATH:$ROOT/dualstar_assoc/tests" "$PY" scripts/v4_rank_cov_artificial.py "$art/accept.json"
"$PY" scripts/run_v4_rank_cov_dev.py prepare --artificial "$art/accept.json"
for step in predict score verify; do
  printf '\n=== %s ===\n' "$step"
  "$PY" scripts/run_v4_rank_cov_dev.py "$step"
done
printf '\n=== full source/config-only regression ===\n'
"$PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from run_v4_rank_cov_dev import REG
from v4_candidate_artifacts import check_hashes, load

reg = load(REG)
root = Path.cwd()
with TemporaryDirectory(prefix='v4-rank-cov-tests-') as path:
    dst = Path(path)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(root / name, dst / name, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info'))
    check_hashes(dst, reg['source_sha256'])
    env = {**os.environ, 'PYTHONPATH': f'{dst}/dualstar_assoc:{dst}/scripts'}
    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider', 'dualstar_assoc/tests'],
                   cwd=dst, env=env, check=True)
PY
