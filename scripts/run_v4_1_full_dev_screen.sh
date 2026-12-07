#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated named screen}"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261120_v4_1_full_dev_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
sha256sum -c reports/20261120_v4_1_full_dev_v1_registration.json.sha256
printf '\nFocused synthetic/contract regression\n'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/{test_v4_1_full_dev,test_v4_1_dev_preflight,test_v4_candidate_metrics,test_v4_f0_tracking}.py
printf '\nFull-frame dev generation / public isolation / cold chain / locked dev scoring\n'
"$PY" scripts/run_v4_1_full_dev.py run
"$PY" scripts/run_v4_1_full_dev.py verify
printf '\nSource/config-only full regression (no datasets, labels or analysis receipts)\n'
"$PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
with TemporaryDirectory(prefix="v41-full-code-") as tmp:
    dst = Path(tmp)
    for name in ("dualstar_assoc", "scripts", "docs", "configs", "env"):
        shutil.copytree(root / name, dst / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.egg-info"))
    env = {**os.environ, "PYTHONPATH": f"{dst}/dualstar_assoc:{dst}/scripts"}
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "dualstar_assoc/tests"],
                   cwd=dst, env=env, check=True)
PY
