#!/usr/bin/env bash
# Launch only in a dedicated named screen. Preserve the exit status beside the log.
set -euo pipefail
: "${STY:?launch this script in a named screen session}"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261120_v4_1_dev_preflight_v1_screen.log
set -o noclobber
exec 3>&1
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"; printf "v4.1 preflight exited %s; %s\n" "$rc" "$LOG" >&3' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
printf 'screen=%s\n' "$STY"; "$PY" -c 'import sys; print(sys.executable, sys.version)'
printf 'Frozen configuration and source verification\n'
sha256sum -c reports/20261120_v4_1_dev_preflight_v1_registration.json.sha256
printf '\nFocused regression\n'
"$PY" -m pytest -q -o addopts='' dualstar_assoc/tests/{test_v4_1_dev_preflight,test_v4_f0,test_v4_candidate_metrics}.py
printf '\nTwo development fixtures\n'
"$PY" scripts/run_v4_1_dev_preflight.py run
"$PY" scripts/run_v4_1_dev_preflight.py verify
printf '\nFull regression, source/config-only copy with no datasets or receipts\n'
"$PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
with TemporaryDirectory(prefix="v41-code-") as tmp:
    dst = Path(tmp)
    for name in ("dualstar_assoc", "scripts", "docs", "configs", "env"):
        shutil.copytree(root / name, dst / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.egg-info"))
    env = {**os.environ, "PYTHONPATH": f"{dst}/dualstar_assoc:{dst}/scripts"}
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "dualstar_assoc/tests"], cwd=dst, env=env, check=True)
PY
