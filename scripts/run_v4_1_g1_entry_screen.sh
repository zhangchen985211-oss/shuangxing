#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated named screen}"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261120_v4_1_g1_entry_v2_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys, numpy; print(sys.executable, sys.version, "NumPy", numpy.__version__)'
sha256sum -c reports/{20261120_v4_1_g1_artificial_results,20261120_v4_1_g1_render_wiring_v1_results,20261120_v4_1_g1_exclusion_v1_results}.sha256
printf '\nFocused entry, exclusion, rendering, sampling and lineage contracts\n'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/{test_v4_1_g1_entry,test_v4_1_g1_exclusion,test_v4_1_g1_rendering,test_v4_1_g1_sampling,test_v4_1_full_dev,test_v4_1_dev_preflight}.py
printf '\nIsolated full-grid fixture entry with write and QA failure cases\n'
"$PY" scripts/run_v4_1_g1_entry.py
sha256sum -c reports/20261120_v4_1_g1_entry_v2_registration.json.sha256
printf '\nFull regression in source/config copy (no datasets or receipts)\n'
"$PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
with TemporaryDirectory(prefix="v41-g1-entry-code-") as tmp:
    dst = Path(tmp)
    for name in ("dualstar_assoc", "scripts", "docs", "configs", "env"):
        shutil.copytree(root / name, dst / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.egg-info"))
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "dualstar_assoc/tests"],
                   cwd=dst, env={**os.environ, "PYTHONPATH": f"{dst}/dualstar_assoc:{dst}/scripts"}, check=True)
PY
