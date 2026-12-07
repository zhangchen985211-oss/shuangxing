#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_quality_ambiguity_v2_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys,numpy; print(sys.executable,sys.version); print(f"numpy={numpy.__version__}")'
"$PY" reports/audit_quality_ambiguity_20261121_v2.py prepare
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider reports/test_quality_ambiguity_20261121_v2.py dualstar_assoc/tests/test_quality_replay.py
"$PY" reports/audit_quality_ambiguity_20261121_v2.py run
"$PY" reports/audit_quality_ambiguity_20261121_v2.py verify
