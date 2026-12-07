#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_geometry_dev_gap_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider reports/test_geometry_dev_gap_20261121.py
for phase in prepare producer verifier; do
    "$PY" reports/audit_geometry_dev_gap_20261121.py "$phase"
done
