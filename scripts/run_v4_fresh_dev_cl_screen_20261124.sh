#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated C/L screen}"
[[ ${STY#*.} == shuangxing_v4_fresh_dev_cl_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_fresh_dev_cl_screen.log
mkdir -p runs/logs
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -B -u scripts/run_v4_fresh_dev_cl_20261124.py prepare
"$PY" -B -u scripts/run_v4_fresh_dev_cl_20261124.py run
"$PY" -B -u scripts/run_v4_fresh_dev_cl_20261124.py verify
