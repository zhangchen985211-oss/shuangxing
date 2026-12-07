#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated uniform-refit pilot screen}"
[[ ${STY#*.} == shuangxing_v4_cl_uniform_refit_pilot_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cl_uniform_refit_pilot_screen.log
mkdir -p runs/logs
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -u scripts/run_v4_cl_uniform_refit_20261124.py prepare
"$PY" -B -u scripts/run_v4_cl_uniform_refit_20261124.py run
"$PY" -B -u scripts/run_v4_cl_uniform_refit_20261124.py verify
bash scripts/v4_cl_uniform_refit_pilot_scoring_screen_20261124.sh
printf 'UNIFORM_REFIT_PILOT_PIPELINE_VERIFIED\n'
