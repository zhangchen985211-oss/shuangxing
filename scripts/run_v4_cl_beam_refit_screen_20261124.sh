#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated uniform beam-refit diagnostic screen}"
[[ ${STY#*.} == shuangxing_v4_cl_beam_refit_v3_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cl_beam_refit_v3_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -u scripts/explore_v4_cl_beam_uniform_refit_20261124.py prepare
"$PY" -B -u scripts/explore_v4_cl_beam_uniform_refit_20261124.py run
"$PY" -B -u scripts/explore_v4_cl_beam_uniform_refit_20261124.py verify
printf 'BEAM_REFIT_PIPELINE_VERIFIED\n'
