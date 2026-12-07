#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated uniform-refit smoke screen}"
[[ ${STY#*.} == shuangxing_v4_cl_uniform_refit_smoke_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cl_uniform_refit_smoke_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -u -m pytest -q -o addopts= -p no:cacheprovider \
    dualstar_assoc/tests/test_v4_cl_uniform_refit_pilot.py \
    dualstar_assoc/tests/test_v4_cl_uniform_refit_pilot_scoring.py \
    dualstar_assoc/tests/test_v4_cl_postlock_diagnostics.py \
    dualstar_assoc/tests/test_v4_cl_beam_refit_verification.py \
    dualstar_assoc/tests/test_v4_fresh_dev_cl.py \
    dualstar_assoc/tests/test_v4_fresh_dev_cl_scoring.py
"$PY" -B -u scripts/run_v4_cl_uniform_refit_20261124.py prepare
"$PY" -B -u scripts/run_v4_cl_uniform_refit_20261124.py smoke
printf 'UNIFORM_REFIT_PILOT_SMOKE_VERIFIED\n'
