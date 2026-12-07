#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ${STY#*.} == shuangxing_v4_affine_trial_v1 ]]
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG="runs/logs/v4_affine_trial_v1_${STY%%.*}.log"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts:$ROOT/reports"
"$PY" -B -m pytest -q -o addopts= -p no:cacheprovider reports/test{_v4_affine_epipolar_20261127,_screen_v4_affine_epipolar_20261127,_v4_affine_trial}.py
for step in contract preflight register predict score verify; do
  "$PY" -B -u scripts/run_v4_affine_trial.py "$step"
done
