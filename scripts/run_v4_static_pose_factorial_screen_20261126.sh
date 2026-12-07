#!/usr/bin/env bash
set -euo pipefail
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
[[ ${STY#*.} == shuangxing_v4_static_pose_factorial_20261126 ]]
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
mkdir -p runs/logs
LOG="runs/logs/20261126_v4_static_pose_factorial_${STY%%.*}.log"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>>runs/.20261126_v4_static_pose_factorial_v1.pipeline.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
ENTRY=scripts/run_v4_static_pose_factorial_20261126.py
"$PY" -B -u "$ENTRY" contract
"$PY" -B -m pytest -q -p no:cacheprovider dualstar_assoc/tests/test_v4_static_pose_factorial_trial.py \
  dualstar_assoc/tests/test_v4_static_pose_dev{,_trial}.py dualstar_assoc/tests/test_v4_cl_uniform_refit_pilot{,_scoring}.py \
  dualstar_assoc/tests/test_v4_fresh_dev_cu_contract.py
"$PY" -B -u "$ENTRY" predict
"$PY" -B -u "$ENTRY" score
"$PY" -B -u "$ENTRY" verify
