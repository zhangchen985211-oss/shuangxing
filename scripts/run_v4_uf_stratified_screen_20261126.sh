#!/usr/bin/env bash
set -euo pipefail
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
MODE=${1:?use preflight or experiment}
case "$MODE" in
  preflight) [[ ${STY#*.} == shuangxing_v4_uf_stratified_preflight_20261126 ]];;
  experiment) [[ ${STY#*.} == shuangxing_v4_uf_stratified_20261126 ]];;
  *) exit 2;;
esac
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
mkdir -p runs/logs
LOG="runs/logs/20261126_v4_uf_stratified_${MODE}_${STY%%.*}.log"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>>runs/.20261126_v4_uf_stratified_v1.pipeline.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
ENTRY=scripts/run_v4_uf_stratified_20261126.py
"$PY" -B -u "$ENTRY" contract
if [[ $MODE == preflight ]]; then
  "$PY" -B -m pytest -q -o addopts= -p no:cacheprovider \
    dualstar_assoc/tests/test_v4_uf_stratified_pipeline.py \
    dualstar_assoc/tests/test_v4_fullwindow_refit_20261126.py \
    dualstar_assoc/tests/test_v4_cu_f0_doublefit_full_tracking.py \
    dualstar_assoc/tests/test_v4_static_pose_append{,_scoring,_generation,_trial,_replay}.py \
    dualstar_assoc/tests/test_v4_fresh_dev_cu_contract.py
  "$PY" -B -u "$ENTRY" preflight
else
  for STEP in register predict score verify; do
    "$PY" -B -u "$ENTRY" "$STEP"
  done
fi
