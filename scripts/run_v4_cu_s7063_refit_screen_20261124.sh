#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated S7063 refit screen}"
[[ ${STY#*.} == shuangxing_v4_cu_s7063_refit_20261124 ]]
MODE=${1:-all}
SUFFIX=${2:-$MODE}
[[ $MODE =~ ^(all|run|verify)$ && $SUFFIX =~ ^[a-zA-Z0-9_]+$ && $# -le 2 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cu_s7063_refit_${SUFFIX}_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
run() { prlimit --as=2147483648:2147483648 -- "$PY" -B -u scripts/audit_v4_cu_s7063_refit_20261124.py "$1"; }
if [[ $MODE == all ]]; then
  for phase in run verify; do run "$phase"; done
else
  run "$MODE"
fi
