#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated full-window double-fit screen}"
[[ ${STY#*.} == shuangxing_v4_cu_f0_doublefit_full_tracking_20261124 ]]
[[ ${1:-all} =~ ^(all|predict|score|verify)$ && ${2:-} =~ ^[a-zA-Z0-9_]*$ && $# -le 2 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cu_f0_doublefit_full_tracking${2:+_$2}_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
case ${1:-all} in
    all)
        for mode in predict score verify; do
            "$PY" -B -u scripts/audit_v4_cu_f0_doublefit_full_tracking_20261124.py "$mode"
        done ;;
    *) "$PY" -B -u scripts/audit_v4_cu_f0_doublefit_full_tracking_20261124.py "$1" ;;
esac
