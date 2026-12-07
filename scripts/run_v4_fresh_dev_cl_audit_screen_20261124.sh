#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated C/L diagnostic screen}"
[[ ${STY#*.} == shuangxing_v4_fresh_dev_cl_audit_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
PIPELINE_LOG=runs/logs/20261124_v4_fresh_dev_cl_pipeline_screen.log
LOG=runs/logs/20261124_v4_fresh_dev_cl_audit_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\nWaiting for verified C/L scoring\n' "$STY"
until [[ -s ${PIPELINE_LOG}.exit ]]; do
    (( SECONDS < 7200 ))
    screen -S shuangxing_v4_fresh_dev_cl_pipeline_20261124 -Q windows >/dev/null 2>&1 \
        || [[ -s ${PIPELINE_LOG}.exit ]]
    sleep 5
done
[[ $(<"${PIPELINE_LOG}.exit") == 0 ]]
grep -Fq 'C_L_DEVELOPMENT_PIPELINE_VERIFIED' "$PIPELINE_LOG"
"$PY" -B -u scripts/audit_v4_fresh_dev_cl_20261124.py write
"$PY" -B -u scripts/audit_v4_fresh_dev_cl_20261124.py verify
