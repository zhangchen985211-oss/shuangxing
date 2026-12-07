#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated fixed-mapping diagnostic screen}"
[[ ${STY#*.} == shuangxing_v4_cl_fixed_mapping_fit_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261124_v4_cl_fixed_mapping_fit_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -u scripts/audit_v4_cl_fixed_mapping_fit_20261124.py prepare
"$PY" -B -u scripts/audit_v4_cl_fixed_mapping_fit_20261124.py run
"$PY" -B -u scripts/audit_v4_cl_fixed_mapping_fit_20261124.py verify
