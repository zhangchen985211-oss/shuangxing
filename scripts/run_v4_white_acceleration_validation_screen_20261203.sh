#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ${STY:-} =~ ^[0-9]+\.shuangxing_v4_white_acceleration_validation_v2$ ]]
[[ $# -gt 0 ]]
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$project_root"
validation_python=/home/ps/anaconda3/envs/shuangxing/bin/python
validation_log="runs/logs/v4_white_acceleration_validation_v2_${STY%%.*}.log"
mkdir -p runs/logs
set -o noclobber
exec > "$validation_log" 2>&1
trap 'validation_rc=$?; printf "\nexit_code=%s\n" "$validation_rc"; printf "%s\n" "$validation_rc" > "${validation_log}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project_root/dualstar_assoc:$project_root/scripts:$project_root/reports"
for validation_step in "$@"; do
    printf '\n[%s]\n' "$validation_step"
    "$validation_python" -B -u scripts/run_v4_white_acceleration_validation_20261203.py "$validation_step"
done
