#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

log=runs/logs/20261122_f16_wide_rotation_support_v1_screen.log
set -o noclobber
exec > "$log" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "$log.exit"' EXIT

export PYTHONPATH="$PWD/dualstar_assoc:$PWD/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=/home/ps/anaconda3/envs/shuangxing/bin/python
printf 'screen=%s\n' "$STY"
"$py" -B -c 'import sys; print(sys.executable, sys.version)'

audit=reports/f16_wide_rotation_audit_20261122.py
"$py" -B "$audit" register
"$py" -B -m pytest -q -o addopts= -p no:cacheprovider reports/test_f16_wide_rotation_support_20261122.py
"$py" -B "$audit" run
"$py" -B "$audit" verify
"$py" -B reports/audit_f16_wedge_product_boundary_20261122.py verify
