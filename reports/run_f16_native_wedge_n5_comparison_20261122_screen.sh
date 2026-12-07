#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261122_f16_native_wedge_n5_comparison_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
printf 'screen=%s\n' "$STY"
"$PY" -B -c 'import sys; print(sys.executable, sys.version)'
"$PY" -B -m pytest -q -o addopts='' -p no:cacheprovider \
    reports/test_f16_original_wedge_20261121_v2.py \
    reports/test_f16_wedge_rotation_bridge_20261121.py \
    reports/test_f16_rotation_upper_split_20261122.py \
    reports/test_f16_bound_search_n5_20261122.py \
    reports/test_f16_native_wedge_n5_comparison_20261122.py
AUDIT=reports/f16_native_wedge_n5_comparison_20261122.py
"$PY" -B "$AUDIT" run
"$PY" -B "$AUDIT" verify
