#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG="$ROOT/runs/logs/20261127_f16_native_wedge_integration_v2_registered_screen.log"
mkdir -p "$ROOT/runs/logs"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -B reports/audit_f16_native_wedge_integration_v2.py run
"$PY" -B reports/audit_f16_native_wedge_integration_v2.py verify
"$PY" -B -m pytest -q -o addopts= -p no:cacheprovider \
    reports/test_f16_native_wedge_integration_v2.py \
    reports/test_f16_wedge_product_boundary_20261122.py \
    dualstar_assoc/tests/test_f16_native_search.py \
    dualstar_assoc/tests/test_f16_native_search_v2.py
