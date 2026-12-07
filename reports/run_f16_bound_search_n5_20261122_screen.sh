#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires screen shuangxing_f16_bound_search_n5_20261122}"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261122_f16_nested_bound_search_n5_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TZ=Asia/Shanghai
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -m pytest -q -o addopts='' -p no:cacheprovider \
  reports/test_f16_bound_search_n5_20261122.py reports/test_f16_bound_search_20261122.py \
  dualstar_assoc/tests/test_f16_search.py dualstar_assoc/tests/test_f16_search_checkpoint.py
"$PY" -B scripts/audit_f16_bound_search_20261122.py verify
"$PY" -B scripts/audit_f16_bound_search_n5_20261122.py prepare
"$PY" -B scripts/audit_f16_bound_search_n5_20261122.py run
"$PY" -B scripts/audit_f16_bound_search_n5_20261122.py verify
