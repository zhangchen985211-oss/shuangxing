#!/usr/bin/env bash
set -euo pipefail
: "${STY:?Run the registered experiment in a named screen}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG="$ROOT/runs/logs/20261122_f16_partial_boundary_v2_screen.log"
mkdir -p "$ROOT/runs/logs"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -B -m pytest -q -o addopts='' -p no:cacheprovider \
  reports/test_f16_partial_boundary_20261122.py \
  reports/test_f16_bound_search_n5_20261122.py \
  reports/test_f16_competition_bridge_v2_20261122.py
AUDIT=scripts/audit_f16_partial_boundary_20261122.py
"$PY" -B "$AUDIT" prepare
"$PY" -B "$AUDIT" run
"$PY" -B "$AUDIT" verify
for PREVIOUS in scripts/audit_f16_competition_bridge_v2_20261122.py \
    scripts/audit_f16_rotation_upper_split_20261122.py scripts/audit_f16_bound_search_n5_20261122.py \
    scripts/audit_f16_bound_search_20261122.py; do
  "$PY" -B "$PREVIOUS" verify
done
