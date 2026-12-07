#!/usr/bin/env bash
set -euo pipefail
: "${STY:?Run the registered experiment in a named screen}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG="$ROOT/runs/logs/20261122_f16_competition_family2_v1_screen.log"
mkdir -p "$ROOT/runs/logs"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
AUDIT=scripts/audit_f16_competition_family2_20261122.py
"$PY" -B -m pytest -q -o addopts='' -p no:cacheprovider \
  reports/test_f16_competition_family2_20261122.py reports/test_f16_partial_boundary_20261122.py \
  reports/test_f16_competition_bridge_v2_20261122.py reports/test_f16_rotation_upper_split_20261122.py \
  reports/test_f16_mapping_obstruction_bridge_20261122.py \
  reports/test_f16_bound_search_n5_20261122.py reports/test_f16_bound_search_20261122.py \
  dualstar_assoc/tests/test_f16_adaptation.py dualstar_assoc/tests/test_f16_search.py \
  dualstar_assoc/tests/test_f16_search_checkpoint.py
"$PY" -B "$AUDIT" prepare
"$PY" -B "$AUDIT" run
"$PY" -B "$AUDIT" verify
