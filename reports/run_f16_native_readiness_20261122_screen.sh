#!/usr/bin/env bash
set -euo pipefail
: "${STY:?Run the native readiness audit in a named screen}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG="$ROOT/runs/logs/20261122_f16_native_readiness_v5_screen.log"
mkdir -p "$ROOT/runs/logs"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
"$PY" -B -m pytest -q -o addopts='' -p no:cacheprovider \
  dualstar_assoc/tests/test_f16_native_contract.py \
  dualstar_assoc/tests/test_f16_native_search.py \
  dualstar_assoc/tests/test_f16_public.py
"$PY" -B scripts/audit_f16_native_readiness_20261122.py

