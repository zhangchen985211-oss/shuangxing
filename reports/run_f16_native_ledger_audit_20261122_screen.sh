#!/usr/bin/env bash
set -euo pipefail
: "${STY:?Run the closeout audit in a named screen}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG="$ROOT/runs/logs/${STY}.log"
mkdir -p "$ROOT/runs/logs"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
"$PY" -B scripts/audit_f16_native_closeout_20261122.py
