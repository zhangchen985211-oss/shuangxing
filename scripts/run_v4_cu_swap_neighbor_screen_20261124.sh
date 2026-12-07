#!/usr/bin/env bash
set -euo pipefail
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
[[ ${STY#*.} == shuangxing_v4_cu_swap_neighbor_coverage_20261124 ]]
suffix=${1:-}
[[ $# -le 1 && ( -z $suffix || $suffix =~ ^_(retry|verify)[0-9]+$ ) ]]
LOG=runs/logs/20261124_v4_cu_swap_neighbor${suffix}_screen.log
[[ ! -e "$LOG.exit" && ! -L "$LOG.exit" ]]
set -o noclobber
exec > "$LOG" 2>&1
finish() { local rc=$?; printf '\nexit_code=%s\n' "$rc"; printf '%s\n' "$rc" > "$LOG.exit"; }
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
ulimit -v 2097152
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
if [[ $suffix != _verify* ]]; then
    "$PY" -B -u scripts/audit_v4_cu_swap_neighbor_coverage_20261124.py run
fi
"$PY" -B -u scripts/audit_v4_cu_swap_neighbor_coverage_20261124.py verify
