#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 0 || ! ${STY:-} =~ ^[0-9]+\.shuangxing_v4_ua_bridge_pair_v1_guarded_v2$ ]]; then
  printf '%s\n' 'Run this engineering-only launcher in screen shuangxing_v4_ua_bridge_pair_v1_guarded_v2.' >&2
  exit 2
fi
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
mkdir -p runs/logs
LOG="runs/logs/v4_ua_bridge_pair_guarded_v2_${STY%%.*}.log"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts:$ROOT/reports"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -m pytest -q -o addopts= -p no:cacheprovider \
  dualstar_assoc/tests/test_v4_ua_bridge_pair_{generation,worker,validation,scoring,runner}.py \
  dualstar_assoc/tests/test_v4_{tracklet_bridge_probe_v2,paired_randomness}.py
"$PY" -B -u scripts/run_v4_ua_bridge_pair.py contract
"$PY" -B -u scripts/run_v4_ua_bridge_pair.py preflight
"$PY" -B -u scripts/run_v4_ua_bridge_pair.py verify-preflight
