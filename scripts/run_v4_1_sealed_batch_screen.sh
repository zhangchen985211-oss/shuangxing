#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated named screen}"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261120_v4_1_sealed_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts" PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf 'screen=%s\n' "$STY"
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider dualstar_assoc/tests/{test_v4_1_sealed_batch,test_v4_1_g1_readiness,test_v4_1_g1_entry,test_v4_1_g1_exclusion,test_v4_1_g1_rendering,test_v4_1_g1_sampling,test_process_supervisor}.py
"$PY" scripts/run_v4_1_sealed_batch.py run
"$PY" scripts/run_v4_1_sealed_batch.py verify
