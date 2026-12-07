#!/usr/bin/env bash
set -euo pipefail
: "${STY:?Run the verification in a named screen}"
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -B -m pytest -q -o addopts='' -p no:cacheprovider \
  dualstar_assoc/tests/test_f16_native_contract.py \
  dualstar_assoc/tests/test_f16_native_search.py \
  dualstar_assoc/tests/test_f16_public.py \
  dualstar_assoc/tests/test_f16_public_adaptation.py
"$PY" -B scripts/verify_f16_native_epoch_integration_20261122.py
"$PY" -B scripts/audit_f16_public.py verify --run-id 20261119_f16_public_v1
"$PY" -B scripts/audit_f16_public_adaptation.py check --run-id 20261119_f16_public_adaptation_v1
