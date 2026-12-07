#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_f16_wedge_proposal_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys,numpy,scipy; print(sys.executable,sys.version); print(f"numpy={numpy.__version__} scipy={scipy.__version__}")'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider reports/test_f16_wedge_proposal_20261121.py dualstar_assoc/tests/test_f16_local.py
"$PY" reports/audit_f16_wedge_proposal_20261121.py prepare
"$PY" reports/audit_f16_wedge_proposal_20261121.py run
"$PY" reports/audit_f16_wedge_proposal_20261121.py verify
