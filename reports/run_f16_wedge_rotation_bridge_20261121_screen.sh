#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_f16_wedge_rotation_bridge_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/reports"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys,mpmath,numpy,scipy; print(sys.executable,sys.version); print(f"mpmath={mpmath.__version__} numpy={numpy.__version__} scipy={scipy.__version__}")'
AUDIT=reports/audit_f16_wedge_rotation_bridge_20261121.py
"$PY" "$AUDIT" prepare
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider \
  dualstar_assoc/tests/test_f16_local.py \
  dualstar_assoc/tests/test_f16_coverage.py \
  dualstar_assoc/tests/test_f16_search.py \
  dualstar_assoc/tests/test_f16_search_checkpoint.py \
  dualstar_assoc/tests/test_f16_public.py \
  dualstar_assoc/tests/test_f16_public_adaptation.py \
  reports/test_f16_original_wedge_20261121_v2.py \
  reports/test_f16_wedge_boundary_20261121.py \
  reports/test_f16_wedge_proposal_20261121.py \
  reports/test_f16_wedge_proposal_20261121_v2.py \
  reports/test_f16_wedge_rotation_bridge_20261121.py
"$PY" "$AUDIT" run
"$PY" "$AUDIT" verify
