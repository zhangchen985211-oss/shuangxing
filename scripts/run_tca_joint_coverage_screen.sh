#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261121_tca_joint_coverage_v1_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -m pytest -q -o addopts='' -p no:cacheprovider \
    dualstar_assoc/tests/test_tca_joint_b1.py \
    dualstar_assoc/tests/test_tca_joint_zero.py \
    dualstar_assoc/tests/test_tca_joint_session.py \
    dualstar_assoc/tests/test_joint_coverage_replay.py \
    dualstar_assoc/tests/test_tca_joint_coverage_audit.py
for step in prepare run verify_receipts regression; do
    "$PY" scripts/audit_tca_joint_coverage.py "$step"
done
