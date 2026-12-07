#!/usr/bin/env bash
set -euo pipefail
[[ ${STY#*.} == shuangxing_v4_pose_static_confirm_20261126 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261126_v4_pose_assignment_static_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
prlimit --as=2147483648:2147483648 -- "$PY" -B -m pytest -o addopts= -q -p no:cacheprovider \
    dualstar_assoc/tests/test_v4_pose_assignment.py dualstar_assoc/tests/test_v4_pose_assignment_iterative.py
for phase in predict replay score verify; do
    prlimit --as=2147483648:2147483648 -- "$PY" -B -u scripts/run_v4_pose_assignment_static_artificial_20261126.py "$phase"
done
