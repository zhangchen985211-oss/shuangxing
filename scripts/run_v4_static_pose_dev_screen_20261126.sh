#!/usr/bin/env bash
set -euo pipefail
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
[[ ${STY#*.} == shuangxing_v4_static_pose_dev_20261126 ]]
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
mkdir -p runs/logs
LOG="runs/logs/20261126_v4_static_pose_dev_${STY%%.*}.log"
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>>runs/.20261126_v4_static_pose_dev_v1.pipeline.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
"$PY" -B -m pytest -q -o addopts= -p no:cacheprovider \
    dualstar_assoc/tests/test_v4_static_pose_dev.py dualstar_assoc/tests/test_v4_static_pose_dev_trial.py \
    dualstar_assoc/tests/test_v4_pose_assignment_iterative.py dualstar_assoc/tests/test_v4_pose_assignment.py \
    dualstar_assoc/tests/test_v4_fresh_dev_batch_cu.py dualstar_assoc/tests/test_v4_fresh_dev_cu.py \
    dualstar_assoc/tests/test_v4_candidate_metrics.py dualstar_assoc/tests/test_v4_fresh_dev_scoring.py
"$PY" -B -u scripts/run_v4_static_pose_dev_20261126.py predict
"$PY" -B -u scripts/score_v4_static_pose_dev_20261126.py score
"$PY" -B -u scripts/score_v4_static_pose_dev_20261126.py verify
