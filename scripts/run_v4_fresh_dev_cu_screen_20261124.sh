#!/usr/bin/env bash
# Each phase has its own screen and no-clobber receipt; the supervisor stops on error.
set -euo pipefail
: "${STY:?requires a dedicated C/U development screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
ENTRY=scripts/run_v4_fresh_dev_cu_screen_20261124.sh
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
phase=${STY#*.}
case "$phase" in
    shuangxing_v4_fresh_dev_cu_preflight_retry2_20261124) fragment=fresh_dev_cu_preflight_retry2 ;;
    shuangxing_v4_fresh_dev_batch_cu_20261124) fragment=fresh_dev_batch_cu ;;
    shuangxing_v4_fresh_dev_cu_20261124) fragment=fresh_dev_cu ;;
    shuangxing_v4_fresh_dev_cu_score_20261124) fragment=fresh_dev_cu_score ;;
    shuangxing_v4_fresh_dev_cu_pipeline_20261124) fragment=fresh_dev_cu_pipeline ;;
    *) printf 'Unexpected C/U screen: %s\n' "$phase" >&2; exit 1 ;;
esac
if [[ ${1:-} == resume && $fragment == fresh_dev_cu ]]; then
    fragment=fresh_dev_cu_resume
elif (( $# )); then
    printf 'Unexpected C/U phase arguments\n' >&2
    exit 1
fi
LOG=runs/logs/20261124_v4_${fragment}_screen.log
mkdir -p runs/logs
set -o noclobber
[[ ! -e ${LOG}.exit && ! -L ${LOG}.exit ]]
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/dualstar_assoc/tests:$ROOT/scripts"
printf 'screen=%s\npython=%s\n' "$STY" "$PY"

regression() {
    "$PY" -B -u - <<'PYTEST'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
ignore = shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info')
with TemporaryDirectory(prefix='v4-fresh-dev-cu-regression-') as temporary:
    clean = Path(temporary)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(root / name, clean / name, ignore=ignore)
    isolated = ':'.join(str(clean / name) for name in ('dualstar_assoc', 'dualstar_assoc/tests', 'scripts'))
    subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider',
                    'dualstar_assoc/tests'], cwd=clean, env={**os.environ, 'PYTHONPATH': isolated}, check=True)
PYTEST
}

run_phase() {
    local session=$1 phase_log=$2 artifact=$3 marker=$4
    if [[ -e $phase_log || -L $phase_log || -e ${phase_log}.exit || -L ${phase_log}.exit || -e $artifact ]] ||
        screen -S "$session" -Q windows >/dev/null 2>&1; then
        printf 'REFUSING_DUPLICATE: %s\n' "$session" >&2
        return 1
    fi
    printf 'START %s\n' "$session"
    screen -dmS "$session" bash "$ENTRY"
    local missing=0
    until [[ -s ${phase_log}.exit ]]; do
        sleep 2
        if screen -S "$session" -Q windows >/dev/null 2>&1; then
            missing=0
        else
            missing=$((missing + 1))
            if (( missing >= 3 )) && [[ ! -s ${phase_log}.exit ]]; then
                printf 'MISSING_EXIT: %s (%s)\n' "$session" "$phase_log" >&2
                return 1
            fi
        fi
    done
    if [[ $(<"${phase_log}.exit") != 0 || ! -s $artifact ]] || ! grep -Fxq -- "$marker" "$phase_log"; then
        printf 'STOPPED %s; see %s\n' "$session" "$phase_log" >&2
        return 1
    fi
    printf 'PASS %s\n' "$session"
}

predictor=scripts/run_v4_fresh_dev_cu_20261124.py
generator=scripts/run_v4_fresh_dev_batch_cu_20261124.py
scorer=scripts/run_v4_fresh_dev_cu_scoring_20261124.py
case "$fragment" in
    fresh_dev_cu_preflight|fresh_dev_cu_preflight_retry2)
        "$PY" -B -u "$predictor" smoke
        "$PY" -B -u "$generator" --preflight
        regression
        printf 'V4_CU_FRESH_DEV_ENGINEERING_PREFLIGHT_VERIFIED\n'
        ;;
    fresh_dev_batch_cu)
        "$PY" -B -u "$generator"
        printf 'V4_CU_FRESH_DEV_GENERATION_AND_QA_VERIFIED\n'
        ;;
    fresh_dev_cu|fresh_dev_cu_resume)
        "$PY" -B -u "$predictor" prepare
        "$PY" -B -u "$predictor" run
        "$PY" -B -u "$predictor" verify
        printf 'V4_CU_FRESH_DEV_PREDICTIONS_VERIFIED\n'
        ;;
    fresh_dev_cu_score)
        "$PY" -B -u "$scorer" prepare
        "$PY" -B -u "$scorer" score
        "$PY" -B -u "$scorer" verify
        printf 'V4_CU_FRESH_DEV_SCORING_VERIFIED\n'
        ;;
    fresh_dev_cu_pipeline)
        run_phase shuangxing_v4_fresh_dev_cu_preflight_retry2_20261124 \
            runs/logs/20261124_v4_fresh_dev_cu_preflight_retry2_screen.log \
            runs/20261124_v4_fresh_dev_cu_smoke_v1/summary.json V4_CU_FRESH_DEV_ENGINEERING_PREFLIGHT_VERIFIED
        run_phase shuangxing_v4_fresh_dev_batch_cu_20261124 \
            runs/logs/20261124_v4_fresh_dev_batch_cu_screen.log \
            runs/20261124_v4_fresh_dev_cu_v1/generation_receipt.json V4_CU_FRESH_DEV_GENERATION_AND_QA_VERIFIED
        run_phase shuangxing_v4_fresh_dev_cu_20261124 \
            runs/logs/20261124_v4_fresh_dev_cu_screen.log \
            runs/20261124_v4_fresh_dev_cu_arms_v1/predictions_frozen.json V4_CU_FRESH_DEV_PREDICTIONS_VERIFIED
        run_phase shuangxing_v4_fresh_dev_cu_score_20261124 \
            runs/logs/20261124_v4_fresh_dev_cu_score_screen.log \
            runs/20261124_v4_fresh_dev_cu_arms_v1/evaluation_lock.json V4_CU_FRESH_DEV_SCORING_VERIFIED
        printf 'V4_CU_FRESH_DEV_PIPELINE_VERIFIED\n'
        ;;
esac
