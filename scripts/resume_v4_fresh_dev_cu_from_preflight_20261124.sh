#!/usr/bin/env bash
# Adopt the already-started draw, then launch only the untouched downstream phases.
set -euo pipefail
session=shuangxing_v4_fresh_dev_cu_resume_pipeline_20261124
[[ ${STY#*.} == "$session" ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
ENTRY=scripts/run_v4_fresh_dev_cu_screen_20261124.sh
LOG=runs/logs/20261124_v4_fresh_dev_cu_resume_pipeline_screen.log
set -o noclobber
[[ ! -e $LOG.exit && ! -L $LOG.exit ]]
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "$LOG.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'screen=%s\npython=%s\n' "$STY" "$PY"

active() {
    screen -S "$1" -Q windows >/dev/null 2>&1
}

advance() {
    local phase=$1 log=$2 artifact=$3 marker=$4 mode=$5
    if [[ ! -e $log.exit && ! -L $log.exit ]] && ! active "$phase"; then
        if [[ $mode != launch || -e $log || -L $log || -e $artifact || -L $artifact ]]; then
            printf 'STOP %s: existing or missing phase requires inspection (%s)\n' "$phase" "$log" >&2
            return 1
        fi
        printf 'START %s\n' "$phase"
        screen -dmS "$phase" bash "$ENTRY"
    else
        printf 'CHECK %s\n' "$phase"
    fi
    local missing=0
    until [[ -s $log.exit ]]; do
        sleep 2
        if active "$phase"; then
            missing=0
        else
            missing=$((missing + 1))
            if (( missing >= 3 )) && [[ ! -s $log.exit ]]; then
                printf 'STOP %s: missing exit receipt (%s)\n' "$phase" "$log" >&2
                return 1
            fi
        fi
    done
    if [[ $(<"$log.exit") != 0 || ! -s $artifact ]] || ! grep -Fxq -- "$marker" "$log"; then
        printf 'STOP %s: unsuccessful or incomplete (%s)\n' "$phase" "$log" >&2
        return 1
    fi
    printf 'PASS %s\n' "$phase"
}

PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts" "$PY" -B - <<'PYTHON'
from v4_fresh_dev_cu import preflight_evidence
print("VERIFIED PREFLIGHT " + preflight_evidence()["experiment_contract_sha256"])
PYTHON
advance shuangxing_v4_fresh_dev_batch_cu_20261124 \
    runs/logs/20261124_v4_fresh_dev_batch_cu_screen.log \
    runs/20261124_v4_fresh_dev_cu_v1/generation_receipt.json V4_CU_FRESH_DEV_GENERATION_AND_QA_VERIFIED adopt
advance shuangxing_v4_fresh_dev_cu_20261124 \
    runs/logs/20261124_v4_fresh_dev_cu_screen.log \
    runs/20261124_v4_fresh_dev_cu_arms_v1/predictions_frozen.json V4_CU_FRESH_DEV_PREDICTIONS_VERIFIED launch
advance shuangxing_v4_fresh_dev_cu_score_20261124 \
    runs/logs/20261124_v4_fresh_dev_cu_score_screen.log \
    runs/20261124_v4_fresh_dev_cu_arms_v1/verification_lock.json V4_CU_FRESH_DEV_SCORING_VERIFIED launch
printf 'V4_CU_FRESH_DEV_RESUMED_PIPELINE_VERIFIED\n'
