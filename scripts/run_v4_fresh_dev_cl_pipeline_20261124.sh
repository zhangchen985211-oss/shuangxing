#!/usr/bin/env bash
# Continue across chat interruptions, but never run a phase after an incomplete predecessor.
set -euo pipefail
: "${STY:?requires the dedicated C/L supervisor screen}"
[[ ${STY#*.} == shuangxing_v4_fresh_dev_cl_pipeline_20261124 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
LOG=runs/logs/20261124_v4_fresh_dev_cl_pipeline_screen.log
mkdir -p runs/logs
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT

run_phase() {
    local session=$1 entry=$2 phase_log=$3 artifact=$4
    shift 4
    if [[ -e $phase_log || -e ${phase_log}.exit || -e $artifact ]] || screen -S "$session" -Q windows >/dev/null 2>&1; then
        printf 'REFUSING_DUPLICATE: %s\n' "$session" >&2
        return 1
    fi
    printf 'START %s\n' "$session"
    screen -dmS "$session" bash "$entry"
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
    if [[ $(<"${phase_log}.exit") != 0 || ! -s $artifact ]]; then
        printf 'STOPPED %s; see %s\n' "$session" "$phase_log" >&2
        return 1
    fi
    for marker; do
        grep -Fq -- "$marker" "$phase_log"
    done
    printf 'PASS %s\n' "$session"
}

printf 'screen=%s\n' "$STY"
run_phase shuangxing_v4_fresh_dev_cl_preflight_20261124 scripts/run_v4_fresh_dev_cl_regression_screen_20261124.sh \
    runs/logs/20261124_v4_fresh_dev_cl_preflight_screen.log runs/20261124_v4_fresh_dev_cl_smoke_v1/summary.json \
    'C_L_GENERATION_PREFLIGHT_PASSED' 'C_L_PUBLIC_WORKER_SMOKE_PASSED'
run_phase shuangxing_v4_fresh_dev_batch_cl_20261124 scripts/run_v4_fresh_dev_batch_cl_screen_20261124.sh \
    runs/logs/20261124_v4_fresh_dev_batch_cl_screen.log runs/20261124_v4_fresh_dev_cl_v1/generation_receipt.json \
    'FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED'
run_phase shuangxing_v4_fresh_dev_cl_20261124 scripts/run_v4_fresh_dev_cl_screen_20261124.sh \
    runs/logs/20261124_v4_fresh_dev_cl_screen.log runs/20261124_v4_fresh_dev_cl_arms_v1/predictions_frozen.json \
    'C_L_PREDICTIONS_LOCKED' 'C/L prediction lock replay verified'
run_phase shuangxing_v4_fresh_dev_cl_score_20261124 scripts/run_v4_fresh_dev_cl_scoring_screen_20261124.sh \
    runs/logs/20261124_v4_fresh_dev_cl_scoring_screen.log runs/20261124_v4_fresh_dev_cl_arms_v1/evaluation_lock.json \
    'C/L 独立评分复验通过'
printf 'C_L_DEVELOPMENT_PIPELINE_VERIFIED\n'
