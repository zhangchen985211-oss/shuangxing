#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -z ${STY:-} || $# -lt 1 || $# -gt 2 ]]; then
    printf 'Run in screen: %s {probe|dev} [--resume]\n' "$0" >&2
    exit 2
fi
stage=$1
shift
[[ $stage == probe || $stage == dev ]]
[[ $# == 0 || $1 == --resume ]]
python=/home/ps/anaconda3/envs/shuangxing/bin/python
export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p runs/logs
log="runs/logs/20261125_v3_rebuild_completion_${stage}_$(date +%Y%m%dT%H%M%S%z)_$$.log"
(set -o noclobber; : > "$log")
exec >> "$log" 2>&1
finish() {
    local rc=$? tmp="${log}.exit.tmp.$$"
    printf 'exit_code=%s\n' "$rc"
    printf '%s\n' "$rc" > "$tmp"
    mv -- "$tmp" "${log}.exit"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'screen=%s stage=%s started=%s python=%s\n' "$STY" "$stage" "$(date -Is)" "$python"
if [[ $stage == probe && $# == 0 ]]; then
    "$python" -B -m pytest -p no:cacheprovider -q scripts/test_v3_completion_dev.py
    "$python" -B scripts/audit_v3_rebuild_v1_shortlist_widths_20261125.py --verify
fi
"$python" -B "scripts/run_v3_rebuild_v1_completion_${stage}_20261125.py" "$@"
