#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -z ${STY:-} || $# -gt 1 || ( $# == 1 && $1 != --resume && $1 != --verify-only ) ]]; then
    printf 'Run inside screen: %s [--resume|--verify-only]\n' "$0" >&2
    exit 2
fi
python=/home/ps/anaconda3/envs/shuangxing/bin/python
export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p runs/logs
log="runs/logs/20261125_v3_rebuild_heldout_dev_$(date +%Y%m%dT%H%M%S%z)_$$.log"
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
printf 'screen=%s started=%s python=%s mode=%s\n' "$STY" "$(date -Is)" "$python" "${1:-initial}"
"$python" -B scripts/run_v3_rebuild_v1_heldout_dev_20261125.py "$@"
