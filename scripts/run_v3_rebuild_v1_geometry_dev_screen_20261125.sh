#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python_bin=/home/ps/anaconda3/envs/shuangxing/bin/python
run_id=20261125_v3_rebuild_v1_geometry_dev_v2
run_root="$workspace/runs/$run_id"
logs="$workspace/runs/logs"
mode=initial
if [[ $# == 1 && $1 == --resume ]]; then
    mode=resume
elif [[ $# != 0 ]]; then
    printf 'Usage: %s [--resume]\n' "$0" >&2
    exit 2
fi
if [[ -z ${STY:-} ]]; then
    printf 'Start this launcher in a detached GNU screen session.\n' >&2
    exit 2
fi

mkdir -p -- "$logs"
attempt="${mode}_$(TZ=UTC date +%Y%m%dT%H%M%SZ)_$$"
log="$logs/${run_id}_${attempt}.log"
(set -o noclobber; : > "$log")
exec >> "$log" 2>&1
finish() {
    local result=$? exit_tmp="${log}.exit.tmp.$$"
    printf 'exit_code=%s\n' "$result"
    printf '%s\n' "$result" > "$exit_tmp"
    mv -- "$exit_tmp" "${log}.exit"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd -- "$workspace"
printf 'screen=%s attempt=%s\nrun_root=%s\npython=%s\n' "$STY" "$attempt" "$run_root" "$python_bin"
"$python_bin" -B scripts/run_v3_rebuild_v1_geometry_dev_20261125.py "$@"
