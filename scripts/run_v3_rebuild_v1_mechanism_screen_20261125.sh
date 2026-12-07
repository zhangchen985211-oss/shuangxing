#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python_bin=/home/ps/anaconda3/envs/shuangxing/bin/python
name=shuangxing_v3_rebuild_mechanism_20261125
run_root="$workspace/runs/20261125_v3_rebuild_v1_mechanism_v1"
logs="$workspace/runs/logs"
if [[ $# == 0 ]]; then
    args=()
    [[ ! -e "$run_root" ]] || { printf 'Run root already exists; use --resume.\n' >&2; exit 2; }
    attempt=initial
elif [[ $# == 1 && $1 == --resume ]]; then
    args=(--resume)
    attempt="resume_$(date -u +%Y%m%dT%H%M%SZ)_$$"
else
    printf 'Usage: %s [--resume]\n' "$0" >&2
    exit 2
fi
mkdir -p -- "$logs"
log="$logs/${name}_${attempt}.log"
(set -o noclobber; : > "$log")
exec >> "$log" 2>&1
exit_tmp="${log}.exit.tmp.$$"
finish() {
    local result=$?
    printf 'exit_code=%s\n' "$result"
    printf '%s\n' "$result" > "$exit_tmp"
    mv -- "$exit_tmp" "${log}.exit"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd -- "$workspace"
printf 'screen=%s shell_sty=%s attempt=%s\nrun_root=%s\npython=%s\n' "$name" "${STY:-not-in-screen}" "$attempt" "$run_root" "$python_bin"
"$python_bin" -B scripts/run_v3_rebuild_v1_mechanism_artificial_20261125.py "$run_root" "${args[@]}"
