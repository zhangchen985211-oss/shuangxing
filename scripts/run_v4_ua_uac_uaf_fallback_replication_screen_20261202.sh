#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ${STY:-} =~ ^[0-9]+\.shuangxing_v4_ua_uac_uaf_fallback_replication_v1_1$ ]]
[[ $# -gt 0 ]]
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
python=/home/ps/anaconda3/envs/shuangxing/bin/python
log="runs/logs/v4_ua_uac_uaf_fallback_replication_v1_1_${STY%%.*}.log"
set -o noclobber
exec > "$log" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${log}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$root/dualstar_assoc:$root/scripts:$root/reports"
for step in "$@"; do
    printf '\n[%s]\n' "$step"
    case "$step" in
        authorize|score|replay) entry=scripts/run_v4_ua_uac_uaf_fallback_replication_scoring_20261202.py ;;
        *) entry=scripts/run_v4_ua_uac_uaf_fallback_replication_20261202.py ;;
    esac
    "$python" -B -u "$entry" "$step"
done
