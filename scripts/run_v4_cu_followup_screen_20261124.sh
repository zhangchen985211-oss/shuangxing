#!/usr/bin/env bash
# Run a diagnostic and its replay in the same named screen without overwriting logs.
set -euo pipefail
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
case "${STY#*.}" in
    shuangxing_v4_cu_shortlist_diag_20261124)
        entry=audit_v4_cu_shortlist_rank_coverage_20261124.py
        fragment=shortlist_rank_diagnostics ;;
    shuangxing_v4_cu_tracker_admission_20261124)
        entry=audit_v4_cu_tracker_admission_20261124.py
        fragment=tracker_admission ;;
    shuangxing_v4_cu_tracker_handoff_u_20261124)
        entry=audit_v4_cu_tracker_handoff_u_20261124.py
        fragment=tracker_handoff_u ;;
    *) printf 'Unexpected diagnostic screen: %s\n' "$STY" >&2; exit 1 ;;
esac
suffix=${1:-}
[[ $# -le 1 && ( -z $suffix || $suffix =~ ^_(resume|verify)[0-9]+$ ) ]]
LOG=runs/logs/20261124_v4_cu_${fragment}_screen${suffix}.log
[[ ! -e $LOG.exit && ! -L $LOG.exit ]]
set -o noclobber
exec > "$LOG" 2>&1
finish() {
    local rc=$?
    printf '\nexit_code=%s\n' "$rc"
    printf '%s\n' "$rc" > "$LOG.exit"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
ulimit -v 2097152
printf 'screen=%s\npython=%s\n' "$STY" "$PY"
if [[ $suffix != _verify* ]]; then
    "$PY" -B -u "scripts/$entry" run
fi
"$PY" -B -u "scripts/$entry" verify
