#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

log=runs/logs/20261122_f16_wedge_product_final_checks_v3_screen.log
set -o noclobber
exec > "$log" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "$log.exit"' EXIT

export PYTHONPATH="$PWD/dualstar_assoc:$PWD/reports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=/home/ps/anaconda3/envs/shuangxing/bin/python
printf 'screen=%s\n' "$STY"
"$py" -B -c 'import sys; print(sys.executable, sys.version)'

"$py" -B -m pytest -q -o addopts= -p no:cacheprovider \
    dualstar_assoc/tests/test_*f16*.py \
    reports/test_f16_wedge_product_boundary_20261122.py \
    reports/test_f16_native_rotation_budget_20261122.py \
    reports/test_f16_native_wedge_n5_comparison_20261122.py \
    reports/test_f16_wedge_boundary_20261121.py \
    reports/test_f16_wedge_rotation_bridge_20261121.py \
    -k 'not frozen_snapshot_worker_and_replay'

# The historical replay pins its original plan digest, not the live plan.
(
    cd reports/reproducibility/20261121_f16_wedge_rotation_bridge_v1
    PYTHONPATH="$PWD/dualstar_assoc:$PWD/reports" "$py" -B -m pytest -q \
        -o addopts= -p no:cacheprovider \
        reports/test_f16_wedge_rotation_bridge_20261121.py::test_frozen_snapshot_worker_and_replay
)

run=runs/20261122_f16_wedge_product_boundary_v1
"$py" -B reports/audit_f16_wedge_product_boundary_20261122.py verify
fields='{cases,evidence_sha256,status,method,formal_reference_admitted,project_observations_read}'
"$py" -B reports/f16_wedge_product_boundary_replay_20261122.py \
    configs/f16_wedge_product_boundary_20261122.json "$run/evidence.json" \
    | jq -S "$fields" | diff - <(jq -S "$fields" "$run/analysis.json")
"$py" -B reports/f16_native_rotation_budget_20261122.py | cmp - "$run/rotation_budget.json"
"$py" -B scripts/audit_f16_native_closeout_20261122.py
"$py" -B scripts/audit_f16_native_v2_isolated.py
printf 'read_only_results_equal=true\n'
