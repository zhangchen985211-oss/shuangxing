#!/usr/bin/env bash
set -euo pipefail
project_root="/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing"
cd "$project_root"
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda activate shuangxing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
task_run_id="${1:?provide a new registered run ID}"
if [[ ! "$task_run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "Invalid run ID" >&2
    exit 1
fi
if [[ -e "runs/$task_run_id" || -e "runs/logs/$task_run_id.log" ]]; then
    echo "Refusing to replace an existing run or log: $task_run_id" >&2
    exit 1
fi
mkdir -p runs/logs
exec > >(tee "runs/logs/$task_run_id.log") 2>&1
python -m pytest dualstar_assoc/tests -p no:cacheprovider
python scripts/audit_tca_session.py \
    --public-root runs/artificial_g0_input2/public \
    --tasks runs/artificial_g0_input2/tasks.csv --artificial \
    --output "runs/$task_run_id/artificial" \
    --max-seconds 50 --max-nodes 4096 --max-mappings 64 --initial-mappings 8 \
    --first-steps 2 --final-steps 20000
python scripts/audit_tca_session.py \
    --public-root data/v3_public --tasks tasks/tca_foundations_dev.csv \
    --manifest runs/20261117_phase1_verified/eval/core_manifest_v1.csv \
    --output "runs/$task_run_id/dev" \
    --max-seconds 50 --max-nodes 4096 --max-mappings 64 --initial-mappings 8 \
    --first-steps 2 --final-steps 20000
