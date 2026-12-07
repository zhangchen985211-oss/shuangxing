#!/usr/bin/env bash
set -euo pipefail
project_root="/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing"
cd "$project_root"
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda activate shuangxing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
task_run_id="${1:?provide a new run ID}"
if [[ ! "$task_run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "Run ID may contain only letters, digits, underscore, dot, and hyphen" >&2
    exit 1
fi
if [[ -e "runs/$task_run_id" || -e "runs/logs/$task_run_id.log" ]]; then
    echo "Refusing to replace an existing run or log: $task_run_id" >&2
    exit 1
fi
mkdir -p runs/logs
exec > >(tee "runs/logs/$task_run_id.log") 2>&1
python -m pytest dualstar_assoc/tests
python scripts/audit_tca_candidates.py \
    --public-root runs/artificial_g0_input2/public \
    --tasks runs/artificial_g0_input2/tasks.csv --artificial \
    --output "runs/$task_run_id/artificial" --max-nodes 40 \
    --coverage-seconds 60 --candidate-seconds 60 --max-candidate-mappings 8
python scripts/audit_tca_candidates.py \
    --public-root data/v3_public --tasks tasks/tca_foundations_dev.csv \
    --manifest runs/20261117_phase1_verified/eval/core_manifest_v1.csv \
    --output "runs/$task_run_id/dev" --max-nodes 40 \
    --coverage-seconds 60 --candidate-seconds 60 --max-candidate-mappings 8
