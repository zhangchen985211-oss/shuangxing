#!/usr/bin/env bash
set -euo pipefail
project_root="/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing"
cd "$project_root"
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda activate shuangxing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
task_run_id="${1:?provide a new run ID}"
mkdir -p runs/logs
exec > >(tee "runs/logs/$task_run_id.log") 2>&1
python -m pytest dualstar_assoc/tests
python scripts/audit_tca_foundations.py \
    --public-root runs/artificial_g0_input2/public \
    --tasks runs/artificial_g0_input2/tasks.csv --artificial \
    --output "runs/$task_run_id/artif" --seed 20261118 --samples-per-cell 8
python scripts/audit_tca_foundations.py \
    --public-root data/v3_public --tasks tasks/tca_foundations_dev.csv \
    --manifest runs/20261117_phase1_verified/eval/core_manifest_v1.csv \
    --output "runs/$task_run_id/dev" --seed 20261118 --samples-per-cell 8
