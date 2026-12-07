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
for layer in layer_01 layer_02 layer_03; do
    python -m dualstar.cli run-epoch-vote \
        --config "configs/epoch_vote_dev_${layer}.yaml" \
        --output "runs/$task_run_id/$layer"
    python -m dualstar.cli score \
        --predictions "runs/$task_run_id/$layer/predictions.jsonl" \
        --tasks "tasks/epoch_vote_dev_${layer}.csv" \
        --public-root data/v3_public --truth-root data/v3_eval \
        --output "runs/$task_run_id/$layer/eval"
done
