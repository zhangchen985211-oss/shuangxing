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
for subsets in one four; do
    case "$subsets" in
        one) subset_count=1 ;;
        four) subset_count=4 ;;
    esac
    python -m dualstar.cli run-g0 \
        --config "configs/v3_g0_dev_diag_n7_${subset_count}subset.yaml" \
        --output "runs/$task_run_id/$subsets"
    python -m dualstar.cli score \
        --predictions "runs/$task_run_id/$subsets/predictions.jsonl" \
        --tasks tasks/g0_smoke_n7_opaque.csv \
        --public-root data/v3_public --truth-root data/v3_eval \
        --output "runs/$task_run_id/$subsets/eval"
done
