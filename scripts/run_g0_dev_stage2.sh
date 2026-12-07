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
for experiment in n6_k2_s1_60 n6_k2_s4_60 n8_k2_s1_60 n8_k2_s4_60 n6_k2_s1_300; do
    case "$experiment" in
        n6*) task_csv=tasks/g0_dev_n6_k2_first_opaque.csv ;;
        n8*) task_csv=tasks/g0_dev_n8_k2_first_opaque.csv ;;
    esac
    python -m dualstar.cli run-g0 \
        --config "configs/g0_dev_stage2_$experiment.yaml" \
        --output "runs/$task_run_id/$experiment"
    python -m dualstar.cli score \
        --predictions "runs/$task_run_id/$experiment/predictions.jsonl" \
        --tasks "$task_csv" --public-root data/v3_public --truth-root data/v3_eval \
        --output "runs/$task_run_id/$experiment/eval"
done
