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
for experiment in n6_k3_s1_300 n6_d60_s1_300 n6_d120_s1_300 n6_d0_s1_300 n6_b24_s1_300; do
    task_csv="tasks/g0_remaining_strata_"
    case "$experiment" in
        n6_k3*) layer=layer_01 ;;
        n6_d60*) layer=layer_04 ;;
        n6_d120*) layer=layer_05 ;;
        n6_d0*) layer=layer_06 ;;
        n6_b24*) layer=layer_07 ;;
    esac
    task_csv="${task_csv}${layer}_opaque.csv"
    python -m dualstar.cli run-g0 \
        --config "configs/g0_dev_high_${experiment}.yaml" \
        --output "runs/$task_run_id/$experiment"
    python -m dualstar.cli score \
        --predictions "runs/$task_run_id/$experiment/predictions.jsonl" \
        --tasks "$task_csv" --public-root data/v3_public --truth-root data/v3_eval \
        --output "runs/$task_run_id/$experiment/eval"
done
