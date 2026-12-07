#!/usr/bin/env bash
set -euo pipefail
project_root="/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing"
cd "$project_root"
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda activate shuangxing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
task_run_id="${1:?provide run ID}"
run_output="$project_root/runs/$task_run_id"
log_output="$project_root/runs/logs"
mkdir -p "$log_output"
exec > >(tee "$log_output/$task_run_id.log") 2>&1
printf 'phase1 start %s\n' "$(date --iso-8601=seconds)"
python -m pytest dualstar_assoc/tests
python -m dualstar.cli audit-data --output "$run_output" --seed 20261117
printf 'phase1 finished %s\n' "$(date --iso-8601=seconds)"
