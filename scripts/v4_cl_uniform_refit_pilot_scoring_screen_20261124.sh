#!/usr/bin/env bash
# Called after the public worker verifier by the dedicated pilot screen.
set -euo pipefail
: "${STY:?requires the dedicated uniform-refit pilot screen}"
[[ ${STY#*.} == shuangxing_v4_cl_uniform_refit_pilot_20261124 ]]
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
"$PY" -B -u scripts/run_v4_cl_uniform_refit_scoring_20261124.py score
"$PY" -B -u scripts/run_v4_cl_uniform_refit_scoring_20261124.py verify
