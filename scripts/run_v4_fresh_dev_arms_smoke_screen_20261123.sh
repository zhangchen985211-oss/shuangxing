#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires the dedicated four-arm engineering smoke screen}"
[[ ${STY#*.} == shuangxing_v4_fresh_dev_arms_smoke_v2_20261123 ]]
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261123_v4_fresh_dev_arms_smoke_v2_screen.log
mkdir -p runs/logs
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/dualstar_assoc:$ROOT/scripts"
printf 'screen=%s\n' "$STY"
"$PY" -B -u - <<'PY'
from pathlib import Path

from dualstar.io.v4_reader import read_public_sequence
from v4_1_dev_public_probe import public_arrays
from v4_candidate_artifacts import digest, require, write
from v4_f0_worker import namespace_ids
import run_v4_fresh_dev_arms_20261123 as runner
import v4_fresh_dev_arms as arms
import v4_fresh_dev_arm_worker as worker

root = Path.cwd()
run = root / 'runs/20261123_v4_fresh_dev_arms_smoke_v2'
require(not run.exists(), 'Smoke output already exists')
run.mkdir(mode=0o700)
runner.PUBLIC = root / 'data/v4_1_full_dev/20261120_v4_1_full_dev_v1/public'
sid = 'S7877'
sequence = read_public_sequence(runner.PUBLIC, sid)
manifest = {'files': {f'{sid}/algorithm_input/{name}': digest(runner.PUBLIC / sid / 'algorithm_input' / name)
                      for name in ('A.npz', 'B.npz', 'camera.json')},
            'scenes': {sid: {'arrays': public_arrays(sequence)}}}
jobs = {arm: worker.job_config(arm) for arm in arms.ARMS}
reg = {'arms': {arm: arms.configuration(arm) for arm in arms.ARMS}, 'jobs': jobs,
       'runtime': runner._runtime()}
write(run / 'launch.json', {'host_namespaces': namespace_ids(), 'input_scope': 'previously_consumed_dev_public_only'})
for path in runner.APP:
    destination = run / 'app' / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((root / path).read_bytes())
    require(digest(destination) == digest(root / path), 'Smoke worker snapshot differs')
for arm in arms.ARMS:
    write(run / f'{arm}_job.json', jobs[arm])
rows = {arm: runner._run_scene(arm, sid, run, manifest, reg) for arm in arms.ARMS}
require(all(row['status'] != 'worker_error' for row in rows.values()), 'Engineering smoke worker failed')
write(run / 'summary.json', {'input_scope': 'previously_consumed_dev_public_only', 'truth_opened': False,
                            'used_for_fresh_development_predictions': False, 'terminals': rows})
print('FOUR_ARM_ENGINEERING_SMOKE_COMPLETED', flush=True)
PY
