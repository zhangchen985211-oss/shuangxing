#!/usr/bin/env bash
set -Eeuo pipefail

workspace=/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing
python_bin=/home/ps/anaconda3/envs/shuangxing/bin/python
run_root="$workspace/runs/20261125_v3_rebuild_v1_smoke"
run_log="$workspace/runs/logs/20261125_v3_rebuild_v1_smoke_screen.log"
exit_receipt="$workspace/runs/logs/20261125_v3_rebuild_v1_smoke_screen.log.exit"

finish() {
    result=$?
    printf '%s\n' "$result" > "$exit_receipt"
    exit "$result"
}
trap finish EXIT

cd "$workspace"
if [[ -e "$run_root" ]]; then
    printf 'Refusing to reuse existing run root: %s\n' "$run_root" >&2
    exit 2
fi
mkdir -m 700 "$run_root"
mkdir -p "$workspace/runs/logs"
exec > >(tee "$run_log") 2>&1
export PYTHONDONTWRITEBYTECODE=1

printf 'run_root=%s\n' "$run_root"
printf 'python=%s\n' "$python_bin"
"$python_bin" -B scripts/generate_v3_rebuild_v1_smoke.py --output "$run_root/fixture_primary"
"$python_bin" -B scripts/generate_v3_rebuild_v1_smoke.py --output "$run_root/fixture_replay"
"$python_bin" -B scripts/verify_v3_rebuild_v1_smoke.py \
    --primary "$run_root/fixture_primary" \
    --replay "$run_root/fixture_replay" \
    --output "$run_root/verification"

printf '\nverification_sha256=' 
"$python_bin" -B -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
    "$run_root/verification/verification.json"
printf 'screen_name=shuangxing_v3_rebuild_nominal_smoke_20261125\n'
