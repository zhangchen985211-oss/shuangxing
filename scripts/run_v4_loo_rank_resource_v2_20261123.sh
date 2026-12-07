#!/usr/bin/env bash
set -euo pipefail
: "${STY:?requires a dedicated screen}"
umask 077
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$ROOT"
PY=/home/ps/anaconda3/envs/shuangxing/bin/python
LOG=runs/logs/20261123_v4_loo_rank_resource_v2_screen.log
set -o noclobber
exec > "$LOG" 2>&1
trap 'rc=$?; printf "\nexit_code=%s\n" "$rc"; printf "%s\n" "$rc" > "${LOG}.exit"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'screen=%s\n' "$STY"
"$PY" -c 'import sys; print(sys.executable, sys.version)'
"$PY" -u - <<'PY'
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
ignores = shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info')
with TemporaryDirectory(prefix='v4-evidence-clean-') as temp:
    clean = Path(temp)
    for name in ('dualstar_assoc', 'scripts', 'docs', 'configs', 'env'):
        shutil.copytree(root / name, clean / name, symlinks=False, ignore=ignores)
    probe = 'audit_v4_loo_rank_resources_20261123.py'
    env = {**os.environ, 'PYTHONPATH': ':'.join(str(clean / name) for name in (
        'dualstar_assoc', 'dualstar_assoc/tests', 'scripts'))}
    print('=== synthetic shortlist resource screen (one fresh process per N) ===')
    rows = []
    source_hashes = {name: sha256((clean / 'scripts' / name).read_bytes()).hexdigest() for name in (
        probe, 'audit_v4_loo_rank_artificial_20261123.py')}
    for n in (5, 6, 7, 8):
        try:
            receipt = subprocess.run([sys.executable, '-B', f'scripts/{probe}', str(n)],
                                     cwd=clean, env=env, check=True, timeout=35, stdout=subprocess.PIPE, text=True)
            row = json.loads(receipt.stdout)
        except subprocess.TimeoutExpired:
            row = {'N': n, 'state': 'HARD_TIMEOUT_NO_SHORTLIST', 'parent_timeout_s': 35}
        rows.append(row)
        print(json.dumps(row, sort_keys=True, allow_nan=False))
    out = root / 'runs/20261123_v4_loo_rank_resource_preflight_v2'
    out.mkdir(exist_ok=False)
    with (out / 'resource_receipt.json').open('x', encoding='utf-8') as stream:
        json.dump({'scope': 'artificial_only_no_refinement', 'sources_sha256': source_hashes, 'rows': rows}, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')

    print('=== full source/config-only regression ===')
    subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-o', 'addopts=',
                    '-p', 'no:cacheprovider', 'dualstar_assoc/tests'], cwd=clean, env=env, check=True)
PY
