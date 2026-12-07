"""Subprocess-level regression test for __main__/import aliasing in the generation path."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

import run_v4_c_ua_independent_replication_v4_20261201 as runner


def test_cli_module_binding_probe_runs_in_a_fresh_process_without_writing_data():
    if sys.executable != runner.generation.PY:
        pytest.skip('Frozen experiment contract requires the registered shuangxing interpreter')
    script = runner.ROOT / runner.ENTRY
    env = os.environ.copy()
    env.update({
        'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'PYTHONPATH': os.pathsep.join((str(runner.ROOT / 'dualstar_assoc'),
                                      str(runner.ROOT / 'scripts'),
                                      str(runner.ROOT / 'reports'))),
    })
    completed = subprocess.run([sys.executable, '-B', str(script), 'binding-probe'],
                               cwd=runner.ROOT, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert completed.returncode == 0, completed.stdout
    assert 'PASS_CLI_MODULE_BINDING_PROBE' in completed.stdout
    assert not runner.DATA.exists() and not runner.STAGE.exists()
