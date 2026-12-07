"""Register, run and independently replay the artificial nested F16 search."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from f16_bound_search_contract_20261121 import FIXTURE, ROOT, load_bound_cases
from f16_bound_search_replay_20261121 import replay_bound_artifact


RUN_ID = "20261122_f16_nested_bound_search_v1"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
OUTPUT = ROOT / "runs" / RUN_ID
WORKER = ROOT / "reports" / "f16_bound_search_worker_20261122.py"
TEST = ROOT / "reports" / "test_f16_bound_search_20261122.py"
PAPER = ROOT / "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf"
PLAN = ROOT / "技术实施方案_从零实现_完整版_20261117.md"


def _files():
    names = [
        FIXTURE,
        ROOT / "configs/f16_artificial_search.json",
        ROOT / "reports/f16_bound_search_contract_20261121.py",
        ROOT / "reports/f16_bound_search_20261121.py",
        ROOT / "reports/f16_bound_search_replay_20261121.py",
        WORKER,
        TEST,
        ROOT / "dualstar_assoc/dualstar/baselines/f16_search.py",
        ROOT / "dualstar_assoc/dualstar/baselines/f16_local.py",
        ROOT / "dualstar_assoc/dualstar/baselines/f16_coverage.py",
        ROOT / "dualstar_assoc/dualstar/evaluation/f16_search_replay.py",
        ROOT / "dualstar_assoc/dualstar/evaluation/f16_cell_replay.py",
        ROOT / "dualstar_assoc/dualstar/evaluation/f16_local_replay.py",
        ROOT / "dualstar_assoc/dualstar/f16_search_contract.py",
        ROOT / "dualstar_assoc/dualstar/f16_coverage_contract.py",
        PLAN,
        PAPER,
    ]
    normalized = []
    for path in names:
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        normalized.append(path)
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in normalized}


def _registration(cases):
    return {
        "run_id": RUN_ID,
        "schema": "f16-nested-bound-search-registration-v1",
        "method": "f16-artificial-nested-bound-search-v1",
        "scope": "artificial N<=2 only; full eight-root rotation and spherical product coverage; conservative candidate output",
        "files": _files(),
        "contracts": {name: trial.contract() for name, trial in cases.items()},
        "resources": {
            "wall_seconds": 60,
            "worker_internal_case_seconds": 50,
            "memory_max_bytes": 2**31,
            "memory_swap_max_bytes": 0,
            "tasks_max": 8,
            "thread_environment": {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "file_isolation": "bwrap_unshare_all_readonly_code_and_fixture_writable_output",
            "network": "unshared",
        },
        "acceptance": [
            "all eight initial roots remain in the product frontier",
            "outer rotation and inner spherical queues are reconstructed independently",
            "unprobed cells retain the complete graph upper",
            "full matching competition is evaluated over every active product cell",
            "checkpoint resume consumes the same frozen contract and preceding digest",
            "all outputs remain artificial candidate evidence and cannot confirm a match",
        ],
        "policy": {"truth_read": False, "formal_reference_admitted": False,
                   "production_source_modified": False, "pilot32_eligible": False},
    }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare():
    cases = load_bound_cases()
    _require(not REGISTRATION.exists() and not OUTPUT.exists(), "F16 nested run ID already exists")
    write_json(REGISTRATION, {**_registration(cases), "registered_at": local_time()})
    print(REGISTRATION.relative_to(ROOT))


def _bwrap_command(output):
    python = sys.executable
    bwrap = shutil.which("bwrap")
    _require(bwrap is not None, "bwrap is required for the nested F16 run")
    cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    for path in ("/usr", "/lib", "/lib64"):
        cmd += ["--ro-bind", path, path]
    cmd += [
        "--ro-bind", sys.prefix, "/runtime",
        "--ro-bind", str(ROOT / "dualstar_assoc"), "/app/dualstar_assoc",
        "--ro-bind", str(ROOT / "reports"), "/app/reports",
        "--ro-bind", str(ROOT / "configs/f16_artificial_search.json"), "/app/configs/f16_artificial_search.json",
        "--ro-bind", str(ROOT / FIXTURE), "/app/configs/f16_bound_search_20261121.json",
        "--bind", str(output), "/output",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/", "--chdir", "/app",
    ]
    env = {
        "PATH": "/runtime/bin:/usr/bin",
        "PYTHONPATH": "/app/dualstar_assoc:/app/reports",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TZ": "Asia/Shanghai",
    }
    for key, value in env.items():
        cmd += ["--setenv", key, value]
    return cmd + ["/runtime/bin/python", "-B", "/app/reports/f16_bound_search_worker_20261122.py", "/output"]


def run():
    cases = load_bound_cases()
    registration = read_record(REGISTRATION)
    expected = _registration(cases)
    registered_at = registration.pop("registered_at", None)
    _require(registered_at and canonical_hash(registration) == canonical_hash(expected), "F16 nested registration changed")
    _require(not OUTPUT.exists(), "F16 nested output already exists")
    OUTPUT.mkdir(parents=True, mode=0o700)
    worker_output = OUTPUT / "worker_output"
    worker_output.mkdir(mode=0o700)
    log_path = ROOT / "runs/logs" / f"{RUN_ID}_worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "systemd-run", "--user", "--wait", "--pipe",
        f"--unit={RUN_ID}_{os.getpid()}_unit", "--property=Type=exec", "--property=KillMode=control-group",
        "--property=KillSignal=SIGKILL", "--property=MemoryMax=2147483648",
        "--property=MemorySwapMax=0", "--property=TasksMax=8", "--property=RuntimeMaxSec=60s",
        "--", *_bwrap_command(worker_output),
    ]
    started = monotonic_ns()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    finished = monotonic_ns()
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    receipt = {
        "run_id": RUN_ID,
        "returncode": result.returncode,
        "started_ns": started,
        "finished_ns": finished,
        "elapsed_seconds": (finished - started) / 1e9,
        "command": command,
        "log": str(log_path.relative_to(ROOT)),
        "log_sha256": sha256_file(log_path),
        "isolation": "bwrap_unshare_all_readonly_code_and_fixture_writable_output",
        "output": str(worker_output.relative_to(ROOT)),
    }
    write_json(OUTPUT / "supervisor_receipt.json", receipt)
    _require(result.returncode == 0, f"Nested F16 worker failed with exit {result.returncode}")
    summary = read_record(worker_output / "worker_summary.json")
    _require(summary["status"] == "PASS_F16_NESTED_BOUND_ARTIFICIAL", "Nested F16 worker did not publish PASS")
    for name, trial in cases.items():
        artifact = read_record(worker_output / name / "search.json")
        replay = replay_bound_artifact(trial, artifact)
        _require(replay == summary["cases"][name]["summary"], f"{name}: summary changed after parent replay")
    write_json(OUTPUT / "audit.json", {
        "status": "passed",
        "run_id": RUN_ID,
        "registration_sha256": sha256_file(REGISTRATION),
        "supervisor_receipt_sha256": sha256_file(OUTPUT / "supervisor_receipt.json"),
        "worker_summary_sha256": sha256_file(worker_output / "worker_summary.json"),
        "cases": {name: summary["cases"][name]["summary"] for name in cases},
        "dev_association_solver_runs": 0,
        "calibration_or_test_algorithm_runs": 0,
        "truth_read": False,
        "formal_reference_admitted": False,
        "production_source_modified": False,
        "pilot32_eligible": False,
    })
    print(json.dumps(summary["cases"], ensure_ascii=False, sort_keys=True))


def verify():
    cases = load_bound_cases()
    registration = read_record(REGISTRATION)
    expected = _registration(cases)
    registration.pop("registered_at", None)
    _require(canonical_hash(registration) == canonical_hash(expected), "F16 nested registration drifted")
    audit = read_record(OUTPUT / "audit.json")
    _require(audit["status"] == "passed" and audit["registration_sha256"] == sha256_file(REGISTRATION), "F16 nested audit changed")
    summary = read_record(OUTPUT / "worker_output/worker_summary.json")
    for name, trial in cases.items():
        artifact = read_record(OUTPUT / "worker_output" / name / "search.json")
        replay = replay_bound_artifact(trial, artifact)
        _require(replay == audit["cases"][name], f"{name}: independent replay differs")
    print((OUTPUT / "audit.json").relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "verify"))
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "verify": verify}[args.phase]()


if __name__ == "__main__":
    main()
