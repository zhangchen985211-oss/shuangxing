"""Register, isolate and independently verify the N=5 rotation-cell split."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from f16_bound_search_n5_replay_20261122 import replay_n5
from f16_rotation_upper_split_contract_20261122 import (
    METHOD, ROOT, SOURCE_FIXTURE, contract, load_rotation_trial,
)
from f16_rotation_upper_split_worker_20261122 import NANO, RESERVE_SECONDS, WALL_SECONDS, require


RUN_ID = "20261122_f16_rotation_upper_split_v1"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
OUTPUT = ROOT / "runs" / RUN_ID
WORKER = "reports/f16_rotation_upper_split_worker_20261122.py"
PACKAGE = "dualstar_assoc/dualstar"
WORKER_FILES = (
    SOURCE_FIXTURE,
    WORKER,
    "reports/f16_rotation_upper_split_contract_20261122.py",
    "reports/f16_bound_search_n5_replay_20261122.py",
    "reports/f16_bound_matching_n5_20261122.py",
    "reports/f16_bound_search_n5_contract_20261122.py",
    "reports/f16_bound_search_n5_producer_20261122.py",
    "reports/f16_bound_search_contract_20261121.py",
    "reports/f16_bound_search_replay_20261121.py",
    "reports/f16_bound_search_20261121.py",
)
THREAD_ENV = {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}


def _registration(trial):
    files = set(WORKER_FILES) | {
        "scripts/audit_f16_rotation_upper_split_20261122.py",
        "reports/test_f16_rotation_upper_split_20261122.py",
        "reports/run_f16_rotation_upper_split_20261122_screen.sh",
        "技术实施方案_从零实现_完整版_20261117.md",
    }
    files.update(str(path.relative_to(ROOT)) for path in (ROOT / PACKAGE).rglob("*.py"))
    source = read_record(ROOT / SOURCE_FIXTURE)
    return {
        "run_id": RUN_ID,
        "method": METHOD,
        "schema": "f16-rotation-upper-split-registration-v1",
        "scope": "artificial ambiguous_full only; N=5 three-epoch local rotation-cell diagnostic",
        "files": {path: sha256_file(ROOT / path) for path in sorted(files)},
        "source_case": "ambiguous_full",
        "source_fixture_sha256": sha256_file(ROOT / SOURCE_FIXTURE),
        "source_fixture_input_sha256": canonical_hash(source["problems"]["ambiguous_full"]),
        "contract": contract(trial),
        "resources": {
            "wall_seconds": WALL_SECONDS,
            "replay_and_publish_reserve_seconds": RESERVE_SECONDS,
            "memory_max_bytes": 2**31,
            "memory_swap_max_bytes": 0,
            "tasks_max": 8,
            "thread_environment": THREAD_ENV,
            "file_isolation": "bwrap read-only package and enumerated artificial fixture; writable case output",
            "network": "unshared",
            "verifier": "second process under the same deadline and cgroup",
        },
        "policy": {
            "truth_read": False,
            "formal_reference_admitted": False,
            "production_source_modified": False,
            "pilot32_eligible": False,
            "competition_closed": False,
        },
    }


def _check_registration(trial):
    record = read_record(REGISTRATION)
    require(bool(record.pop("registered_at", None)), "Rotation split registration has no timestamp")
    require(canonical_hash(record) == canonical_hash(_registration(trial)),
            "Rotation split registration or source hashes changed")


def _case_command(output, started_ns, deadline_ns):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Rotation split run requires bwrap")
    binds = []
    for path in ("/usr", "/lib", "/lib64"):
        binds += ["--ro-bind", path, path]
    binds += ["--ro-bind", sys.prefix, "/runtime", "--ro-bind", str(ROOT / PACKAGE), "/app/" + PACKAGE]
    for path in WORKER_FILES:
        binds += ["--ro-bind", str(ROOT / path), "/app/" + path]
    binds += ["--bind", str(output), "/output", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
              "--remount-ro", "/", "--chdir", "/app"]
    env = {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc:/app/reports",
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "TZ": "Asia/Shanghai", **THREAD_ENV}
    for key, value in env.items():
        binds += ["--setenv", key, value]
    return [
        "systemd-run", "--user", "--wait", "--pipe", "--collect",
        f"--unit={RUN_ID}_{os.getpid()}_rotation_upper_split",
        "--property=Type=exec", "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
        "--property=MemoryMax=2147483648", "--property=MemorySwapMax=0", "--property=TasksMax=8",
        f"--property=RuntimeMaxSec={WALL_SECONDS}s", "--",
        bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv",
        *binds, "/runtime/bin/python", "-B", "/app/" + WORKER,
        "execute", "/output", str(started_ns), str(deadline_ns),
    ]


def _execute_case():
    case_root = OUTPUT / "rotation_upper_split"
    case_root.mkdir(mode=0o700)
    worker_output = case_root / "worker"
    worker_output.mkdir(mode=0o700)
    started_ns = monotonic_ns()
    deadline_ns = started_ns + WALL_SECONDS * NANO
    command = _case_command(worker_output, started_ns, deadline_ns)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=WALL_SECONDS + 5)
    finished_ns = monotonic_ns()
    log = case_root / "worker.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    write_json(case_root / "supervisor_receipt.json", {
        "case": "rotation_upper_split", "command": command, "returncode": result.returncode,
        "started_ns": started_ns, "finished_ns": finished_ns, "deadline_ns": deadline_ns,
        "elapsed_seconds": (finished_ns - started_ns) / NANO, "worker_log_sha256": sha256_file(log),
    })
    require(result.returncode == 0 and finished_ns < deadline_ns,
            "Rotation split worker failed or missed its deadline")


def _read_case(trial):
    base = OUTPUT / "rotation_upper_split"
    supervisor = read_record(base / "supervisor_receipt.json")
    receipt = read_record(base / "worker/case_receipt.json")
    draft = base / "worker/draft/search.json"
    checkpoint = base / "worker/draft/checkpoint.json"
    require(supervisor["case"] == receipt["case"] == "rotation_upper_split"
            and supervisor["returncode"] == 0
            and supervisor["started_ns"] == receipt["started_ns"]
            and supervisor["deadline_ns"] == receipt["deadline_ns"]
            and receipt["deadline_ns"] - receipt["started_ns"] == WALL_SECONDS * NANO
            and receipt["started_ns"] <= receipt["replay_done_ns"] <= supervisor["finished_ns"] < receipt["deadline_ns"]
            and supervisor["worker_log_sha256"] == sha256_file(base / "worker.log"),
            "Rotation split timing or receipt is inconsistent")
    require(receipt["status"] == "verified_artificial_prefix"
            and receipt["confirmed_match"] is False
            and receipt["search_sha256"] == sha256_file(draft)
            and receipt["checkpoint_sha256"] == sha256_file(checkpoint)
            and receipt["contract_sha256"] == canonical_hash(contract(trial)),
            "Rotation split draft identity changed")
    summary = replay_n5(trial, read_record(draft))
    require(receipt["summary_sha256"] == canonical_hash(summary)
            and receipt["interval"] == summary["interval"]
            and receipt["identity"] == summary["identity"]
            and receipt["competition_upper"] == summary["competition"]["upper"]
            and receipt["rotation_upper_levels"] == sorted({row["upper"] for row in summary["frontier"].values()}),
            "Rotation split receipt differs from independent disk replay")
    return {
        "shape": list(trial.case.shape),
        "epochs": len(tuple(trial.case.epochs)),
        "elapsed_seconds": supervisor["elapsed_seconds"],
        "summary": summary,
        "case_receipt_sha256": sha256_file(base / "worker/case_receipt.json"),
        "supervisor_receipt_sha256": sha256_file(base / "supervisor_receipt.json"),
    }


def _audit(trial):
    return {
        "run_id": RUN_ID,
        "status": "passed_rotation_upper_split_only",
        "registration_sha256": sha256_file(REGISTRATION),
        "case": _read_case(trial),
        "rotation_upper_split_verified": True,
        "competition_upper_below_five_verified": False,
        "dev_association_solver_runs": 0,
        "calibration_or_test_algorithm_runs": 0,
        "truth_read": False,
        "formal_reference_admitted": False,
        "production_source_modified": False,
        "pilot32_eligible": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "verify"))
    phase = parser.parse_args().phase
    trial = load_rotation_trial()
    if phase == "prepare":
        require(not OUTPUT.exists() and not REGISTRATION.exists(), "Rotation split run ID is in use")
        write_json(REGISTRATION, {**_registration(trial), "registered_at": local_time()})
    else:
        _check_registration(trial)
        if phase == "run":
            OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=False)
            _execute_case()
            write_json(OUTPUT / "audit.json", _audit(trial))
        else:
            require(canonical_hash(_audit(trial)) == canonical_hash(read_record(OUTPUT / "audit.json")),
                    "Published rotation split audit differs from read-only replay")
    print((REGISTRATION if phase == "prepare" else OUTPUT / "audit.json").relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
