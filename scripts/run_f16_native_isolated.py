"""Run the native F16 Dev prefix under file, network and resource isolation."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_native_replay import replay_native_artifact
from dualstar.f16_native_contract import NATIVE_METHOD_ID, NativeEpochPolicy, load_native_epoch_case
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_epoch_isolated_v2"
CONFIG = ROOT / "configs/f16_public_pilot_v1.json"
ROSTER = ROOT / "tasks/tca_foundations_dev.csv"
PUBLIC_ROOT = ROOT / "data/v3_public/solver_input"
WORKER = ROOT / "scripts/f16_native_worker.py"
OUTPUT = ROOT / "runs" / RUN_ID
REPORT = ROOT / "reports" / f"{RUN_ID}_report.json"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
NANO = 10**9
MEMORY_MAX = 2 * 1024**3
TASKS_MAX = 8


def scene_ids():
    with ROSTER.open(newline="", encoding="utf-8") as handle:
        return [row["opaque_id"] for row in csv.DictReader(handle)]


def policy():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.pop("schema")
    config.pop("roster")
    return NativeEpochPolicy(**config)


def _binds(scene_path, output):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Native F16 isolated run requires bubblewrap")
    binds = []
    for path in ("/usr", "/lib", "/lib64"):
        if Path(path).exists():
            binds += ["--ro-bind", path, path]
    binds += ["--ro-bind", sys.prefix, "/runtime",
              "--ro-bind", str(ROOT / "dualstar_assoc"), "/app/dualstar_assoc",
              "--ro-bind", str(WORKER), "/app/scripts/f16_native_worker.py",
              "--ro-bind", str(scene_path), "/input/scene.jsonl",
              "--bind", str(output), "/output",
              "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
              "--remount-ro", "/", "--chdir", "/app"]
    env = {
        "PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": "/tmp", "TZ": "Asia/Shanghai",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    }
    for key, value in env.items():
        binds += ["--setenv", key, value]
    return [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL",
            "--clearenv", *binds, "/runtime/bin/python", "-B", "/app/scripts/f16_native_worker.py"]


def _command(scene_id, phase, folder, session, deadline_ns):
    unit = f"{RUN_ID}_{os.getpid()}_{scene_id}_{phase}"
    command = ["systemd-run", "--user", "--wait", "--pipe", "--collect", f"--unit={unit}",
               "--property=Type=exec", "--property=KillMode=control-group",
               "--property=KillSignal=SIGKILL", f"--property=MemoryMax={MEMORY_MAX}",
               "--property=MemorySwapMax=0", f"--property=TasksMax={TASKS_MAX}",
               "--property=OOMPolicy=kill", "--property=RuntimeMaxSec=60s", "--",
               *_binds(PUBLIC_ROOT / f"{scene_id}.jsonl", folder), phase,
               "--session", "/output/session.json", "--deadline-ns", str(deadline_ns)]
    return command, unit


def _run_phase(scene_id, phase, folder, session, deadline_ns):
    command, unit = _command(scene_id, phase, folder, session, deadline_ns)
    started = monotonic_ns()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            timeout=max(1, (deadline_ns - started) / NANO + 2))
    finished = monotonic_ns()
    log = folder / f"{phase}.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    receipt = {
        "phase": phase, "unit": unit, "command": command, "returncode": result.returncode,
        "started_ns": started, "finished_ns": finished,
        "elapsed_seconds": (finished - started) / NANO,
        "stdout_sha256": canonical_hash(result.stdout), "log_sha256": sha256_file(log),
        "events": [json.loads(line) for line in result.stdout.splitlines()
                   if line.startswith("{") and line.endswith("}")],
    }
    write_json(folder / f"{phase}_receipt.json", receipt)
    if result.returncode != 0 or finished >= deadline_ns:
        raise RuntimeError(f"{scene_id} {phase} isolated worker failed or missed deadline")
    return receipt


def _register(p):
    files = [CONFIG, ROSTER, WORKER, Path(__file__),
             ROOT / "dualstar_assoc/dualstar/f16_native_contract.py",
             ROOT / "dualstar_assoc/dualstar/f16_native_search.py",
             ROOT / "dualstar_assoc/dualstar/baselines/f16_native.py",
             ROOT / "dualstar_assoc/dualstar/evaluation/f16_native_epoch_replay.py",
             ROOT / "dualstar_assoc/dualstar/evaluation/f16_native_replay.py"]
    record = {
        "run_id": RUN_ID, "method": NATIVE_METHOD_ID,
        "schema": "f16-native-isolated-registration-v1", "registered_at": local_time(),
        "scene_ids": scene_ids(), "policy": vars(p),
        "inputs": {scene: sha256_file(PUBLIC_ROOT / f"{scene}.jsonl") for scene in scene_ids()},
        "files": {str(path.relative_to(ROOT)): sha256_file(path) for path in files},
        "resources": {"wall_seconds": 60, "search_reserve_seconds": p.replay_reserve_seconds,
                      "memory_max_bytes": MEMORY_MAX, "memory_swap_max_bytes": 0,
                      "tasks_max": TASKS_MAX, "threads": 1,
                      "file_isolation": "bwrap read-only package and one enumerated public JSONL; writable case output",
                      "network": "unshared", "verifier": "separate worker and separate cgroup"},
        "policy": {"truth_read": False, "calibration_or_test_algorithm_runs": 0,
                   "formal_reference_admitted": False, "pilot32_eligible": False},
    }
    write_json(REGISTRATION, record)
    print(REGISTRATION.relative_to(ROOT), flush=True)


def _run(p):
    if OUTPUT.exists():
        raise ValueError(f"Run output already exists: {OUTPUT}")
    OUTPUT.mkdir(mode=0o700, parents=True)
    results = {}
    for scene_id in scene_ids():
        scene_folder = OUTPUT / scene_id
        scene_folder.mkdir(mode=0o700)
        started = monotonic_ns()
        deadline = started + p.wall_seconds * NANO
        search_deadline = deadline - p.replay_reserve_seconds * NANO
        case, _ = load_native_epoch_case(PUBLIC_ROOT / f"{scene_id}.jsonl", scene_id, p)
        session = {"scene_id": scene_id, "start_ns": started, "deadline_ns": deadline,
                   "search_deadline_ns": search_deadline, "contract": case.native_contract()}
        write_json(scene_folder / "session.json", session)
        search = _run_phase(scene_id, "search", scene_folder, session, deadline)
        verify = _run_phase(scene_id, "verify", scene_folder, session, deadline)
        terminal = read_record(scene_folder / "terminal.json")
        results[scene_id] = {"search": search, "verify": verify, "terminal": terminal,
                             "elapsed_seconds": (terminal["replay_done_ns"] - started) / NANO,
                             "artifact_sha256": terminal["search_sha256"],
                             "summary": terminal["summary"]}
        print(f"{scene_id}: {terminal['summary']['interval']} {terminal['summary']['state']}", flush=True)
    report = {"run_id": RUN_ID, "status": "passed_native_isolated_development_prefix",
              "recorded_at": local_time(), "method": NATIVE_METHOD_ID,
              "formal_reference_admitted": False, "declared_role": "public_development_only",
              "policy": {"observations_read": True, "truth_read": False,
                         "association_solver_runs": len(results),
                         "calibration_or_test_algorithm_runs": 0,
                         "native_solver": True, "independent_replay": True,
                         "file_isolation": "bwrap", "resource_isolation": "systemd cgroup v2"},
              "cases": results,
              "next_action": "Read-only audit and compare the native prefix with the frozen bridge; do not admit formal reference yet."}
    write_json(REPORT, report)
    write_json(OUTPUT / "audit.json", report)
    print(REPORT.relative_to(ROOT), flush=True)


def _verify(p):
    report = read_record(REPORT)
    for scene_id, row in report["cases"].items():
        case, _ = load_native_epoch_case(PUBLIC_ROOT / f"{scene_id}.jsonl", scene_id, p)
        artifact = read_record(OUTPUT / scene_id / "search/final.json")
        summary = replay_native_artifact(case, artifact)
        if summary != row["summary"]:
            raise ValueError(f"Read-only host replay disagrees for {scene_id}")
    print(json.dumps({"status": "passed_native_isolated_read_only_replay", "cases": len(report["cases"])}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "run", "verify"))
    args = parser.parse_args()
    p = policy()
    if args.phase == "register":
        if REGISTRATION.exists():
            raise ValueError("Registration already exists")
        _register(p)
    elif args.phase == "run":
        if not REGISTRATION.exists():
            raise ValueError("Register the native run before execution")
        _run(p)
    else:
        _verify(p)


if __name__ == "__main__":
    main()
