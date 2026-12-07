"""Register, run and replay the paired artificial N5 competition controls."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from f16_competition_bridge_v2_20261122 import (
    FIXTURE, METHOD, ROOT, ROSTER, contract, load_trials, plan_gates, replay_bridge,
)


RUN_ID = "20261122_f16_mapping_obstruction_bridge_v2"
WORKER = "scripts/audit_f16_competition_bridge_v2_20261122.py"
REGISTRATION = ROOT / "reports" / (RUN_ID + "_registration.json")
OUTPUT = ROOT / "runs" / RUN_ID
PACKAGE = "dualstar_assoc/dualstar"
INPUTS = (FIXTURE, WORKER, "reports/f16_competition_bridge_v2_20261122.py",
          "reports/f16_bound_matching_n5_20261122.py", "reports/f16_bound_search_n5_contract_20261122.py",
          "reports/f16_bound_search_n5_replay_20261122.py", "reports/f16_bound_search_n5_producer_20261122.py",
          "reports/f16_bound_search_contract_20261121.py", "reports/f16_bound_search_replay_20261121.py",
          "reports/f16_bound_search_20261121.py")
TESTS = ("reports/test_f16_competition_bridge_v2_20261122.py", "reports/test_f16_rotation_upper_split_20261122.py",
         "reports/test_f16_bound_search_n5_20261122.py", "reports/test_f16_bound_search_20261122.py",
         "dualstar_assoc/tests/test_f16_adaptation.py", "dualstar_assoc/tests/test_f16_search.py",
         "dualstar_assoc/tests/test_f16_search_checkpoint.py")
NS = 10**9
WALL, SEARCH_RESERVE, REPLAY_RESERVE = 60, 20, 10
MEMORY, TASKS = 2**31, 8
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
POLICY = {"truth_read": False, "new_dev_parents": 0, "calibration_or_test_algorithm_runs": 0,
          "formal_reference_admitted": False, "production_source_modified": False, "pilot32_eligible": False}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def durable_json(path, value):
    require(not path.exists(), f"Refusing to replace {path}")
    write_json(path, value)
    for target, flags in ((path, os.O_RDONLY), (path.parent, os.O_RDONLY | os.O_DIRECTORY)):
        fd = os.open(target, flags | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def registration(trials):
    files = {*INPUTS, *TESTS, "reports/run_f16_competition_bridge_v2_20261122_screen.sh",
             "reports/f16_rotation_upper_split_contract_20261122.py", "configs/f16_artificial_search.json",
             "configs/f16_bound_search_20261121.json", "configs/f16_bound_search_n5_20261122.json",
             "技术实施方案_从零实现_完整版_20261117.md"}
    files.update(str(p.relative_to(ROOT)) for p in (ROOT / PACKAGE).rglob("*.py"))
    return {
        "run_id": RUN_ID, "method": METHOD, "scope": "fresh paired artificial N5/K4 search only",
        "files": {p: sha256_file(ROOT / p) for p in sorted(files)},
        "contracts": {name: contract(trial) for name, trial in trials.items()},
        "paired_edit": "append a repeat of epoch 3 in both controls; change one common point by (0,4,0) only in the edited epoch 4",
        "gates": ["same feasible N=5 lower", "repeated case preserves a same-pose tie", "edited case: local and prefix upper 5; full competition upper <5",
                  "no increase in composed bounds or survivors", "no wall cutoff of the local stage"],
        "per_case": {"wall_seconds": WALL, "post_search_reserve_seconds": SEARCH_RESERVE,
                     "replay_and_publish_reserve_seconds": REPLAY_RESERVE,
                     "memory_max_bytes": MEMORY, "swap_max_bytes": 0, "tasks_max": TASKS,
                     "threads": THREAD_ENV, "stages_share_deadline": True,
                     "input_isolation": "bwrap read-only enumerated fixtures/sources, unshared network"},
        "policy": POLICY,
    }


def run_worker(trial, output, start, deadline):
    from dualstar.baselines.f16_adaptation import propose_obstruction
    from dualstar.f16_adaptation_contract import full_mappings
    from f16_bound_search_n5_producer_20261122 import run_n5_search

    run_n5_search(output / "local", trial, deadline_ns=deadline, work_until_ns=deadline - SEARCH_RESERVE * NS)
    attempts = []
    cutoff = deadline - REPLAY_RESERVE * NS
    for mapping in full_mappings(trial.case):
        require(monotonic_ns() < cutoff, "Bridge proof proposal cutoff")
        attempts.append(propose_obstruction(trial.case, mapping))
    durable_json(output / "obstructions.json", {"contract": contract(trial),
                 "local_search_sha256": sha256_file(output / "local/search.json"), "obstructions": attempts})
    require(monotonic_ns() < cutoff, "Bridge evidence missed the replay reserve")
    subprocess.run([sys.executable, "-B", __file__, "replay-once", trial.name, str(output), str(start), str(deadline)],
                   check=True, timeout=(deadline - monotonic_ns()) / NS)
    require(monotonic_ns() < deadline, "Bridge worker missed the shared deadline")


def replay_path(trial, output, deadline):
    local, checkpoint, obs = (output / p for p in ("local/search.json", "local/checkpoint.json", "obstructions.json"))
    search = read_record(local)
    committed = read_record(checkpoint)
    expected = {"version": "f16-nested-checkpoint-n5-v1", "contract": trial.contract(),
                "deadline_ns": deadline, "work_until_ns": deadline - SEARCH_RESERVE * NS}
    require(set(committed) == {"session", "evidence"} and canonical_hash(committed["session"]) == canonical_hash(expected)
            and canonical_hash(committed["evidence"]) == canonical_hash(search["evidence"]),
            "Bridge replay is not reading a committed local prefix")
    hashes = {str(p.relative_to(output)): sha256_file(p) for p in (local, checkpoint, obs)}
    result = replay_bridge(trial, search, read_record(obs), hashes["local/search.json"])
    require(not any(k in sys.modules for k in ("numpy", "scipy", "dualstar.baselines.f16_adaptation",
                                               "f16_bound_search_n5_producer_20261122")),
            "Bridge verifier unexpectedly imported a numerical proposer")
    return {"contract_sha256": canonical_hash(contract(trial)), "files": hashes,
            "summary_sha256": canonical_hash(result)}, result


def replay_once(trial, output, start, deadline):
    bindings, result = replay_path(trial, output, deadline)
    replay_done = monotonic_ns()
    require(start <= replay_done < deadline, "Bridge exact replay missed the shared deadline")
    durable_json(output / "verified.json", {**bindings, "case": trial.name, "started_ns": start,
                 "replay_done_ns": replay_done, "deadline_ns": deadline, "summary": result})
    require(monotonic_ns() < deadline, "Bridge verified receipt did not reach disk in time")


def command(name, output, start, deadline):
    bwrap = shutil.which("bwrap")
    require(bwrap is not None, "Bridge run requires bwrap")
    binds = [item for path in ("/usr", "/lib", "/lib64") for item in ("--ro-bind", path, path)]
    binds += ["--ro-bind", sys.prefix, "/runtime", "--ro-bind", str(ROOT / PACKAGE), f"/app/{PACKAGE}"]
    for path in INPUTS:
        binds += ["--ro-bind", str(ROOT / path), f"/app/{path}"]
    env = {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc:/app/reports",
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "TZ": "Asia/Shanghai", **THREAD_ENV}
    setenv = [item for key, value in env.items() for item in ("--setenv", key, value)]
    return ["systemd-run", "--user", "--wait", "--pipe", "--collect", f"--unit={RUN_ID}_{os.getpid()}_{name}",
            "--property=Type=exec", "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
            f"--property=MemoryMax={MEMORY}", "--property=MemorySwapMax=0", f"--property=TasksMax={TASKS}",
            f"--property=RuntimeMaxSec={WALL}s", "--", bwrap, "--die-with-parent", "--new-session", "--unshare-all",
            "--cap-drop", "ALL", "--clearenv", *binds, "--bind", str(output), "/output", "--proc", "/proc",
            "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/", "--chdir", "/app", *setenv,
            "/runtime/bin/python", "-B", f"/app/{WORKER}", "worker", name, "/output", str(start), str(deadline)]


def execute(name):
    case_dir = OUTPUT / name
    worker_dir = case_dir / "worker"
    worker_dir.mkdir(mode=0o700, parents=True)
    start = monotonic_ns()
    deadline = start + WALL * NS
    argv = command(name, worker_dir, start, deadline)
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=WALL + 5)
    finish = monotonic_ns()
    log = case_dir / "worker.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    durable_json(case_dir / "supervisor.json", {"case": name, "started_ns": start, "finished_ns": finish,
                 "deadline_ns": deadline, "command": argv, "returncode": result.returncode,
                 "worker_log_sha256": sha256_file(log)})
    require(result.returncode == 0 and finish < deadline,
            f"{name} did not finish the verified output before its cutoff; see {log.relative_to(ROOT)}")


def audit(trials):
    cases = {}
    for name, trial in trials.items():
        base = OUTPUT / name
        worker = base / "worker"
        supervisor = read_record(base / "supervisor.json")
        receipt = read_record(worker / "verified.json")
        start, done, deadline = (supervisor[k] for k in ("started_ns", "finished_ns", "deadline_ns"))
        require(name == supervisor["case"] == receipt["case"] and supervisor["returncode"] == 0
                and start == receipt["started_ns"] and deadline == receipt["deadline_ns"]
                and deadline - start == WALL * NS and start <= receipt["replay_done_ns"] <= done < deadline
                and supervisor["worker_log_sha256"] == sha256_file(base / "worker.log"), "Bridge timing mismatch")
        bindings, summary = replay_path(trial, worker, deadline)
        require(all(receipt[k] == value for k, value in bindings.items())
                and canonical_hash(receipt["summary"]) == bindings["summary_sha256"], "Bridge receipt mismatch")
        cases[name] = {**summary, "elapsed_seconds": (done - start) / NS,
                       "verified_sha256": sha256_file(worker / "verified.json"),
                       "supervisor_sha256": sha256_file(base / "supervisor.json")}
    gates = plan_gates(cases)
    return {"run_id": RUN_ID, "registration_sha256": sha256_file(REGISTRATION),
            "status": "passed_artificial_pair" if all(gates.values()) else "completed_gate_not_met",
            "gates": gates, "cases": cases, "policy": POLICY}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "verify", "worker", "replay-once"))
    parser.add_argument("worker_args", nargs="*")
    args = parser.parse_args()
    phase, trials = args.phase, load_trials()
    if phase in ("worker", "replay-once"):
        name, out, start, deadline = args.worker_args
        start, deadline = int(start), int(deadline)
        require(deadline - start == WALL * NS and start <= monotonic_ns() < deadline, "Invalid bridge deadline")
        fn = run_worker if phase == "worker" else replay_once
        fn(trials[name], Path(out), start, deadline)
        return
    require(not args.worker_args, "No worker arguments expected")
    if phase == "prepare":
        require(not OUTPUT.exists() and not REGISTRATION.exists(), "Bridge run ID in use")
        durable_json(REGISTRATION, {**registration(trials), "registered_at": local_time()})
        print(REGISTRATION.relative_to(ROOT), flush=True)
        return
    frozen = read_record(REGISTRATION)
    require(bool(frozen.pop("registered_at", None)) and canonical_hash(frozen) == canonical_hash(registration(trials)),
            "Bridge registration, input or source changed")
    if phase == "run":
        OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in ROSTER:
            execute(name)
        result = audit(trials)
        durable_json(OUTPUT / "audit.json", result)
        print(result["status"], result["gates"], flush=True)
    else:
        require(canonical_hash(audit(trials)) == canonical_hash(read_record(OUTPUT / "audit.json")),
                "Published bridge audit differs from disk replay")
    print((OUTPUT / "audit.json").relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
