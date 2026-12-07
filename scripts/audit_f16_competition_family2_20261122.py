"""Run a pre-registered, independent artificial family with the frozen v2 bridge."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

from audit_f16_competition_bridge_v2_20261122 import (
    INPUTS as BRIDGE_FILES, MEMORY, NS, PACKAGE, POLICY, REPLAY_RESERVE, SEARCH_RESERVE,
    TASKS, THREAD_ENV, WALL, durable_json, replay_once, replay_path, require,
)
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_adaptation_contract import full_mappings
from dualstar.utils import canonical_hash, local_time, sha256_file
from f16_competition_bridge_v2_20261122 import FIXTURE as OLD_FIXTURE, ROOT, contract
from f16_competition_family2_20261122 import METHOD, ROSTER, load_trials, plan_gates


RUN_ID = "20261122_f16_competition_family2_v1"
ENTRY = "scripts/audit_f16_competition_family2_20261122.py"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
OUTPUT = ROOT / "runs" / RUN_ID
INPUTS = (ENTRY, "reports/f16_competition_family2_20261122.py",
          *(path for path in BRIDGE_FILES if path != OLD_FIXTURE))


def registration(trials):
    files = {*INPUTS, "reports/test_f16_competition_family2_20261122.py",
             "reports/run_f16_competition_family2_20261122_screen.sh",
             "技术实施方案_从零实现_完整版_20261117.md"}
    files.update(str(p.relative_to(ROOT)) for p in (ROOT / PACKAGE).rglob("*.py"))
    return {
        "run_id": RUN_ID, "method": METHOD,
        "scope": "constructed N5/K4 family; a B-only coincident ray pair, its split, and a square partial case",
        "files": {p: sha256_file(ROOT / p) for p in sorted(files)},
        "contracts": {name: contract(trial) for name, trial in trials.items()},
        "edits": "split moves A4 and B1 by (0,0,4) only in epoch 4; square partial replaces B1 across all epochs",
        "gates": ["B-only tie (competition upper 5) survives",
                  "split closes only with full bridge (competition upper 4)",
                  "square partial stays without a bijection claim and closes [4,5] to [4,4]",
                  "monotone bounds, candidate status only, no local wall cutoff"],
        "per_case": {"wall_seconds": WALL, "post_search_reserve_seconds": SEARCH_RESERVE,
                     "replay_reserve_seconds": REPLAY_RESERVE, "memory_max_bytes": MEMORY,
                     "swap_max_bytes": 0, "tasks_max": TASKS, "threads": THREAD_ENV,
                     "input_isolation": "bwrap read-only enumerated artificial code and package, unshared network"},
        "policy": POLICY,
    }


def run_worker(trial, output, start, deadline):
    from dualstar.baselines.f16_adaptation import propose_obstruction
    from f16_bound_search_n5_producer_20261122 import run_n5_search

    run_n5_search(output / "local", trial, deadline_ns=deadline, work_until_ns=deadline - SEARCH_RESERVE * NS)
    evidence, cutoff = [], deadline - REPLAY_RESERVE * NS
    for mapping in full_mappings(trial.case):
        require(monotonic_ns() < cutoff, "Family 2 obstruction proposal cutoff")
        evidence.append(propose_obstruction(trial.case, mapping))
    durable_json(output / "obstructions.json", {"contract": contract(trial),
                 "local_search_sha256": sha256_file(output / "local/search.json"), "obstructions": evidence})
    require(monotonic_ns() < cutoff, "Family 2 missed the replay reserve")
    subprocess.run([sys.executable, "-B", __file__, "replay-once", trial.name, str(output), str(start), str(deadline)],
                   check=True, timeout=(deadline - monotonic_ns()) / NS)
    require(monotonic_ns() < deadline, "Family 2 worker missed the shared deadline")


def execute(name):
    directory = OUTPUT / name
    output = directory / "worker"
    output.mkdir(mode=0o700, parents=True)
    bwrap = shutil.which("bwrap")
    require(bwrap is not None, "Family 2 needs the registered sandbox")
    mounts = [item for path in ("/usr", "/lib", "/lib64") for item in ("--ro-bind", path, path)]
    mounts += ["--ro-bind", sys.prefix, "/runtime", "--ro-bind", str(ROOT / PACKAGE), "/app/" + PACKAGE]
    for path in INPUTS:
        mounts += ["--ro-bind", str(ROOT / path), "/app/" + path]
    env = {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc:/app/reports",
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "TZ": "Asia/Shanghai", **THREAD_ENV}
    setenv = [item for key, value in env.items() for item in ("--setenv", key, value)]
    start = monotonic_ns()
    deadline = start + WALL * NS
    argv = ["systemd-run", "--user", "--wait", "--pipe", "--collect", f"--unit={RUN_ID}_{os.getpid()}_{name}",
            "--property=Type=exec", "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
            f"--property=MemoryMax={MEMORY}", "--property=MemorySwapMax=0", f"--property=TasksMax={TASKS}",
            f"--property=RuntimeMaxSec={WALL}s", "--", bwrap, "--die-with-parent", "--new-session", "--unshare-all",
            "--cap-drop", "ALL", "--clearenv", *mounts, "--bind", str(output), "/output", "--proc", "/proc",
            "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/", "--chdir", "/app", *setenv,
            "/runtime/bin/python", "-B", "/app/" + ENTRY, "worker", name, "/output", str(start), str(deadline)]
    process = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=WALL + 5)
    finish = monotonic_ns()
    log = directory / "worker.log"
    log.write_text(process.stdout + process.stderr, encoding="utf-8")
    durable_json(directory / "supervisor.json", {"case": name, "command": argv, "returncode": process.returncode,
                 "started_ns": start, "finished_ns": finish, "deadline_ns": deadline, "worker_log_sha256": sha256_file(log)})
    require(process.returncode == 0 and finish < deadline,
            f"{name}: isolation/replay not completed before cutoff; see {log.relative_to(ROOT)}")


def audit(trials):
    cases = {}
    for name, trial in trials.items():
        directory = OUTPUT / name
        supervisor = read_record(directory / "supervisor.json")
        receipt_path = directory / "worker/verified.json"
        receipt = read_record(receipt_path)
        start, finish, deadline = (supervisor[key] for key in ("started_ns", "finished_ns", "deadline_ns"))
        require(supervisor["case"] == receipt["case"] == name and supervisor["returncode"] == 0
                and supervisor["worker_log_sha256"] == sha256_file(directory / "worker.log")
                and receipt["started_ns"] == start and receipt["deadline_ns"] == deadline
                and deadline - start == WALL * NS and start <= receipt["replay_done_ns"] <= finish < deadline,
                f"{name}: invalid timing or logs")
        bindings, summary = replay_path(trial, directory / "worker", deadline)
        require(all(receipt[k] == value for k, value in bindings.items())
                and canonical_hash(receipt["summary"]) == bindings["summary_sha256"], f"{name}: changed receipt")
        cases[name] = {**summary, "elapsed_seconds": (finish - start) / NS,
                       "verified_sha256": sha256_file(receipt_path),
                       "supervisor_sha256": sha256_file(directory / "supervisor.json")}
    gates = plan_gates(cases)
    return {"run_id": RUN_ID, "registration_sha256": sha256_file(REGISTRATION), "gates": gates, "cases": cases,
            "status": "passed_artificial_family2" if all(gates.values()) else "completed_gate_not_met",
            "shared_deadline_verified": True, "policy": POLICY}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "verify", "worker", "replay-once"))
    parser.add_argument("worker_args", nargs="*")
    args = parser.parse_args()
    phase, trials = args.phase, load_trials()
    if phase in ("worker", "replay-once"):
        name, out, start, deadline = args.worker_args
        start, deadline = int(start), int(deadline)
        require(deadline - start == WALL * NS and start <= monotonic_ns() < deadline, "Invalid family 2 deadline")
        (run_worker if phase == "worker" else replay_once)(trials[name], Path(out), start, deadline)
        return
    require(not args.worker_args, "No worker args expected")
    if phase == "prepare":
        require(not OUTPUT.exists() and not REGISTRATION.exists(), "Family 2 run ID in use")
        durable_json(REGISTRATION, {**registration(trials), "registered_at": local_time()})
        print(REGISTRATION.relative_to(ROOT), flush=True)
        return
    frozen = read_record(REGISTRATION)
    require(bool(frozen.pop("registered_at", None)) and canonical_hash(frozen) == canonical_hash(registration(trials)),
            "Family 2 registration changed")
    if phase == "run":
        OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in ROSTER:
            execute(name)
        result = audit(trials)
        durable_json(OUTPUT / "audit.json", result)
        print(result["status"], result["gates"], flush=True)
    else:
        require(canonical_hash(audit(trials)) == canonical_hash(read_record(OUTPUT / "audit.json")),
                "Family 2 audit differs from exact disk replay")
    print((OUTPUT / "audit.json").relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
