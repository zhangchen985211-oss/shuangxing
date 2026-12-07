"""Register, execute, or replay F16 artificial resource and recovery cases."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic_ns
from uuid import uuid4

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import load_cases, make_contract
from dualstar.utils import local_time, sha256_file
from dualstar.verify.f16_search_checkpoint import replay_journal


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "configs/f16_artificial_search.json"
WORKER = ROOT / "scripts/f16_resource_worker.py"
TESTS = ROOT / "dualstar_assoc/tests/test_f16_search_checkpoint.py"
REFERENCE = ROOT / "reports/f16_search_validation_20261119.json"
LIMIT = 2 * 1024**3
NANO = 10**9
REGULAR_SECONDS = 60
LOW_MEMORY = 48 * 1024**2
CUTOFF_REPORT_TOLERANCE_NS = 250_000_000
MATRIX = {
    "continuous_exclusive": ("exclusive_full", None, None),
    "interrupt_before_receipt": ("exclusive_full", "before_receipt", 16),
    "interrupt_after_receipt": ("exclusive_full", "after_receipt", 12),
    "continuous_bounded": ("budget_cutoff", None, None),
    "resume_with_exclusions": ("budget_cutoff", "after_receipt", 37),
    "wall_cutoff": ("exclusive_full", "after_receipt_stall", 15),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _publish(path, value):
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _atomic_write(path, value, descriptor)
    finally:
        os.close(descriptor)


def _registration(run_id, cases):
    reference = read_record(REFERENCE)
    files = (FIXTURE, WORKER, Path(__file__).resolve(), TESTS, REFERENCE,
             ROOT / "dualstar_assoc/dualstar/verify/f16_search_checkpoint.py")
    return {
        "run_id": run_id, "status": "artificial_only", "scope": "public artificial integer rays only",
        "files": {str(path.relative_to(ROOT)): sha256_file(path) for path in files},
        "contracts": {name: make_contract(cases[name]) for name in sorted({row[0] for row in MATRIX.values()})},
        "reference_artifacts": {name: reference["cases"][name]["search_sha256"]
                                for name in {row[0] for row in MATRIX.values()}},
        "matrix": {label: {"case": name, "stage": stage, "ordinal": ordinal, "wall_seconds": REGULAR_SECONDS}
                   for label, (name, stage, ordinal) in MATRIX.items()},
        "resources": {"kernel": "cgroup_v2", "memory_max_bytes": LIMIT, "tasks_max": 1, "swap_max_bytes": 0,
                      "probes": {"memory_bytes": LOW_MEMORY, "wall_seconds": 5},
                      "cutoff_exit_observation_tolerance_ns": CUTOFF_REPORT_TOLERANCE_NS},
        "resume_policy": "same boot and monotonic deadline; committed operation counts and preceding receipt digest",
    }


def _attempt(scenario, deadline, memory, *flags):
    remaining = deadline - monotonic_ns()
    _require(remaining > 0, "F16 scenario exhausted its cumulative wall budget before launch")
    unit = f"f16-artificial-{uuid4().hex}.service"
    cmd = ["systemd-run", "--user", "--wait", "--pipe", f"--unit={unit}", f"--working-directory={ROOT}",
           "--property=Type=exec", "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
           f"--property=MemoryMax={memory}", "--property=MemorySwapMax=0", "--property=TasksMax=1",
           "--property=OOMPolicy=kill", f"--property=RuntimeMaxSec={max(1, remaining // 1000)}us"]
    for key, value in {"PYTHONPATH": str(ROOT / "dualstar_assoc"), "PYTHONDONTWRITEBYTECODE": "1",
                       "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}.items():
        cmd.append(f"--setenv={key}={value}")
    cmd += [sys.executable, str(WORKER), scenario, "--deadline-ns", str(deadline), "--memory-bytes", str(memory), *flags]
    started = monotonic_ns()
    try:
        child = subprocess.run(cmd, capture_output=True, text=True, timeout=remaining / NANO + 2)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=3, check=False)
        raise
    returned = monotonic_ns()
    # Failed units remain loaded long enough to read the manager's structured receipt.
    properties = {}
    if child.returncode != 0:
        manager = subprocess.run(["systemctl", "--user", "show", unit, "-p", "Result", "-p", "ExecMainCode",
                                  "-p", "ExecMainStatus", "-p", "ExecMainExitTimestampMonotonic"],
                                 capture_output=True, text=True, timeout=3, check=True)
        properties = dict(line.split("=", 1) for line in manager.stdout.splitlines())
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, timeout=3, check=False)
    return {"unit": unit, "started_ns": started, "returned_ns": returned, "deadline_ns": deadline,
            "memory_bytes": memory, "returncode": child.returncode, "manager": properties,
            "events": [json.loads(line) for line in child.stdout.splitlines()], "stderr": child.stderr}


def _event(attempt, name):
    matches = [row for row in attempt["events"] if row["event"] == name]
    _require(len(matches) == 1, f"Expected one {name} event: {attempt}")
    return matches[0]


def _check_limits(attempt):
    for row in [item for item in attempt["events"] if item["event"] in {"limits", "result", "thread_denied"}]:
        _require(row["cgroup"].endswith("/" + attempt["unit"]) and row["memory.max"] == attempt["memory_bytes"]
                 and row["memory.swap.max"] == 0 and row["pids.max"] == 1 and row["pids.current"] == 1
                 and 0 < row["memory.peak"] <= attempt["memory_bytes"], "F16 cgroup settings or peak changed")
    _event(attempt, "limits")


def _search(folder, label, item, case, registration_sha):
    start = monotonic_ns()
    session = {"label": label, "case_contract": make_contract(case), "registration_sha256": registration_sha,
               "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "start_ns": start,
               "deadline_ns": start + item["wall_seconds"] * NANO, "memory_bytes": LIMIT}
    folder.mkdir()
    session_file = folder / "session.json"
    _publish(session_file, session)
    flags = ["--session", str(session_file)]
    if item["stage"] is not None:
        flags += ["--stop-stage", item["stage"], "--stop-ordinal", str(item["ordinal"])]
    attempts = [_attempt("search", session["deadline_ns"], LIMIT, *flags)]
    interruption = None
    journal = folder / "journal"
    if item["stage"] not in (None, "after_receipt_stall"):
        state = replay_journal(journal, case, session)
        _require(state is not None, f"{label}: missing recoverable prefix")
        interruption = {"ordinal": state.ordinal, "receipt_sha256": state.receipt_sha256,
                        "uncommitted_snapshot": (journal / f'{item["ordinal"]:04d}.json').exists() and
                                                not (journal / f'{item["ordinal"]:04d}.ready.json').exists()}
        attempts.append(_attempt("search", session["deadline_ns"], LIMIT, "--session", str(session_file),
                                 "--head", state.receipt_sha256))
    last = replay_journal(journal, case, session)
    _require(last is not None, f"{label}: missing final proof")
    return {"session_sha256": sha256_file(session_file), "attempts": attempts, "interruption": interruption,
            "ordinal": last.ordinal, "receipt_sha256": last.receipt_sha256, "search_sha256": sha256_file(last.path),
            "summary": last.artifact["summary"]}


def _check_search(folder, label, item, case, registration_sha, reference, result):
    session_file = folder / "session.json"
    session = read_record(session_file)
    _require(result["session_sha256"] == sha256_file(session_file) and session["label"] == label
             and session["registration_sha256"] == registration_sha and session["memory_bytes"] == LIMIT
             and session["deadline_ns"] - session["start_ns"] == item["wall_seconds"] * NANO,
             f"{label}: session binding changed")
    deadline = session["deadline_ns"]
    journal = folder / "journal"
    last = replay_journal(journal, case, session)
    _require(last is not None and result["ordinal"] == last.ordinal and result["receipt_sha256"] == last.receipt_sha256
             and result["search_sha256"] == sha256_file(last.path) and result["summary"] == last.artifact["summary"],
             f"{label}: final snapshot or digest changed")
    attempts = result["attempts"]
    for attempt in attempts:
        _check_limits(attempt)
        _require(attempt["deadline_ns"] == deadline and attempt["memory_bytes"] == LIMIT
                 and session["start_ns"] <= attempt["started_ns"] < deadline
                 and all(row.get("pids_denied", 0) == 0 for row in attempt["events"]),
                 f"{label}: attempt reset its budget or tried to start another task")
    stage, ordinal = item["stage"], item["ordinal"]
    if stage is not None:
        stop = _event(attempts[0], "interruption")
        status = int(attempts[0]["manager"]["ExecMainStatus"])
        exited = int(attempts[0]["manager"]["ExecMainExitTimestampMonotonic"]) * 1000
        _require(attempts[0]["returncode"] != 0 and stop["ordinal"] == ordinal and stop["stage"] == stage
                 and attempts[0]["manager"]["ExecMainCode"] == "2"
                 and attempts[0]["started_ns"] <= stop["monotonic_ns"] <= exited <= deadline + CUTOFF_REPORT_TOLERANCE_NS,
                 f"{label}: interrupted worker did not stop within the expected clock window")
        if stage == "after_receipt_stall":
            _require(len(attempts) == 1 and status in {signal.SIGALRM, signal.SIGKILL}
                     and deadline - 5_000_000 <= exited and last.ordinal == ordinal
                     and (last.artifact["summary"]["lower"], last.artifact["summary"]["upper"],
                          last.artifact["summary"]["identity"]) == (2, 2, "unresolved")
                     and last.artifact["summary"]["cells_unchecked"] == 1,
                     "Wall cutoff failed to preserve a conservative final covered result")
            return
        stopped_at = ordinal - int(stage == "before_receipt")
        resumed = replay_journal(journal, case, session, at=stopped_at)
        _require(len(attempts) == 2 and status == signal.SIGKILL
                 and attempts[0]["returned_ns"] <= attempts[1]["started_ns"]
                 and result["interruption"] == {"ordinal": stopped_at, "receipt_sha256": resumed.receipt_sha256,
                                                "uncommitted_snapshot": stage == "before_receipt"}
                 and _event(attempts[1], "result")["resumed_from"] == stopped_at,
                 f"{label}: resume did not consume the last committed prefix")
        if label == "resume_with_exclusions":
            _require(resumed.artifact["summary"]["local_epoch_exclusions"] > 0,
                     "The interrupted bounded case did not preserve any nontrivial cell proof")
    else:
        _require(len(attempts) == 1 and _event(attempts[0], "result")["resumed_from"] is None,
                 f"{label}: expected continuous search")
    final = _event(attempts[-1], "result")
    _require(attempts[-1]["returncode"] == 0 and final["complete"] is True and final["finished_ns"] < deadline
             and final["receipt_sha256"] == last.receipt_sha256 and final["ordinal"] == last.ordinal
             and final["search_sha256"] == result["search_sha256"] == reference,
             f"{label}: final evidence differs from the frozen search or finished late")


def _check_probes(probes):
    _require(set(probes) == {"thread", "memory"}, "Missing F16 kernel probe")
    thread, memory = probes["thread"], probes["memory"]
    for attempt in probes.values():
        _check_limits(attempt)
    _require(thread["memory_bytes"] == LIMIT and thread["returncode"] == 0, "F16 task cap probe failed")
    _require(_event(thread, "thread_denied")["pids_denied"] > 0, "Kernel did not register the denied thread")
    _require(memory["memory_bytes"] == LOW_MEMORY and memory["returncode"] != 0
             and memory["manager"]["Result"] == "oom-kill"
             and int(memory["manager"]["ExecMainStatus"]) == signal.SIGKILL, "F16 memory cap probe failed")


def _verify(output, registration, audit, cases, digest):
    _require(audit["status"] == "passed" and audit["registration_sha256"] == digest
             and set(audit["cases"]) == set(registration["matrix"])
             and audit["artificial_search_runs"] == len(registration["matrix"])
             and audit["dev_association_solver_runs"] == audit["calibration_or_test_algorithm_runs"] == 0
             and audit["truth_read"] is False and audit["tca_policy"] == "STOP_BEFORE_PILOT32",
             "F16 resource audit changed")
    for label, result in audit["cases"].items():
        item = registration["matrix"][label]
        case = cases[item["case"]]
        _check_search(output / label, label, item, case, digest,
                      registration["reference_artifacts"][case.name], result)
    _check_probes(audit["probes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    _require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id), "Invalid run ID")
    output = ROOT / "runs" / args.run_id
    registration_path = ROOT / "reports" / f"{args.run_id}_registration.json"
    cases = load_cases(read_record(FIXTURE))
    expected = _registration(args.run_id, cases)
    if args.mode == "prepare":
        _require(not registration_path.exists() and not output.exists(), "F16 resource run ID already in use")
        _publish(registration_path, {**expected, "registered_at": local_time()})
        print(registration_path.relative_to(ROOT))
        return
    registered = read_record(registration_path)
    _require(datetime.fromisoformat(registered.pop("registered_at")).tzinfo and registered == expected,
             "F16 resource registration, inputs or implementation changed")
    digest = sha256_file(registration_path)
    if args.mode == "run":
        output.mkdir(exist_ok=False)
        results = {}
        try:
            for label, item in expected["matrix"].items():
                case = cases[item["case"]]
                result = _search(output / label, label, item, case, digest)
                results[label] = result
                _check_search(output / label, label, item, case, digest,
                              expected["reference_artifacts"][case.name], result)
                print(f"{label}: ordinal={result['ordinal']} identity={result['summary']['identity']}", flush=True)
            probes = {name: _attempt(f"{name}_probe", monotonic_ns() + 5 * NANO, memory)
                      for name, memory in (("thread", LIMIT), ("memory", LOW_MEMORY))}
            _check_probes(probes)
            _require(expected == _registration(args.run_id, cases) and digest == sha256_file(registration_path),
                     "F16 resource sources or registration changed during execution")
            audit = {"status": "passed", "registration_sha256": digest, "recorded_at": local_time(),
                     "cases": results, "probes": probes, "artificial_search_runs": len(results),
                     "dev_association_solver_runs": 0, "calibration_or_test_algorithm_runs": 0,
                     "truth_read": False, "tca_policy": "STOP_BEFORE_PILOT32"}
            _publish(output / "audit.json", audit)
        except Exception as exc:
            _publish(output / "failure.json", {"status": "failed", "reason": str(exc), "completed_cases": results})
            raise
    else:
        _verify(output, expected, read_record(output / "audit.json"), cases, digest)
    print((output / "audit.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
