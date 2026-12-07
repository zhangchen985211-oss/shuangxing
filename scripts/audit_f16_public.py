"""Register, execute, or replay the bounded v3 F16 development comparison."""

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

from f16_public_worker import MEMORY_MAX, NANO, PUBLIC_ROOT, ROOT, checked_artifacts

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.process_supervisor import _publish_terminal
from dualstar.f16_public_contract import METHODS, PublicPolicy, load_public_case
from dualstar.f16_search_contract import SOURCE_PATHS
from dualstar.utils import canonical_hash, local_time, read_tasks, sha256_file


CONFIG = ROOT / "configs/f16_public_pilot_v1.json"
DEV = ROOT / "tasks/dev_opaque.csv"
PRIOR = ROOT / "reports/20261118_tca_depth_v1_registration.json"
WORKER = ROOT / "scripts/f16_public_worker.py"
SEARCH_TAIL_NS = NANO
THREAD_ENV = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
POLICY = {"declared_role": "previously_used_dev", "truth_read": False, "accuracy_scored": False,
          "independent_heldout_claim": False, "calibration_or_test_algorithm_runs": 0,
          "formal_reference_admitted": False, "tca_policy": "STOP_BEFORE_PILOT32"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _publish(path, data):
    # Reuse the durable exclusive writer for each immutable receipt name.
    target = path.parent / (path.name + ".pending")
    target.mkdir(exist_ok=False)
    fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _publish_terminal(fd, data)
        os.link("terminal.json", path.name, src_dir_fd=fd, dst_dir_fd=parent_fd, follow_symlinks=False)
        os.fsync(parent_fd)
    finally:
        os.close(fd)
        os.close(parent_fd)
        (target / "terminal.json").unlink(missing_ok=True)
        target.rmdir()


def _registration(run_id):
    cfg = read_record(CONFIG)
    _require(cfg.pop("schema") == "f16-v3-public-pilot-v1"
             and cfg.pop("roster") == "tasks/tca_foundations_dev.csv", "Unexpected F16 public configuration")
    policy = PublicPolicy(**cfg)
    _require(policy.replay_reserve_seconds >= 3, "F16 replay needs time after the search cutoff")
    roster = ROOT / "tasks/tca_foundations_dev.csv"
    dev, prior = set(read_tasks(DEV)), read_record(PRIOR)["selected_inputs"]
    cases, inputs = {}, {}
    for scene in read_tasks(roster):
        _require(scene in dev and scene in prior, "F16 public ID is outside the previously used dev roster")
        path = PUBLIC_ROOT / f"{scene}.jsonl"
        for mode in METHODS:
            case, _ = load_public_case(path, scene, mode, policy)
            _require(case.input_sha256 == prior[scene]["input_sha256"], "F16 public input changed since prior dev use")
            inputs[str(path.relative_to(ROOT))] = case.input_sha256
            cases[f"{scene}_{mode}"] = case.contract()
    _require(len(cases) == 6 and {len(c["source_epochs"]) for c in cases.values()} == {2, 3},
             "F16 public comparison requires its three fixed K=2/3 scenes")

    pkg = ROOT / "dualstar_assoc/dualstar"
    files = [CONFIG, roster, DEV, PRIOR, Path(__file__).resolve(), WORKER,
             ROOT / "scripts/f16_resource_worker.py", ROOT / "dualstar_assoc/tests/test_f16_public.py",
             *(pkg / name for name in (*SOURCE_PATHS, "f16_public_contract.py", "io/v3_reader.py",
                                      "evaluation/f16_public_replay.py", "evaluation/process_supervisor.py",
                                      "verify/f16_public_session.py"))]
    return {
        "run_id": run_id, "files": {str(path.relative_to(ROOT)): sha256_file(path) for path in files},
        "inputs": inputs, "cases": cases, "policy": POLICY,
        "resources": {"cgroup": "v2", "memory_max_bytes": MEMORY_MAX, "swap_max_bytes": 0, "tasks_max": 1,
                      "clock": "one monotonic deadline per scene and mode; includes launch, both readers, search, replay, terminal fsync and digest",
                      "wall_seconds": policy.wall_seconds, "replay_reserve_seconds": policy.replay_reserve_seconds,
                      "search_tail_ns": SEARCH_TAIL_NS, "controller_audit": "batch audit and later disk replay outside stopwatch"},
        "acceptance": "all cases return independently replayed conservative evidence under the shared deadline; no lower-bound target or accuracy claim",
    }


def _attempt(phase, session_path, deadline_ns):
    unit = f"f16-public-{uuid4().hex}.service"
    env = {**THREAD_ENV, "PYTHONPATH": str(ROOT / "dualstar_assoc"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    started_ns = monotonic_ns()
    remaining = deadline_ns - started_ns
    _require(remaining > 0, "F16 public phase exhausted its wall budget before launch")
    command = [
        "systemd-run", "--user", "--wait", "--pipe", f"--unit={unit}", f"--working-directory={ROOT}",
        "--property=Type=exec", "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
        f"--property=MemoryMax={MEMORY_MAX}", "--property=MemorySwapMax=0", "--property=TasksMax=1",
        "--property=OOMPolicy=kill", f"--property=RuntimeMaxSec={max(1, remaining // 1000)}us",
        *(f"--setenv={key}={value}" for key, value in env.items()),
        sys.executable, str(WORKER), phase, "--session", str(session_path), "--deadline-ns", str(deadline_ns),
    ]
    try:
        child = subprocess.run(command, capture_output=True, text=True, timeout=remaining / NANO + 1)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=3, check=False)
        raise
    returned_ns = monotonic_ns()
    manager = {}
    if child.returncode != 0:
        status = subprocess.run(["systemctl", "--user", "show", unit, "-p", "Result", "-p", "ExecMainCode",
                                 "-p", "ExecMainStatus", "-p", "ExecMainExitTimestampMonotonic"],
                                capture_output=True, text=True, timeout=3, check=True)
        manager = dict(line.split("=", 1) for line in status.stdout.splitlines())
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, timeout=3, check=False)
    return {"unit": unit, "phase": phase, "started_ns": started_ns, "returned_ns": returned_ns,
            "deadline_ns": deadline_ns, "returncode": child.returncode, "manager": manager,
            "events": [json.loads(line) for line in child.stdout.splitlines()], "stderr": child.stderr}


def _phase(attempt, phase, deadline_ns, earliest_ns):
    _require(attempt["phase"] == phase and attempt["deadline_ns"] == deadline_ns
             and earliest_ns <= attempt["started_ns"] <= attempt["returned_ns"], "F16 phase clock or order changed")
    events = attempt["events"]
    _require(events and events[0]["event"] == "limits", "F16 phase lacks kernel limit readings")
    valid_events = {"limits", "result", "checkpoint"} if phase == "search" else {"limits", "result"}
    _require(all(row["event"] in valid_events for row in events)
             and sum(row["event"] == "limits" for row in events) == 1, "Unexpected F16 process events")
    for row in (r for r in events if r["event"] in {"limits", "result"}):
        _require(row["cgroup"].endswith("/" + attempt["unit"]) and row["memory.max"] == MEMORY_MAX
                 and row["memory.swap.max"] == 0 and row["pids.max"] == row["pids.current"] == 1
                 and row["pids_denied"] == 0 and 0 < row["memory.peak"] <= MEMORY_MAX,
                 "F16 phase did not satisfy the registered kernel limits")
    results = [row for row in events if row["event"] == "result"]
    if attempt["returncode"] == 0:
        _require(len(results) == 1 and results[0] is events[-1]
                 and attempt["started_ns"] <= results[0]["finished_ns"] < deadline_ns
                 and results[0]["finished_ns"] <= attempt["returned_ns"], "F16 phase completion is missing or late")
        return results[0]
    manager = attempt["manager"]
    exited = int(manager.get("ExecMainExitTimestampMonotonic", "0")) * 1000
    _require(phase == "search" and not results and (
        (manager.get("Result") == "signal" and manager.get("ExecMainStatus") == str(int(signal.SIGALRM)))
        or (manager.get("Result") == "timeout" and manager.get("ExecMainStatus") == str(int(signal.SIGKILL)))
    ) and deadline_ns - 5_000_000 <= exited <= deadline_ns + 250_000_000,
        f"F16 {phase} worker failed: {manager}, {attempt['stderr'][-1500:]}")
    return None


def _checkpoints(search, deadline_ns):
    rows = [{key: value for key, value in row.items() if key != "event"}
            for row in search["events"] if row["event"] == "checkpoint"]
    timestamps = [row["published_ns"] for row in rows]
    _require(rows and timestamps == sorted(set(timestamps))
             and search["started_ns"] <= timestamps[0] <= timestamps[-1] < deadline_ns
             and timestamps[-1] <= search["returned_ns"], "No timely F16 checkpoint prefix")
    return rows


def _validate(folder, contract, digest, label, receipt, *, replay=False):
    policy = PublicPolicy(**contract["policy"])
    session_path = folder / "session.json"
    session = read_record(session_path)
    mode = next(mode for mode, method in METHODS.items() if method == contract["method"])
    deadline_ns = session["deadline_ns"]
    search_deadline_ns = session["search_deadline_ns"]
    _require(session["label"] == label and session["mode"] == mode and session["contract"] == contract
             and session["registration_sha256"] == digest
             and deadline_ns - session["start_ns"] == policy.wall_seconds * NANO
             and deadline_ns - search_deadline_ns == policy.replay_reserve_seconds * NANO - SEARCH_TAIL_NS
             and receipt["session_sha256"] == sha256_file(session_path), "F16 session binding changed")
    search, verify = (receipt[name] for name in ("search", "verify"))
    search_result = _phase(search, "search", search_deadline_ns, session["start_ns"])
    verify_result = _phase(verify, "verify", deadline_ns, search["returned_ns"])
    rows = _checkpoints(search, search_deadline_ns)
    if search_result is not None:
        _require(rows[-1]["stage"] == "final" and rows[-1]["published_ns"] <= search_result["finished_ns"],
                 "Successful F16 search lacks a timely final checkpoint")
    index = folder / "checkpoints.json"
    terminal = folder / "terminal.json"
    result = read_record(terminal)
    _require(read_record(index) == {"checkpoints": rows} and result["session_sha256"] == receipt["session_sha256"]
             and sha256_file(index) == result["index_sha256"] and verify_result["artifact_sha256"] == sha256_file(terminal)
             and set(result["summaries"]) == {row["stage"] for row in rows}, "F16 terminal does not bind the search prefix")
    last = result["summaries"][rows[-1]["stage"]]
    _require(search_result is None or search_result["logical_budget_complete"] == last["logical_budget_complete"],
             "F16 logical completion receipt differs from independent replay")
    if replay:
        scene = contract["scene_id"]
        case, _ = load_public_case(PUBLIC_ROOT / f"{scene}.jsonl", scene, mode, policy)
        _require(case.contract() == contract and checked_artifacts(folder, case, rows) == result["summaries"],
                 "F16 terminal differs from the read-only replay")
    complete_ns = receipt["validated_through_ns"]
    _require(verify["returned_ns"] <= complete_ns < deadline_ns, "F16 terminal returned after the shared deadline")
    return {
        "scene_id": contract["scene_id"], "mode": mode, "method": contract["method"],
        "epochs_used": contract["epochs_used"], "epsilon_rad": contract["epsilon_rad"],
        "shape": [len(contract["ids_a"]), len(contract["ids_b"])],
        "search_stop": "hard_watermark" if search_result is None else (
            "logical_budget" if last["logical_budget_complete"] else "reserved_replay_time"),
        "accepted_stage": rows[-1]["stage"], "search_sha256": rows[-1]["sha256"],
        "terminal_sha256": verify_result["artifact_sha256"],
        "elapsed_seconds": (complete_ns - session["start_ns"]) / NANO,
        "search_phase_seconds": (search["returned_ns"] - search["started_ns"]) / NANO,
        "replay_phase_seconds": (verify["returned_ns"] - verify["started_ns"]) / NANO,
        "read_and_bind_seconds": {"search": search_result["read_and_bind_ns"] / NANO if search_result else None,
                                  "verify": verify_result["read_and_bind_ns"] / NANO},
        "verified_stages": result["summaries"], "summary": last,
    }


def _run_case(folder, contract, digest, label, progress):
    start_ns = monotonic_ns()
    policy = PublicPolicy(**contract["policy"])
    deadline_ns = start_ns + policy.wall_seconds * NANO
    search_deadline_ns = deadline_ns - policy.replay_reserve_seconds * NANO + SEARCH_TAIL_NS
    mode = next(mode for mode, method in METHODS.items() if method == contract["method"])
    folder.mkdir(exist_ok=False)
    session = folder / "session.json"
    _publish(session, {"contract": contract, "mode": mode, "label": label, "start_ns": start_ns,
                      "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                      "search_deadline_ns": search_deadline_ns, "deadline_ns": deadline_ns,
                      "registration_sha256": digest})
    progress["search_started"] = True
    progress["search"] = search = _attempt("search", session, search_deadline_ns)
    _phase(search, "search", search_deadline_ns, start_ns)
    _publish(folder / "checkpoints.json", {"checkpoints": _checkpoints(search, search_deadline_ns)})
    progress["verify"] = verify = _attempt("verify", session, deadline_ns)
    receipt = {"search": search, "verify": verify, "session_sha256": sha256_file(session),
               "validated_through_ns": monotonic_ns()}
    _validate(folder, contract, digest, label, receipt)
    receipt["validated_through_ns"] = monotonic_ns()
    result = _validate(folder, contract, digest, label, receipt)
    _publish(folder / "resource_receipt.json", receipt)
    _require(monotonic_ns() < deadline_ns, "F16 public resource receipt reached disk after the deadline")
    return result


def _paired_checks(output, cases, results):
    by_scene = {}
    for label, contract in cases.items():
        scene = contract["scene_id"]
        result = results[label]
        final = read_record(output / label / "search" / f"{result['accepted_stage']}.json")["summary"]
        by_scene.setdefault(scene, {})[result["mode"]] = final
    comparisons = {}
    for scene, modes in by_scene.items():
        first, all_epochs = (modes[mode] for mode in ("first_epoch", "all_epochs"))
        first_graphs, all_graphs = (s["witnessed_edges_by_pose"] for s in (first, all_epochs))
        common = set(first_graphs) & set(all_graphs)
        _require(all(set(map(tuple, all_graphs[key])) <= set(map(tuple, first_graphs[key])) for key in common),
                 "An all-epoch witness is missing from the first-epoch run at the same pose")
        comparisons[scene] = {"first_epoch_interval": first["interval"], "all_epochs_interval": all_epochs["interval"],
                              "common_pose_count": len(common)}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    _require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id) is not None, "Invalid F16 public run ID")
    output = ROOT / "runs" / args.run_id
    registered = ROOT / "reports" / f"{args.run_id}_registration.json"
    expected = _registration(args.run_id)
    if args.mode == "prepare":
        _require(not registered.exists() and not output.exists(), "F16 public run ID already used")
        _publish(registered, {**expected, "registered_at": local_time()})
        print(registered.relative_to(ROOT))
        return
    registration = read_record(registered)
    _require(datetime.fromisoformat(registration.pop("registered_at")).tzinfo is not None
             and canonical_hash(registration) == canonical_hash(expected), "F16 public registration, source or inputs changed")
    digest = sha256_file(registered)
    cases = expected["cases"]
    if args.mode == "run":
        output.mkdir(exist_ok=False)
        results, progress = {}, {}
        try:
            for label, contract in cases.items():
                progress[label] = {}
                result = _run_case(output / label, contract, digest, label, progress[label])
                results[label] = {**result, "resource_receipt_sha256": sha256_file(output / label / "resource_receipt.json")}
                print(f"{label}: {result['summary']['interval']} {result['summary']['state']} "
                      f"{result['search_stop']} {result['elapsed_seconds']:.3f}s", flush=True)
            pairs = _paired_checks(output, cases, results)
            _require(_registration(args.run_id) == expected and sha256_file(registered) == digest,
                     "F16 public registration changed during run")
            _publish(output / "audit.json", {"status": "passed", "recorded_at": local_time(),
                     "registration_sha256": digest, "cases": results, "paired_comparisons": pairs,
                     "dev_association_solver_runs": len(results), "policy": POLICY})
        except Exception as exc:
            _publish(output / "failure.json", {"status": "failed", "reason": str(exc), "progress": progress,
                     "completed_cases": results, "policy": POLICY})
            raise
    else:
        audit = read_record(output / "audit.json")
        _require(audit["status"] == "passed" and audit["registration_sha256"] == digest
                 and set(audit["cases"]) == set(cases) and audit["dev_association_solver_runs"] == len(cases)
                 and audit["policy"] == POLICY, "F16 public audit scope changed")
        results = {}
        for label, contract in cases.items():
            folder = output / label
            path = folder / "resource_receipt.json"
            result = _validate(folder, contract, digest, label, read_record(path), replay=True)
            results[label] = {**result, "resource_receipt_sha256": sha256_file(path)}
        _require(results == audit["cases"] and _paired_checks(output, cases, results) == audit["paired_comparisons"],
                 "F16 public audit disagrees with the independent evidence")
    print(output.relative_to(ROOT) / "audit.json")


if __name__ == "__main__":
    main()
