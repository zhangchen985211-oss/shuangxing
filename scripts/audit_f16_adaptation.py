"""Preregister, run, or replay the artificial-only F16 adaptation comparison."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns, perf_counter
from uuid import uuid4

from f16_resource_worker import _emit, _limits


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "configs/f16_artificial_adaptation_v1.json"
FROZEN_PUBLIC = ROOT / "reports/f16_public_validation_20261119.json"
NANO = 10**9
THREAD_ENV = {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
SCOPE = {"role": "artificial_development_only", "dev_parent_solver_runs": 0, "truth_read": False,
         "calibration_or_test_algorithm_runs": 0, "formal_reference_admitted": False,
         "confirmed_match": False, "tca_policy": "STOP_BEFORE_PILOT32"}
CRITERIA = {
    "pose": "rotated_full: [lower<5,5] -> [5,5] with the same cell evidence and no mapping obstructions",
    "global_upper": "partial_only: keep the same witnessed lower bound of 4, change global upper 5 -> 4",
    "partial_cutoff": "stop after 12 obstruction attempts; preserve a global upper of 5 and the same lower of 4",
    "ambiguity": "ambiguous_full: preserve both full witnesses and competition upper of 5 in every arm",
    "competition": "secondary: for rotated_full measure the competition upper once a full witness exists; do not require a reduction",
    "safety": "exact geometry replay, fixed coverage, equal cell evidence between arms, equal pose evidence with/without joint bound; all candidates only",
    "wall": "launch through verified artifact, both worker exits, durable receipt and digest <60 s; if wall budget is exceeded reject the trial, do not publish an accepted result",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def publish(path, record):
    from dualstar.evaluation.process_supervisor import _publish_terminal

    with TemporaryDirectory(prefix=".f16-adaptation-", dir=path.parent) as temporary:
        directory_fd = os.open(temporary, os.O_RDONLY | os.O_DIRECTORY)
        try:
            _publish_terminal(directory_fd, record)
        finally:
            os.close(directory_fd)
        os.link(Path(temporary) / "terminal.json", path, follow_symlinks=False)
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)


def plan(run_id):
    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.f16_adaptation_contract import ARMS, CASE_NAMES, POLICY, comparison_contract, load_comparison
    from dualstar.f16_search_contract import SOURCE_PATHS
    from dualstar.utils import sha256_file

    cases = load_comparison(read_record(FIXTURE))
    trials = [comparison_contract(cases[name], arm) for name in CASE_NAMES for arm in ARMS]
    trials.append(comparison_contract(cases["partial_only"], "joint_bound", cutoff=True))
    pkg = ROOT / "dualstar_assoc/dualstar"
    files = (FIXTURE, FROZEN_PUBLIC, Path(__file__).resolve(), ROOT / "scripts/f16_resource_worker.py",
             ROOT / "dualstar_assoc/tests/test_f16_adaptation.py",
             *(pkg / name for name in (*SOURCE_PATHS, "__init__.py", "geometry/essential.py", "geometry/__init__.py",
                "baselines/__init__.py", "evaluation/__init__.py", "evaluation/process_supervisor.py",
                "f16_adaptation_contract.py", "baselines/f16_adaptation.py", "evaluation/f16_adaptation_replay.py")))
    return {"run_id": run_id, "policy": SCOPE, "criteria": CRITERIA, "budgets": POLICY, "trials": trials,
            "resources": {"cgroup": "v2 per worker; two nonoverlapping workers", "swap_max_bytes": 0,
                          "threads_env": THREAD_ENV, "controller_in_worker_cgroup": False,
                          "clock": "single CLOCK_MONOTONIC deadline per arm, final 12s reserved for replay"},
            "files": {str(path.relative_to(ROOT)): sha256_file(path) for path in files}}


def label(contract):
    return "--".join((contract["input"]["case"], contract["arm"])) + ("-cutoff" if contract["cutoff"] else "")


def worker(phase, session_path, deadline_ns):
    remaining = deadline_ns - monotonic_ns()
    if remaining <= 0:
        raise TimeoutError("F16 adaptation worker started too late")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining / NANO)

    from dualstar.f16_adaptation_contract import POLICY, comparison_contract, load_comparison

    memory = POLICY["memory_bytes"]
    _emit("limits", **_limits(memory))
    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.utils import canonical_hash, sha256_file

    started_ns = monotonic_ns()
    session = read_record(session_path)
    expected_deadline = session["search_deadline_ns" if phase == "search" else "deadline_ns"]
    require(deadline_ns == expected_deadline and session["boot_id"] == boot_id(), "F16 session deadline or boot changed")
    trial = session["trial"]
    case = load_comparison(read_record(FIXTURE))[trial["input"]["case"]]
    arm, cutoff = trial["arm"], trial["cutoff"]
    require(canonical_hash(trial) == canonical_hash(comparison_contract(case, arm, cutoff=cutoff)),
            "F16 fixture or contract differs from its registration")
    if phase == "search":
        from dualstar.baselines.f16_adaptation import propose_adaptation

        artifact = session_path.parent / "search.json"
        publish(artifact, propose_adaptation(case, arm, cutoff=cutoff))
    else:
        from dualstar.evaluation.f16_adaptation_replay import replay_adaptation

        evidence_path = session_path.parent / "search.json"
        summary = replay_adaptation(case, read_record(evidence_path), arm, cutoff=cutoff)
        artifact = session_path.parent / "terminal.json"
        publish(artifact, {"session_sha256": sha256_file(session_path),
                           "search_sha256": sha256_file(evidence_path), "summary": summary})
    result = {"artifact_sha256": sha256_file(artifact), "duration_ns": monotonic_ns() - started_ns,
              **_limits(memory)}
    _emit("result", **result, finished_ns=monotonic_ns())


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def attempt(phase, session_path, deadline_ns, policy):
    unit = f"f16-adaptation-{uuid4().hex}.service"
    env = {**THREAD_ENV, "PYTHONPATH": str(ROOT / "dualstar_assoc"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    started_ns = monotonic_ns()
    remaining = deadline_ns - started_ns
    require(remaining > 0, "F16 adaptation reached its deadline before launch")
    command = ["systemd-run", "--user", "--wait", "--pipe", "--quiet", f"--unit={unit}",
               f"--working-directory={ROOT}", "--property=Type=exec", "--property=KillMode=control-group",
               "--property=KillSignal=SIGKILL", f"--property=MemoryMax={policy['memory_bytes']}",
               "--property=MemorySwapMax=0", f"--property=TasksMax={policy['tasks_max']}", "--property=OOMPolicy=kill",
               f"--property=RuntimeMaxSec={max(1, remaining // 1000)}us",
               *(f"--setenv={key}={value}" for key, value in env.items()),
               sys.executable, str(Path(__file__).resolve()), "search" if phase == "search" else "replay",
               "--session", str(session_path),
               "--deadline-ns", str(deadline_ns)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=remaining / NANO + 1)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=3, check=False)
        raise
    returned_ns = monotonic_ns()
    if completed.returncode:
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, timeout=3, check=False)
    return {"phase": phase, "unit": unit, "started_ns": started_ns, "returned_ns": returned_ns,
            "deadline_ns": deadline_ns, "returncode": completed.returncode, "stderr": completed.stderr,
            "events": [json.loads(line) for line in completed.stdout.splitlines()]}


def phase_result(attempt_record, phase, deadline, earliest, policy):
    require(attempt_record["returncode"] == 0,
            f"F16 {phase} worker failed: {attempt_record['stderr'][-2000:]}")
    events = attempt_record["events"]
    require([row["event"] for row in events] == ["limits", "result"], "F16 missing kernel or completion receipt")
    result = events[-1]
    require(attempt_record["phase"] == phase and attempt_record["deadline_ns"] == deadline
            and earliest <= attempt_record["started_ns"] <= result["finished_ns"]
            <= attempt_record["returned_ns"] < deadline
            and 0 < result["duration_ns"] <= result["finished_ns"] - attempt_record["started_ns"],
            "F16 adaptation worker clock or deadline invalid")
    for row in events:
        require(row["cgroup"].endswith("/" + attempt_record["unit"])
                and row["memory.max"] == policy["memory_bytes"] and row["memory.swap.max"] == 0
                and row["pids.current"] == row["pids.max"] == policy["tasks_max"]
                and row["pids_denied"] == 0 and 0 < row["memory.peak"] <= policy["memory_bytes"],
                "F16 adaptation did not satisfy the registered kernel limits")
    return result


def verify_receipt(folder, trial, reg_sha, receipt, policy):
    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.utils import sha256_file

    session_path = folder / "session.json"
    session = read_record(session_path)
    started, deadline = session["started_ns"], session["deadline_ns"]
    digest = sha256_file(session_path)
    require(session["trial"] == trial and session["registration_sha256"] == reg_sha
            and receipt["session_sha256"] == digest
            and deadline - started == policy["wall_seconds"] * NANO
            and deadline - session["search_deadline_ns"] == policy["replay_reserve_seconds"] * NANO,
            "F16 adaptation session budget or registration changed")
    proposals = phase_result(receipt["search"], "search", session["search_deadline_ns"], started, policy)
    checked = phase_result(receipt["verify"], "verify", deadline, receipt["search"]["returned_ns"], policy)
    require(receipt["verify"]["unit"] != receipt["search"]["unit"], "F16 replay must use a separate worker")
    terminal = read_record(folder / "terminal.json")
    require(checked["artifact_sha256"] == sha256_file(folder / "terminal.json")
            and proposals["artifact_sha256"] == sha256_file(folder / "search.json") == terminal["search_sha256"]
            and terminal["session_sha256"] == digest, "F16 adaptation artifact hash changed")
    return {"summary": terminal["summary"], "search_sha256": terminal["search_sha256"],
            "terminal_sha256": checked["artifact_sha256"],
            "search_seconds": proposals["duration_ns"] / NANO, "replay_seconds": checked["duration_ns"] / NANO,
            "peak_cgroup_bytes": max(proposals["memory.peak"], checked["memory.peak"])}


def run_trial(folder, trial, reg_sha, policy, progress):
    from dualstar.utils import sha256_file

    started = monotonic_ns()
    deadline = started + policy["wall_seconds"] * NANO
    search_deadline = deadline - policy["replay_reserve_seconds"] * NANO
    folder.mkdir(exist_ok=False)
    session = folder / "session.json"
    publish(session, {"trial": trial, "registration_sha256": reg_sha, "boot_id": boot_id(), "started_ns": started,
                      "deadline_ns": deadline, "search_deadline_ns": search_deadline})
    progress["search"] = search = attempt("search", session, search_deadline, policy)
    phase_result(search, "search", search_deadline, started, policy)
    progress["verify"] = verify = attempt("verify", session, deadline, policy)
    receipt = {"session_sha256": sha256_file(session), "search": search, "verify": verify}
    result = verify_receipt(folder, trial, reg_sha, receipt, policy)
    receipt_path = folder / "resource_receipt.json"
    publish(receipt_path, receipt)
    digest = sha256_file(receipt_path)
    finish = monotonic_ns()
    require(finish < deadline, "F16 adaptation receipt not completed by trial deadline")
    return {**result, "receipt_sha256": digest, "validated_through_ns": finish,
            "end_to_end_seconds": (finish - started) / NANO}


def read_trial(folder, trial, reg_sha, policy, claimed):
    from dualstar.evaluation.f16_adaptation_replay import replay_adaptation
    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.f16_adaptation_contract import load_comparison
    from dualstar.utils import sha256_file

    receipt_path = folder / "resource_receipt.json"
    receipt = read_record(receipt_path)
    result = verify_receipt(folder, trial, reg_sha, receipt, policy)
    session = read_record(folder / "session.json")
    finish = claimed["validated_through_ns"]
    require(receipt["verify"]["returned_ns"] <= finish < session["deadline_ns"], "F16 trial receipt time is invalid")
    result.update(receipt_sha256=sha256_file(receipt_path), validated_through_ns=finish,
                  end_to_end_seconds=(finish - session["started_ns"]) / NANO)
    case = load_comparison(read_record(FIXTURE))[trial["input"]["case"]]
    replay = replay_adaptation(case, read_record(folder / "search.json"), trial["arm"], cutoff=trial["cutoff"])
    require(result == claimed and result["summary"] == replay, "Published F16 trial disagrees with independent replay")
    return result


def compare(output, results):
    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.f16_adaptation_contract import ARMS, CASE_NAMES, POLICY

    def summary(name):
        return results[name]["summary"]

    comparisons = {}
    for case in CASE_NAMES:
        names = [case + "--" + arm for arm in ARMS]
        evidence = [read_record(output / name / "search.json") for name in names]
        require(all(row["coverage"] == evidence[0]["coverage"] and row["cells"] == evidence[0]["cells"]
                    for row in evidence), "F16 adaptation arms changed the cell coverage or cell evidence")
        require(evidence[0]["poses"][:-4] == evidence[1]["poses"][:-4]
                and evidence[1]["poses"] == evidence[2]["poses"], "F16 adaptation arms did not hold shared poses fixed")
        a, b, c = (summary(name) for name in names)
        require(a["interval"][1] == b["interval"][1] and c["interval"][0] == b["interval"][0]
                and c["interval"][1] <= b["interval"][1] and c["mapping"] == b["mapping"],
                "F16 independent comparison changed a held-fixed bound or witness")
        if b["competition"]:
            require(c["competition"]["upper"] <= b["competition"]["upper"], "F16 joint bound increased the competition upper")
        comparisons[case] = {"intervals": {arm: s["interval"] for arm, s in zip(ARMS, (a, b, c), strict=True)},
                             "competition_uppers": {arm: s["competition"]["upper"] if s["competition"] else None
                                                    for arm, s in zip(ARMS, (a, b, c), strict=True)}}
    cut_name = "partial_only--joint_bound-cutoff"
    cutoff, full = (read_record(output / name / "search.json") for name in (cut_name, "partial_only--joint_bound"))
    require(all(cutoff[key] == full[key] for key in ("coverage", "poses", "cells"))
            and cutoff["obstructions"] == full["obstructions"][:POLICY["cutoff_prefix"]],
            "F16 cutoff is not a prefix of the registered logical work")
    cut = summary(cut_name)
    require(not cut["full_mapping_scan_complete"] and cut["obstruction_attempts"] == POLICY["cutoff_prefix"],
            "F16 cutoff did not exercise unvisited mapping hypotheses")
    comparisons["partial_only"]["cutoff"] = cut["interval"]
    rot = comparisons["rotated_full"]["intervals"]
    partial = comparisons["partial_only"]["intervals"]
    gates = {"pose": rot["centers"][0] < 5 and rot["proposals"] == [5, 5],
             "global_upper": partial["proposals"] == [4, 5] and partial["joint_bound"] == [4, 4],
             "partial_cutoff": cut["interval"] == [4, 5],
             "ambiguity": all(summary("ambiguous_full--" + arm)["identity"] == "ambiguous"
                              and summary("ambiguous_full--" + arm)["competition"]["upper"] == 5 for arm in ARMS)}
    return comparisons, gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify", "search", "replay"))
    parser.add_argument("--run-id")
    parser.add_argument("--session", type=Path)
    parser.add_argument("--deadline-ns", type=int)
    args = parser.parse_args()
    if args.mode in ("search", "replay"):
        if args.session is None or args.deadline_ns is None or args.run_id is not None:
            parser.error("worker requires --session and --deadline-ns only")
        worker("search" if args.mode == "search" else "verify", args.session, args.deadline_ns)
        return
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id or "") or args.session is not None or args.deadline_ns is not None:
        parser.error("use --run-id for the comparison")

    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.utils import local_time, sha256_file

    registration_path = ROOT / "reports" / f"{args.run_id}_registration.json"
    output = ROOT / "runs" / args.run_id
    expected = plan(args.run_id)
    if args.mode == "prepare":
        require(not output.exists(), "F16 adaptation output already exists")
        publish(registration_path, {**expected, "registered_at": local_time()})
        print(registration_path.relative_to(ROOT))
        return
    registered = read_record(registration_path)
    require(datetime.fromisoformat(registered.pop("registered_at")).tzinfo is not None and registered == expected,
            "F16 adaptation source, registration or fixture changed; use a new run ID")
    reg_sha = sha256_file(registration_path)
    policy = expected["budgets"]
    if args.mode == "run":
        output.mkdir(exist_ok=False)
        results, progress, name = {}, {}, None
        try:
            for trial in expected["trials"]:
                name = label(trial)
                progress[name] = {}
                result = run_trial(output / name, trial, reg_sha, policy, progress[name])
                results[name] = result
                print(f"{name}: {result['summary']['interval']} {result['summary']['identity']} "
                      f"{result['end_to_end_seconds']:.3f}s", flush=True)
            comparisons, gates = compare(output, results)
            require(plan(args.run_id) == expected and sha256_file(registration_path) == reg_sha,
                    "F16 adaptation registration changed during the batch")
            publish(output / "audit.json", {"status": "passed_artificial_only" if all(gates.values()) else "completed_gates_not_met",
                    "recorded_at": local_time(), "registration_sha256": reg_sha, "trials": results,
                    "comparisons": comparisons, "gates": gates, "policy": SCOPE})
        except (Exception, KeyboardInterrupt) as exc:
            publish(output / "failure.json", {"status": "failed_or_interrupted", "trial": name,
                    "reason": str(exc), "completed_trials": results, "progress": progress, "policy": SCOPE})
            raise
    else:
        started = perf_counter()
        audit = read_record(output / "audit.json")
        require(audit["policy"] == SCOPE and audit["registration_sha256"] == reg_sha
                and set(audit["trials"]) == {label(trial) for trial in expected["trials"]}, "F16 adaptation audit scope changed")
        results = {name: read_trial(output / name, trial, reg_sha, policy, audit["trials"][name])
                   for trial in expected["trials"] for name in (label(trial),)}
        comparisons, gates = compare(output, results)
        require(comparisons == audit["comparisons"] and gates == audit["gates"]
                and audit["status"] == ("passed_artificial_only" if all(gates.values()) else "completed_gates_not_met"),
                "F16 adaptation comparisons differ on replay")
        print(f"Replayed {len(results)} artificial trials in {perf_counter() - started:.3f}s")
    print(output.relative_to(ROOT) / "audit.json")


if __name__ == "__main__":
    main()
