"""Register, run and independently replay a fixed v3 F16 development comparison."""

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

from audit_f16_public import MEMORY_MAX, NANO, PUBLIC_ROOT, ROOT, SEARCH_TAIL_NS, THREAD_ENV
from audit_f16_public import POLICY, _checkpoints, _phase, _publish, _require
from f16_resource_worker import _emit, _limits

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_public_adaptation_replay import replay_adapted_artifact
from dualstar.f16_public_adaptation_contract import adaptation_contract
from dualstar.f16_public_contract import PublicPolicy, load_public_case
from dualstar.utils import canonical_hash, local_time, sha256_file


PRIOR = "20261119_f16_public_v1"
SCENES = {"061f0a8a68cf59d3": (5, 2), "3f07a7f2ce955a86": (7, 2), "6a5cd909e1b1bc3f": (6, 3)}
STAGES = ("initial", "anchors", "poses", "cells", "final")
RESOURCES = {"cgroup": "v2", "wall_seconds": 60, "memory_max_bytes": MEMORY_MAX,
             "swap_max_bytes": 0, "tasks_max": 1, "replay_reserve_seconds": 12,
             "search_tail_ns": SEARCH_TAIL_NS, "file_isolation": "public allowlist; no filesystem namespace",
             "clock": "shared launch-to-receipt monotonic deadline; later read-only replay excluded"}


def _case(scene, base):
    return load_public_case(PUBLIC_ROOT / f"{scene}.jsonl", scene, "all_epochs", PublicPolicy(**base["policy"]))


def plan(run_id):
    registered = ROOT / "reports" / f"{PRIOR}_registration.json"
    prior_report_path = ROOT / "reports/f16_public_validation_20261119.json"
    prior_audit_path = ROOT / "runs" / PRIOR / "audit.json"
    prior_report, prior_audit, prior = map(read_record, (prior_report_path, prior_audit_path, registered))
    _require(prior_audit["status"] == "passed" and prior_audit["registration_sha256"] == sha256_file(registered)
             and prior_report["audit_sha256"] == sha256_file(prior_audit_path), "Frozen F16 v1 controls changed")
    _require(all(sha256_file(ROOT / path) == sha for path, sha in prior["files"].items()),
             "An F16 v1 frozen dependency changed")
    files = [*(ROOT / path for path in prior["files"]), registered, prior_report_path, prior_audit_path,
             Path(__file__).resolve(), ROOT / "dualstar_assoc/tests/test_f16_public_adaptation.py",
             ROOT / "configs/f16_artificial_adaptation_v1.json"]
    pkg = ROOT / "dualstar_assoc/dualstar"
    files.extend(pkg / path for path in (
        "f16_public_adaptation_contract.py", "evaluation/f16_public_adaptation_replay.py",
        "verify/f16_public_adaptation_session.py", "baselines/f16_adaptation.py", "f16_adaptation_contract.py",
        "evaluation/f16_adaptation_replay.py", "geometry/essential.py",
    ))
    cases, inputs, controls = {}, {}, {}
    for scene, (n, k) in SCENES.items():
        label = f"{scene}_all_epochs"
        baseline = prior_audit["cases"][label]
        path = ROOT / "runs" / PRIOR / label / "search/final.json"
        _require(baseline["search_stop"] == "logical_budget" and baseline["accepted_stage"] == "final"
                 and sha256_file(path) == baseline["search_sha256"], "F16 v1 control artifact changed")
        base = prior["cases"][label]
        case, _ = _case(scene, base)
        _require(case.contract() == base and case.shape == (n, n) and len(case.epochs) == k
                 and case.policy == PublicPolicy(3, 24, 14, 16, 60, 12),
                 "F16 adaptation public reader differs from its same-scene control")
        files.append(path)
        inputs[str((PUBLIC_ROOT / f"{scene}.jsonl").relative_to(ROOT))] = case.input_sha256
        cases[scene] = adaptation_contract(case)
        controls[scene] = str(path.relative_to(ROOT))
    return {"run_id": run_id, "cases": cases, "inputs": inputs, "controls": controls,
            "files": {str(path.relative_to(ROOT)): sha256_file(path) for path in files},
            "resources": RESOURCES, "policy": POLICY,
            "acceptance": "replayed conservative evidence, fixed same-scene control and unchanged cells, no improvement or accuracy target"}


def checked_artifacts(folder, case, rows):
    summaries, previous = {}, None
    for row in rows:
        stage = row["stage"]
        _require(stage in STAGES and stage not in summaries, "Unexpected F16 adaptation checkpoint stage")
        path = folder / "search" / f"{stage}.json"
        _require(sha256_file(path) == row["sha256"], "F16 adaptation checkpoint digest changed")
        artifact = read_record(path)
        evidence = artifact["evidence"]
        summary = replay_adapted_artifact(case, artifact)
        _require(previous is None or (all(evidence[k][:len(previous[k])] == previous[k]
                                          for k in ("poses", "cells", "obstructions"))
                                      and (not previous["fit_attempts"]
                                           or evidence["fit_attempts"] == previous["fit_attempts"])),
                 "F16 adaptation checkpoint rewrites verified search evidence")
        _require((stage != "initial" or not summary["pose_count"])
                 and (stage != "anchors" or summary["pose_count"] == 2)
                 and (stage not in {"initial", "anchors", "poses"} or not summary["cell_count"])
                 and (stage == "final" or not summary["obstruction_attempts"]), "Invalid F16 adaptation checkpoint stage contents")
        if stage in {"cells", "final"}:
            predecessor = "poses" if stage == "cells" else "cells"
            fixed = ("poses", "fit_attempts") if stage == "cells" else ("poses", "cells", "fit_attempts")
            _require(previous is not None and predecessor in summaries
                     and all(previous[k] == evidence[k] for k in fixed),
                     "F16 adaptation checkpoint changed the held-fixed pose or cell evidence")
        summaries[stage] = summary
        previous = evidence
    _require(bool(summaries) and "initial" in summaries
             and tuple(summaries) == tuple(k for k in STAGES if k in summaries), "Invalid F16 adaptation checkpoint sequence")
    return summaries


def worker(phase, session_path, deadline):
    remaining = deadline - monotonic_ns()
    _require(remaining > 0, "F16 adaptation phase started after its deadline")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining / NANO)
    _emit("limits", **_limits(MEMORY_MAX))
    session = read_record(session_path)
    contract = session["contract"]
    scene = contract["base"]["scene_id"]
    _require(scene in SCENES and session["boot_id"] == _boot_id()
             and session["search_deadline_ns" if phase == "search" else "deadline_ns"] == deadline,
             "F16 adaptation worker allowlist, clock or deadline changed")
    started = monotonic_ns()
    case, batch = _case(scene, contract["base"])
    read_ns = monotonic_ns() - started
    _require(canonical_hash(adaptation_contract(case)) == canonical_hash(contract), "F16 adaptation worker read a different input")
    folder = session_path.parent
    started = monotonic_ns()
    if phase == "search":
        from dualstar.verify.f16_public_adaptation_session import run_adapted_session

        result = run_adapted_session(folder / "search", case, batch, deadline, deadline - SEARCH_TAIL_NS,
                                     lambda **row: _emit("checkpoint", **row))
    else:
        index = folder / "checkpoints.json"
        summaries = checked_artifacts(folder, case, read_record(index)["checkpoints"])
        terminal = folder / "terminal.json"
        _publish(terminal, {"session_sha256": sha256_file(session_path), "index_sha256": sha256_file(index), "summaries": summaries})
        result = {"artifact_sha256": sha256_file(terminal)}
    _emit("result", **result, read_and_bind_ns=read_ns, phase_work_ns=monotonic_ns() - started,
          **_limits(MEMORY_MAX), finished_ns=monotonic_ns())


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _attempt(phase, path, deadline):
    unit = f"f16-public-adaptation-{uuid4().hex}.service"
    env = {**THREAD_ENV, "PYTHONPATH": str(ROOT / "dualstar_assoc"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    started = monotonic_ns()
    remaining = deadline - started
    _require(remaining > 0, "F16 adaptation phase exhausted its wall budget before launch")
    cmd = ["systemd-run", "--user", "--wait", "--pipe", f"--unit={unit}", f"--working-directory={ROOT}",
           "--property=Type=exec", "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
           f"--property=MemoryMax={MEMORY_MAX}", "--property=MemorySwapMax=0", "--property=TasksMax=1",
           "--property=OOMPolicy=kill", f"--property=RuntimeMaxSec={max(1, remaining // 1000)}us",
           *(f"--setenv={k}={v}" for k, v in env.items()), sys.executable, str(Path(__file__).resolve()),
           phase, "--session", str(path), "--deadline-ns", str(deadline)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=remaining / NANO + 1)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=3, check=False)
        raise
    returned = monotonic_ns()
    manager = {}
    if proc.returncode:
        status = subprocess.run(["systemctl", "--user", "show", unit, "-p", "Result", "-p", "ExecMainCode",
                                 "-p", "ExecMainStatus", "-p", "ExecMainExitTimestampMonotonic"],
                                capture_output=True, text=True, timeout=3, check=True)
        manager = dict(line.split("=", 1) for line in status.stdout.splitlines())
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, timeout=3, check=False)
    return {"unit": unit, "phase": phase, "started_ns": started, "returned_ns": returned, "deadline_ns": deadline,
            "returncode": proc.returncode, "manager": manager, "events": [json.loads(line) for line in proc.stdout.splitlines()],
            "stderr": proc.stderr}


def validate(folder, contract, reg_hash, receipt, *, replay=False):
    path, index, terminal = (folder / k for k in ("session.json", "checkpoints.json", "terminal.json"))
    session, report = read_record(path), read_record(terminal)
    started, deadline, search_deadline = (session[k] for k in ("start_ns", "deadline_ns", "search_deadline_ns"))
    _require(session["contract"] == contract and session["registration_sha256"] == reg_hash
             and deadline == started + RESOURCES["wall_seconds"] * NANO
             and search_deadline == deadline - RESOURCES["replay_reserve_seconds"] * NANO + SEARCH_TAIL_NS
             and receipt["session_sha256"] == report["session_sha256"] == sha256_file(path),
             "F16 adaptation resource receipt or input binding changed")
    search, verify = receipt["search"], receipt["verify"]
    proposed = _phase(search, "search", search_deadline, started)
    checked = _phase(verify, "verify", deadline, search["returned_ns"])
    rows = _checkpoints(search, search_deadline)
    last, summaries = rows[-1], report["summaries"]
    summary = summaries[last["stage"]]
    _require(search["unit"] != verify["unit"] and read_record(index) == {"checkpoints": rows}
             and report["index_sha256"] == sha256_file(index) and checked["artifact_sha256"] == sha256_file(terminal)
             and set(summaries) == {r["stage"] for r in rows}
             and (proposed is None or (last["stage"] == "final" and last["published_ns"] <= proposed["finished_ns"]
                                      and proposed["logical_budget_complete"] == summary["logical_budget_complete"])),
             "F16 adaptation resource receipt disagrees with timely verified evidence")
    if replay:
        case, _ = _case(contract["base"]["scene_id"], contract["base"])
        _require(checked_artifacts(folder, case, rows) == summaries, "F16 adaptation read-only replay disagrees")
    finished = receipt["validated_through_ns"]
    _require(verify["returned_ns"] <= finished < deadline, "F16 adaptation validated after shared deadline")
    return {"summary": summary, "before_obstruction": summaries.get("cells"), "accepted_stage": last["stage"],
            "stop": "hard_watermark" if proposed is None else "logical_budget" if summary["logical_budget_complete"] else "reserved_replay_time",
            "search_sha256": last["sha256"], "terminal_sha256": checked["artifact_sha256"],
            "elapsed_seconds": (finished - started) / NANO, "search_seconds": (search["returned_ns"] - search["started_ns"]) / NANO,
            "replay_seconds": (verify["returned_ns"] - verify["started_ns"]) / NANO,
            "search_timings_ns": proposed["timings_ns"] if proposed else None}


def run_case(folder, contract, digest, progress):
    started = monotonic_ns()
    deadline = started + RESOURCES["wall_seconds"] * NANO
    search_deadline = deadline - RESOURCES["replay_reserve_seconds"] * NANO + SEARCH_TAIL_NS
    folder.mkdir(exist_ok=False)
    path = folder / "session.json"
    _publish(path, {"start_ns": started, "deadline_ns": deadline, "search_deadline_ns": search_deadline,
                    "registration_sha256": digest, "contract": contract, "boot_id": _boot_id()})
    progress["search_started"] = True
    progress["search"] = search = _attempt("search", path, search_deadline)
    _phase(search, "search", search_deadline, started)
    _publish(folder / "checkpoints.json", {"checkpoints": _checkpoints(search, search_deadline)})
    progress["verify"] = verify = _attempt("verify", path, deadline)
    receipt = {"session_sha256": sha256_file(path), "search": search, "verify": verify,
               "validated_through_ns": monotonic_ns()}
    validate(folder, contract, digest, receipt)
    receipt["validated_through_ns"] = monotonic_ns()
    result = validate(folder, contract, digest, receipt)
    resource = folder / "resource_receipt.json"
    _publish(resource, receipt)
    result["receipt_sha256"] = sha256_file(resource)
    _require(monotonic_ns() < deadline, "F16 adaptation durable resource receipt missed shared deadline")
    return result


def compare(output, expected, results):
    comparisons = {}
    for scene, result in results.items():
        control = read_record(ROOT / expected["controls"][scene])
        adapted = read_record(output / scene / "search" / f"{result['accepted_stage']}.json")
        old, new = control["evidence"], adapted["evidence"]
        common = min(len(new["poses"]), 10)
        _require(old["coverage"] == new["coverage"] and old["poses"][:common] == new["poses"][:common]
                 and old["cells"][:len(new["cells"])] == new["cells"],
                 "F16 public adaptation unexpectedly changed a held-fixed pose, partition or cell")
        before = result["before_obstruction"]
        summary = result["summary"]
        _require(before is None or (before["interval"][0] == summary["interval"][0]
                                    and before["interval"][1] >= summary["interval"][1]),
                 "F16 adaptation obstruction changed a lower bound or loosened the upper bound")
        comparisons[scene] = {"centers_interval": control["summary"]["interval"],
                              "fit_interval": before["interval"] if before is not None else None,
                              "final_interval": summary["interval"],
                              "fit_competition": before["competition"] if before is not None else None,
                              "final_competition": summary["competition"],
                              "unchanged_pose_count": common, "unchanged_cell_count": len(new["cells"]),
                              "logical_budget_complete": summary["logical_budget_complete"]}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "check", "search", "verify"))
    parser.add_argument("--run-id")
    parser.add_argument("--session", type=Path)
    parser.add_argument("--deadline-ns", type=int)
    args = parser.parse_args()
    if args.phase in ("search", "verify"):
        worker(args.phase, args.session, args.deadline_ns)
        return
    _require(args.run_id is not None and re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id), "Invalid run ID")
    output = ROOT / "runs" / args.run_id
    reg = ROOT / "reports" / f"{args.run_id}_registration.json"
    expected = plan(args.run_id)
    if args.phase == "prepare":
        _require(not output.exists() and not reg.exists(), "F16 adaptation run ID already used")
        _publish(reg, {**expected, "registered_at": local_time()})
        print(reg.relative_to(ROOT))
        return
    registration = read_record(reg)
    _require(datetime.fromisoformat(registration.pop("registered_at")).tzinfo is not None
             and canonical_hash(registration) == canonical_hash(expected), "F16 adaptation registration, inputs or source changed")
    digest = sha256_file(reg)
    results = {}
    if args.phase == "run":
        output.mkdir(exist_ok=False)
        progress = {}
        try:
            for scene, contract in expected["cases"].items():
                progress[scene] = {}
                result = run_case(output / scene, contract, digest, progress[scene])
                results[scene] = result
                print(f"{scene}: {result['summary']['interval']} {result['stop']} {result['elapsed_seconds']:.3f}s", flush=True)
            comparisons = compare(output, expected, results)
            _require(plan(args.run_id) == expected and sha256_file(reg) == digest, "F16 adaptation freeze changed during run")
            _publish(output / "audit.json", {"status": "passed", "recorded_at": local_time(), "registration_sha256": digest,
                     "results": results, "comparisons": comparisons, "dev_association_solver_runs": len(results), "policy": POLICY})
        except (Exception, KeyboardInterrupt) as exc:
            _publish(output / "failure.json", {"status": "failed", "reason": str(exc), "progress": progress, "completed_cases": results})
            raise
    else:
        audit = read_record(output / "audit.json")
        _require(audit["status"] == "passed" and audit["registration_sha256"] == digest and audit["policy"] == POLICY
                 and audit["dev_association_solver_runs"] == len(expected["cases"]), "F16 adaptation audit scope changed")
        for scene, contract in expected["cases"].items():
            folder = output / scene
            receipt = folder / "resource_receipt.json"
            results[scene] = {**validate(folder, contract, digest, read_record(receipt), replay=True),
                              "receipt_sha256": sha256_file(receipt)}
        _require(audit["results"] == results and compare(output, expected, results) == audit["comparisons"],
                 "F16 adaptation audit changed since its independent replay")
    print(output.relative_to(ROOT) / "audit.json")


if __name__ == "__main__":
    main()
