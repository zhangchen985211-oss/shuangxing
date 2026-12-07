"""Register, isolate and independently verify the new 3x5 partial boundary."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from f16_partial_boundary_contract_20261122 import FIXTURE, METHOD, ROOT, load_partial_trials
from f16_partial_boundary_worker_20261122 import NANO, RESERVE_SECONDS, WALL_SECONDS, replay_committed_draft, require


RUN_ID = "20261122_f16_partial_boundary_v2"
REGISTRATION = ROOT / "reports" / f"{RUN_ID}_registration.json"
OUTPUT = ROOT / "runs" / RUN_ID
WORKER = "reports/f16_partial_boundary_worker_20261122.py"
PACKAGE = "dualstar_assoc/dualstar"
WORKER_FILES = (
    FIXTURE, WORKER,
    "reports/f16_partial_boundary_contract_20261122.py",
    "reports/f16_bound_matching_n5_20261122.py",
    "reports/f16_bound_search_n5_contract_20261122.py",
    "reports/f16_bound_search_n5_replay_20261122.py",
    "reports/f16_bound_search_n5_producer_20261122.py",
    "reports/f16_bound_search_contract_20261121.py",
    "reports/f16_bound_search_replay_20261121.py",
    "reports/f16_bound_search_20261121.py",
)
THREAD_ENV = {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
EXPECTED = {
    "partial_shifted_full_cover": ([3, 3], "not_applicable", "bounds_closed"),
    "partial_shifted_cutoff": ([0, 3], "not_applicable", "probe_budget"),
}


def _registration(trials):
    require(set(trials) == set(EXPECTED), "Partial trial list differs from registered expectations")
    full, cutoff = (trials[name] for name in EXPECTED)
    require(full.case.shape == cutoff.case.shape == (3, 5)
            and len(full.case.epochs) == len(cutoff.case.epochs) == 2
            and full.contract()["input_sha256"] == cutoff.contract()["input_sha256"]
            and (full.probes, cutoff.probes) == (8, 2)
            and all(trial.rotations == trial.sphere_splits == trial.rotation_depth == 0 for trial in trials.values()),
            "Partial pair differs from the registered identical-input root-budget control")
    files = set(WORKER_FILES) | {
        "scripts/audit_f16_partial_boundary_20261122.py",
        "reports/test_f16_partial_boundary_20261122.py",
        "reports/run_f16_partial_boundary_20261122_screen.sh",
        "技术实施方案_从零实现_完整版_20261117.md",
    }
    files.update(str(path.relative_to(ROOT)) for path in (ROOT / PACKAGE).rglob("*.py"))
    return {
        "run_id": RUN_ID,
        "method": METHOD,
        "schema": "f16-partial-boundary-registration-v2",
        "supersedes_run": "20261122_f16_partial_boundary_v1 (verifier import failure; unchanged fixture and expectations)",
        "scope": "new shifted integer 3x5 family; partial matching interval and cutoff only",
        "files": {path: sha256_file(ROOT / path) for path in sorted(files)},
        "contracts": {name: trial.contract() for name, trial in trials.items()},
        "expectations": {name: list(expected) for name, expected in EXPECTED.items()},
        "resources_per_case": {
            "wall_seconds": WALL_SECONDS,
            "replay_and_publish_reserve_seconds": RESERVE_SECONDS,
            "memory_max_bytes": 2**31,
            "memory_swap_max_bytes": 0,
            "tasks_max": 8,
            "thread_environment": THREAD_ENV,
            "file_isolation": "bwrap read-only package, enumerated reports and artificial fixture; writable case output",
            "network": "unshared",
            "verifier": "second process under the same deadline and cgroup",
        },
        "policy": {
            "truth_read": False,
            "formal_reference_admitted": False,
            "production_source_modified": False,
            "pilot32_eligible": False,
            "full_mapping_competition": "not_applicable_for_3x5",
        },
        "gates": ["original intervals, identity and stop reason", "cutoff is unchanged prefix of full evidence",
                  "eight roots retained in both arms; unchecked roots keep upper 3"],
    }


def _check_registration(trials):
    record = read_record(REGISTRATION)
    require(bool(record.pop("registered_at", None)), "Partial registration has no timestamp")
    require(canonical_hash(record) == canonical_hash(_registration(trials)),
            "Partial registration or source hashes changed")


def _case_command(name, output, started_ns, deadline_ns):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Partial run requires bwrap")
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
    return ["systemd-run", "--user", "--wait", "--pipe", "--collect",
            f"--unit={RUN_ID}_{os.getpid()}_{name}", "--property=Type=exec",
            "--property=KillMode=control-group", "--property=KillSignal=SIGKILL",
            "--property=MemoryMax=2147483648", "--property=MemorySwapMax=0", "--property=TasksMax=8",
            f"--property=RuntimeMaxSec={WALL_SECONDS}s", "--",
            bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv",
            *binds, "/runtime/bin/python", "-B", "/app/" + WORKER,
            "execute", name, "/output", str(started_ns), str(deadline_ns)]


def _execute_case(name):
    case_root = OUTPUT / name
    case_root.mkdir(mode=0o700)
    worker_output = case_root / "worker"
    worker_output.mkdir(mode=0o700)
    started_ns = monotonic_ns()
    deadline_ns = started_ns + WALL_SECONDS * NANO
    command = _case_command(name, worker_output, started_ns, deadline_ns)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=WALL_SECONDS + 5)
    finished_ns = monotonic_ns()
    log = case_root / "worker.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    write_json(case_root / "supervisor_receipt.json", {
        "case": name, "command": command, "returncode": result.returncode,
        "started_ns": started_ns, "finished_ns": finished_ns, "deadline_ns": deadline_ns,
        "elapsed_seconds": (finished_ns - started_ns) / NANO, "worker_log_sha256": sha256_file(log),
    })
    require(result.returncode == 0 and finished_ns < deadline_ns,
            f"{name}: isolated worker failed or missed deadline; see {log.relative_to(ROOT)}")


def _read_case(name, trial):
    base = OUTPUT / name
    supervisor = read_record(base / "supervisor_receipt.json")
    receipt = read_record(base / "worker/case_receipt.json")
    draft = base / "worker/draft/search.json"
    checkpoint = base / "worker/draft/checkpoint.json"
    began, limit = supervisor["started_ns"], supervisor["deadline_ns"]
    require(
        supervisor["case"] == receipt["case"] == name
        and supervisor["returncode"] == 0
        and began == receipt["started_ns"]
        and limit == receipt["deadline_ns"]
        and limit - began == WALL_SECONDS * NANO
        and began <= receipt["replay_done_ns"] <= supervisor["finished_ns"] < limit
        and supervisor["worker_log_sha256"] == sha256_file(base / "worker.log"),
        f"{name}: inconsistent supervisor timing or receipt",
    )
    require(
        receipt["status"] == "verified_artificial_partial_prefix"
        and receipt["confirmed_match"] is False
        and receipt["search_sha256"] == sha256_file(draft)
        and receipt["checkpoint_sha256"] == sha256_file(checkpoint)
        and receipt["contract_sha256"] == canonical_hash(trial.contract()),
        f"{name}: draft identity changed",
    )
    summary, events = replay_committed_draft(trial, base / "worker", limit)
    require(
        receipt["summary_sha256"] == canonical_hash(summary)
        and receipt["interval"] == summary["interval"]
        and receipt["identity"] == summary["identity"],
        f"{name}: receipt differs from independent disk replay",
    )
    require(summary["identity"] == "not_applicable" and summary["competition"] is None
            and summary["confirmed_match"] is False
            and trial.case.shape == (3, 5), f"{name}: partial case acquired full-match semantics")
    return ({
        "shape": list(trial.case.shape),
        "epochs": len(trial.case.epochs),
        "elapsed_seconds": (supervisor["finished_ns"] - began) / NANO,
        "summary": summary,
        "case_receipt_sha256": sha256_file(base / "worker/case_receipt.json"),
        "supervisor_receipt_sha256": sha256_file(base / "supervisor_receipt.json"),
    }, events)


def _audit(trials):
    records = {name: _read_case(name, trial) for name, trial in trials.items()}
    cases = {name: case for name, (case, _) in records.items()}
    full, cutoff = (records[name][1] for name in EXPECTED)
    gates = {
        "intervals_identity_and_stop_as_registered": all(
            tuple(row["summary"][key] for key in ("interval", "identity", "logical_stop")) == EXPECTED[name]
            for name, row in cases.items()),
        "same_prefix": len(full) == 8 and len(cutoff) == 2 and canonical_hash(full[:2]) == canonical_hash(cutoff),
        "all_roots_retained": all(
            row["summary"]["product_frontier_count"] == 8
            and row["summary"]["unprobed_product_leaves"] == 8 - trials[name].probes
            and all(leaf["upper"] == 3 and not leaf["deleted_edges"]
                    for leaf in row["summary"]["frontier"]["R"]["sphere_frontier"].values() if not leaf["checked"])
            for name, row in cases.items()),
    }
    return {
        "run_id": RUN_ID,
        "status": "passed_partial_boundary" if all(gates.values()) else "completed_gate_not_met",
        "registration_sha256": sha256_file(REGISTRATION),
        "cases": cases,
        "gates": gates,
        "partial_matching_only": True,
        "full_mapping_competition": "not_applicable_for_3x5",
        "shared_deadline_verified": True,
        "association_solver_runs": 0,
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
    trials = load_partial_trials()
    if phase == "prepare":
        require(not OUTPUT.exists() and not REGISTRATION.exists(), "Partial run ID is in use")
        write_json(REGISTRATION, {**_registration(trials), "registered_at": local_time()})
        print(REGISTRATION.relative_to(ROOT), flush=True)
        return
    _check_registration(trials)
    if phase == "run":
        OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in trials:
            _execute_case(name)
        audit = _audit(trials)
        write_json(OUTPUT / "audit.json", audit)
        print(audit["status"], audit["gates"], flush=True)
        for name, case in audit["cases"].items():
            summary = case["summary"]
            print(f"{name}: {summary['interval']} {summary['identity']} in {case['elapsed_seconds']:.3f}s", flush=True)
    else:
        require(canonical_hash(_audit(trials)) == canonical_hash(read_record(OUTPUT / "audit.json")),
                "Published partial audit differs from read-only replay")
    print((OUTPUT / "audit.json").relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
