"""Staged no-label public smoke runner with solver-argument and CPU-limit receipts."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_v4_c_ua_pair as pair
from solver_dispatch_receipt_20261201 import canonical_fingerprint
from v4_candidate_artifacts import digest, load, require

ROOT = pair.ROOT
ID = "20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v2"
RUN = ROOT / "runs" / ID
WORKER = "scripts/v4_c_ua_factorial_dispatch_receipt_worker_20261201.py"
HELPER = "scripts/solver_dispatch_receipt_20261201.py"
THREADPOOL_HELPER = "scripts/threadpool_runtime_receipt_20261201.py"
TESTS = (
    "dualstar_assoc/tests/test_solver_dispatch_receipt_20261201.py",
    "dualstar_assoc/tests/test_threadpool_runtime_receipt_20261201.py",
    "dualstar_assoc/tests/test_v4_c_ua_dispatch_runner_contract_20261201.py",
)
APP = tuple(dict.fromkeys((*pair.APP, WORKER, HELPER, THREADPOOL_HELPER)))
PUBLIC = ROOT / "data/v4_fresh_dev/20261126_v4_uf_stratified_v1/payload/anonymous_stage"
SMOKE_RUN = ROOT / "runs/20261201_v4_c_ua_independent_replication_v4/engineering_smoke"
PUBLIC_MANIFEST = SMOKE_RUN / "public_manifest.json"
PUBLIC_MANIFEST_SHA256 = "b149c09283d62f21fcba58d9dad28c69dd33e44372ccd26f0940d74817a24585"
BASE_SMOKE_AUDIT_SHA256 = "b7250235340e98a70ea2a3e2739d5f65c2f87acd90766f8268a5f5f304501fa1"
PRESERVED_V1_ATTEMPT = {
    "registration_sha256": "e66a1d187004916939f8c0207c96ec470f7c606fee911d44aaa5108e323d018d",
    "first_terminal_sha256": "2db8efa6ced69b940defa00040938ee9b70829ec35f3985b564b6404b0073f98",
    "first_stderr_sha256": "8c3266f3d164ac271c876b0a51daca9573c945002bf9aba0939b7bb9799f8a5c",
    "disposition": "PRESERVED_ABORTED_BEFORE_SOLVER_DUPLICATED_CLI_ARGUMENTS",
}
ROSTER = ("S8878", "S6762")
ARMS = {"FC_SC": ("C", "C"), "FC_SU": ("C", "UA"),
        "FU_SC": ("UA", "C"), "FU_SU": ("UA", "UA")}


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _write_once(path, value, mode=0o600):
    data = _json_bytes(value)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as out:
        out.write(data)
    return sha256(data).hexdigest()


def _job_configs():
    c = pair.worker.job_config("C")
    ua = pair.worker.job_config("UA")
    jobs = {}
    for arm, (front, solver) in ARMS.items():
        job = deepcopy(c if front == "C" else ua)
        job["arm"] = arm
        job["solver"] = deepcopy(c["solver"] if solver == "C" else ua["solver"])
        job["factorial_smoke"] = {"frontend": front, "solver": solver}
        jobs[arm] = job
    require(len(jobs) == 4 and len({j["factorial_smoke"]["frontend"] for j in jobs.values()}) == 2
            and len({j["factorial_smoke"]["solver"] for j in jobs.values()}) == 2,
            "The smoke is not a complete 2x2 factor design")
    return jobs


def registration_contents(*, require_absent=True):
    require(Path(sys.prefix).name == "shuangxing",
            "Launch the staged runner with the registered shuangxing environment")
    runtime = pair.executor._runtime()
    require(runtime.get("python") == "3.12.16" and runtime.get("threadpoolctl") == "3.8.0",
            "Unexpected runtime for the dispatch-receipt smoke")
    if require_absent:
        require(not RUN.exists(), f"Preserve existing run; output path already exists: {RUN}")
    require(PUBLIC.is_dir() and SMOKE_RUN.is_dir(), "Missing fixed public smoke input")
    require(digest(PUBLIC_MANIFEST) == PUBLIC_MANIFEST_SHA256,
            "The pinned public smoke manifest differs")
    base_audit = RUN.parent / "20261201_v4_c_ua_factorial_engineering_smoke_v4/smoke_audit_v3.json"
    require(digest(base_audit) == BASE_SMOKE_AUDIT_SHA256, "The prior engineering-smoke audit differs")
    failed_v1 = RUN.parent / "20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v1"
    require(digest(failed_v1 / "smoke_registration.json") == PRESERVED_V1_ATTEMPT["registration_sha256"]
            and digest(failed_v1 / "FC_SC/S8878/terminal.json") == PRESERVED_V1_ATTEMPT["first_terminal_sha256"]
            and digest(failed_v1 / "FC_SC/S8878/worker.stderr.log") == PRESERVED_V1_ATTEMPT["first_stderr_sha256"],
            "Preserved v1 failed-attempt evidence differs")

    jobs = _job_configs()
    job_hashes = {arm: sha256(_json_bytes(job)).hexdigest() for arm, job in jobs.items()}
    src_manifest = load(PUBLIC_MANIFEST)
    expected_inputs = {}
    for sid in ROSTER:
        require(sid in src_manifest["scenes"], f"Scene absent from fixed public manifest: {sid}")
        files = {rel: sha for rel, sha in src_manifest["files"].items() if rel.startswith(sid + "/")}
        require(set(files) == {f"{sid}/algorithm_input/{name}" for name in ("A.npz", "B.npz", "camera.json")},
                "Unexpected public-only input file roster")
        for rel, expected in files.items():
            require(digest(PUBLIC / rel) == expected, f"Public smoke input changed: {rel}")
        scene = src_manifest["scenes"][sid]
        expected_inputs[sid] = {
            "arrays": scene["arrays"],
            "arrays_sha256": sha256(_json_bytes(scene["arrays"])).hexdigest(),
            "files": files,
            "n": scene["n"],
            "baseline_km": scene["baseline_km"],
        }
    sources = {rel: digest(ROOT / rel) for rel in APP}
    return {
        "kind": "v4_c_ua_factorial_dispatch_receipt_engineering_smoke_registration_v1",
        "batch_id": ID,
        "release_authorized": False,
        "output_policy": "candidate_only",
        "truth_access": False,
        "scoring": False,
        "formal_data_modified": False,
        "roster": list(ROSTER),
        "arms": {a: {"frontend": factors[0], "solver": factors[1]} for a, factors in ARMS.items()},
        "inputs": expected_inputs,
        "public_manifest_sha256": PUBLIC_MANIFEST_SHA256,
        "base_smoke_audit_sha256": BASE_SMOKE_AUDIT_SHA256,
        "supersedes_preserved_attempt": PRESERVED_V1_ATTEMPT,
        "app_source_sha256": sources,
        "test_source_sha256": {rel: digest(ROOT / rel) for rel in TESTS},
        "job_sha256": job_hashes,
        "worker": WORKER,
        "solver_receipt_helper": HELPER,
        "threadpool_receipt_helper": THREADPOOL_HELPER,
        "host_runner_sha256": digest(Path(__file__).resolve()),
        "runtime": runtime,
        "resource_contract": {"wall_s": pair.executor.WALL, "outer_s": pair.executor.OUTER,
                               "memory_bytes": pair.executor.MEMORY, "file_bytes": pair.executor.FILE_BYTES,
                               "threads": 1},
    }


def _snapshot_app(registration):
    for rel, expected in registration["app_source_sha256"].items():
        source = ROOT / rel
        require(source.is_file() and not source.is_symlink(), f"Missing/invalid smoke source: {rel}")
        dest = RUN / "app" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        require(digest(dest) == expected == digest(source), f"Smoke source snapshot differs: {rel}")
        os.chmod(dest, 0o444)
    for folder, _, _ in os.walk(RUN / "app", topdown=False):
        os.chmod(folder, 0o555)


def register():
    registration = registration_contents()
    os.umask(0o077)
    RUN.mkdir(mode=0o700)
    _snapshot_app(registration)
    jobs = _job_configs()
    for arm, job in jobs.items():
        actual = _write_once(RUN / f"{arm}_job.json", job)
        require(actual == registration["job_sha256"][arm], f"Registered job hash differs: {arm}")
        (RUN / arm).mkdir(mode=0o700)
    reg_sha = _write_once(RUN / "smoke_registration.json", registration)
    (RUN / "execution.lock").touch(mode=0o600, exist_ok=False)
    print(json.dumps({"decision": "REGISTERED_ENGINEERING_SMOKE_NOT_EXECUTED",
                      "registration_sha256": reg_sha, "batch_id": ID}, indent=2, sort_keys=True))


def verify_registration():
    require(RUN.is_dir() and not RUN.is_symlink(), "No registered smoke directory")
    require((RUN / "execution.lock").is_file() and not (RUN / "execution.lock").is_symlink(),
            "Missing smoke execution lock")
    recorded = load(RUN / "smoke_registration.json")
    current = registration_contents(require_absent=False)
    require(recorded == current, "Registered source, config, runtime, or input manifest changed")
    require(set(recorded["job_sha256"]) == set(ARMS), "Registered job roster differs")
    for arm, expected in recorded["job_sha256"].items():
        path = RUN / f"{arm}_job.json"
        require(digest(path) == expected and load(path) == _job_configs()[arm], f"Job changed: {arm}")
    for rel, expected in recorded["app_source_sha256"].items():
        path = RUN / "app" / rel
        require(path.is_file() and not path.is_symlink() and digest(path) == expected,
                f"Frozen smoke source changed: {rel}")
    for rel, expected in recorded["test_source_sha256"].items():
        require(digest(ROOT / rel) == expected, f"Registered placeholder test changed: {rel}")
    require(digest(Path(__file__).resolve()) == recorded["host_runner_sha256"], "Host runner hash changed")
    for arm in ARMS:
        folder = RUN / arm
        require(folder.is_dir() and not folder.is_symlink(), f"Missing arm directory: {arm}")
        require(not any(folder.iterdir()), f"Arm already has outputs; preserve and do not resume: {arm}")
    allowed = {"app", "execution.lock", "smoke_registration.json", *(f"{arm}_job.json" for arm in ARMS), *ARMS}
    require({path.name for path in RUN.iterdir()} == allowed, "Unexpected files in registered run directory")
    return recorded


def _validate_dispatch_receipt(solver_receipt, solver, job):
    before = solver_receipt.get("argument_receipt_before")
    after = solver_receipt.get("argument_receipt_after")
    require(solver_receipt.get("argument_state_unchanged") is True and isinstance(before, dict)
            and isinstance(after, dict), "Missing before/after dispatch receipts")
    require(before.get("kind") == after.get("kind") == "solver_dispatch_argument_receipt_v1"
            and before.get("solver") == after.get("solver") == solver
            and before.get("argument_set_sha256") == after.get("argument_set_sha256"),
            "Dispatch arguments changed across solver call")
    positional = before.get("positional_args")
    keyword = before.get("keyword_args")
    context = before.get("context")
    require(isinstance(positional, list) and positional and isinstance(keyword, dict) and isinstance(context, dict),
            "Malformed dispatch argument receipt")
    require(positional[0].get("type") == "dataclass" and positional[0].get("arrays"),
            "Batch dataclass arrays are not bound by the receipt")
    require(context.get("tracking", {}).get("type") in ("mapping", "dataclass")
            and context.get("camera", {}).get("type") == "dataclass"
            and context.get("camera", {}).get("arrays"), "Tracking/camera context is not fully bound")
    require(context.get("solver_config", {}).get("sha256") == canonical_fingerprint(job["solver"])["sha256"],
            "Solver config receipt differs from registered job")
    require(before.get("deadline", {}).get("sha256"), "Deadline value is not bound")

    if solver == "C":
        require(len(positional) == 2 and set(keyword) == {"deadline", "subsets"}
                and before["deadline_binding"] == {"kind": "keyword", "key": "deadline"}
                and keyword["deadline"]["sha256"] == before["deadline"]["sha256"],
                "C solver call signature/deadline receipt differs")
    else:
        require(solver == "UA" and len(positional) == 4 and not keyword
                and before["deadline_binding"] == {"kind": "positional", "index": 3}
                and positional[1]["sha256"] == context["tracking"]["sha256"]
                and positional[2]["sha256"] == context["camera"]["sha256"]
                and positional[3]["sha256"] == before["deadline"]["sha256"],
                "UA solver call signature/deadline receipt differs")
    return {
        "argument_set_sha256": before["argument_set_sha256"],
        "batch_sha256": positional[0]["sha256"],
        "tracking_sha256": context["tracking"]["sha256"],
        "camera_sha256": context["camera"]["sha256"],
        "deadline_sha256": before["deadline"]["sha256"],
        "solver_config_sha256": context["solver_config"]["sha256"],
    }


def _validate(sid, arm, result, expected_input, registration):
    solver, frontend = ARMS[arm][1], ARMS[arm][0]
    require(result["kind"] == "v4_c_ua_factorial_dispatch_receipt_engineering_smoke_v1"
            and result["opaque_id"] == sid and result["arm"] == arm
            and result["frontend_factor"] == frontend and result["solver_factor"] == solver,
            "Smoke result identity/factor differs")
    require(result["arrays"] == expected_input["arrays"]
            and result["isolation"]["backend"] == "bwrap_unshare_all"
            and result["isolation"]["unavailable"]["/input/" + sid + "/evaluation_only"] is True
            and result["truth_opened"] is False and result["scoring_performed"] is False,
            "Smoke input, isolation, or no-label receipt differs")
    resources = result["resources"]
    require(resources["address_space_limits"] == [2**31, 2**31]
            and resources["file_size_limits"] == [64 * 2**20, 64 * 2**20]
            and set(resources["library_threads"]) == {1} and resources["opencv_threads"] == 1,
            "Smoke resource/thread contract differs")
    require(0 < resources["worker_peak_rss_kib"] <= registration["resource_contract"]["memory_bytes"] // 1024,
            "Worker RSS is outside the registered address-space ceiling")
    tp = resources["threadpool_receipt"]
    require(tp["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK" and not tp["issues"]
            and {row["num_threads"] for row in tp["scanner_libraries"]} == {1},
            "Runtime threadpool cross-check failed")
    runtime_expected = registration["runtime"]
    runtime_actual = resources["runtime"]
    require(runtime_actual["python"] == runtime_expected["python"]
            and runtime_actual["numpy"] == runtime_expected["numpy"]
            and runtime_actual["threadpoolctl"] == runtime_expected["threadpoolctl"]
            and runtime_actual["python_executable"] == "/runtime/bin/python",
            "Worker runtime differs from registration")

    admitted = result["admission"]["admitted"]
    pred = result["prediction"]
    require((pred is None) == (not admitted), "Smoke prediction/admission handoff differs")
    dispatch_hashes = None
    solver_receipt = result["solver_receipt"]
    if admitted:
        require(solver_receipt.get("solver") == solver
                and solver_receipt.get("dispatch") != "skipped_not_admitted",
                "Admitted input lacks solver dispatch")
        dispatch_hashes = _validate_dispatch_receipt(solver_receipt, solver, _job_configs()[arm])
    else:
        require(pred is None and solver_receipt.get("dispatch") == "skipped_not_admitted"
                and "argument_receipt_before" not in solver_receipt,
                "Refused input unexpectedly reached a solver")
    if pred is not None:
        require(pred["confirmation_policy"] == "candidate_only"
                and pred["state"] in ("candidate_only", "undetermined"), "Invalid smoke output policy")
    return {
        "status": "passed", "admitted": admitted,
        "terminal": "no_candidate_due_to_refusal" if pred is None else pred["state"],
        "frontend": frontend, "solver": solver, "elapsed_s": result["elapsed_s"],
        "tracking_frames_sha256": result["frontend_receipt"]["tracking_frames_sha256"],
        "arrays_sha256": expected_input["arrays_sha256"],
        "admission_sha256": canonical_fingerprint(result["admission"])["sha256"],
        "raw_batch_sha256": result["admission"].get("raw_batch_sha256"),
        "dispatch_hashes": dispatch_hashes,
        "threadpool_decision": tp["decision"],
    }


def _paired_dispatch_audit(summaries):
    pairs = {"C": ("FC_SC", "FC_SU"), "UA": ("FU_SC", "FU_SU")}
    audit = {}
    for sid in ROSTER:
        audit[sid] = {}
        for frontend, (left, right) in pairs.items():
            a, b = summaries[sid][left], summaries[sid][right]
            require(a["admitted"] == b["admitted"], f"Paired solver admission differs: {sid}/{frontend}")
            require(a["admission_sha256"] == b["admission_sha256"]
                    and a["raw_batch_sha256"] == b["raw_batch_sha256"],
                    f"Paired solver admission/raw-batch state differs: {sid}/{frontend}")
            if not a["admitted"]:
                require(a["dispatch_hashes"] is None and b["dispatch_hashes"] is None,
                        f"Refused pair has solver receipt: {sid}/{frontend}")
                audit[sid][frontend] = {"admitted": False, "solver_comparison_observable": False}
                continue
            left_hashes, right_hashes = a["dispatch_hashes"], b["dispatch_hashes"]
            shared = ("batch_sha256", "tracking_sha256", "camera_sha256")
            require(all(left_hashes[key] == right_hashes[key] for key in shared),
                    f"Runtime paired solver input mismatch: {sid}/{frontend}")
            require(left_hashes["solver_config_sha256"] != right_hashes["solver_config_sha256"],
                    f"Registered solver factors unexpectedly share config: {sid}/{frontend}")
            audit[sid][frontend] = {
                "admitted": True, "solver_comparison_observable": True,
                "batch_sha256": left_hashes["batch_sha256"],
                "tracking_sha256": left_hashes["tracking_sha256"],
                "camera_sha256": left_hashes["camera_sha256"],
                "solver_configs_differ": True,
            }
    return audit


def _command(arm, output, scene, deadline):
    old_app, old_worker = pair.executor.APP, pair.executor.WORKER
    pair.executor.APP, pair.executor.WORKER = APP, WORKER
    try:
        argv = pair.executor._command(arm, RUN, output, scene, deadline)
    finally:
        pair.executor.APP, pair.executor.WORKER = old_app, old_worker
    snapshots = {f"/app/{path}": str(RUN / "app" / path) for path in APP}
    for index, flag in enumerate(argv[:-2]):
        if flag == "--ro-bind" and argv[index + 2] in snapshots:
            argv[index + 1] = snapshots.pop(argv[index + 2])
    require(not snapshots, "Missing frozen worker source")
    fsize_args = [arg for arg in argv if arg.startswith("--fsize=")]
    require(fsize_args == [f"--fsize={pair.executor.FILE_BYTES}:{pair.executor.FILE_BYTES}"],
            "Executor must provide exactly one registered file-size limit")
    # The executor's frozen command builder already appends scene ID, deadline,
    # and arm. Do not append the worker arguments a second time.
    return argv


def run_smoke():
    registration = verify_registration()
    summaries = {}
    for sid in ROSTER:
        summaries[sid] = {}
        for rel, expected in registration["inputs"][sid]["files"].items():
            require(digest(PUBLIC / rel) == expected, f"Public input changed before dispatch: {rel}")
        for arm in ARMS:
            scene_dir = RUN / arm / sid
            scene_dir.mkdir(mode=0o700)
            output = scene_dir / "payload"
            output.mkdir(mode=0o700)
            input_dir = PUBLIC / sid
            start = time.monotonic()
            deadline = start + pair.executor.WALL
            command = _command(arm, output, input_dir, deadline)
            stdout_path, stderr_path = scene_dir / "worker.stdout.log", scene_dir / "worker.stderr.log"
            with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
                try:
                    proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                          timeout=pair.executor.OUTER, check=False)
                    code = proc.returncode
                except subprocess.TimeoutExpired:
                    code = None
            payload = output / "result.json"
            log_hashes = {"stdout_sha256": digest(stdout_path), "stderr_sha256": digest(stderr_path)}
            if code == 0 and payload.is_file():
                require(stderr_path.stat().st_size == 0, f"Worker stderr is not empty: {arm}/{sid}")
                result = json.loads(payload.read_text(encoding="utf-8"))
                summaries[sid][arm] = _validate(sid, arm, result, registration["inputs"][sid], registration)
                terminal = {"opaque_id": sid, "arm": arm, "status": "smoke_pass", "returncode": code,
                            "payload_sha256": digest(payload), "worker_wall_s": time.monotonic() - start,
                            "logs": log_hashes, "summary": summaries[sid][arm]}
            else:
                terminal = {"opaque_id": sid, "arm": arm, "status": "smoke_fail", "returncode": code,
                            "worker_wall_s": time.monotonic() - start, "logs": log_hashes}
                _write_once(scene_dir / "terminal.json", terminal)
                raise RuntimeError(f"Public engineering smoke failed: {arm}/{sid}; preserve logs and stop")
            _write_once(scene_dir / "terminal.json", terminal)
            print(f"{arm}/{sid}: smoke_pass; admitted={summaries[sid][arm]['admitted']}".lower(), flush=True)

    pair_audit = _paired_dispatch_audit(summaries)
    report = {
        "kind": "v4_c_ua_factorial_dispatch_receipt_engineering_smoke_result_v1",
        "batch_id": ID,
        "decision": "PASS_ENGINEERING_ONLY_NO_PERFORMANCE_CLAIM",
        "truth_opened": False,
        "scoring_performed": False,
        "formal_data_modified": False,
        "prediction_locks_modified": False,
        "results": summaries,
        "paired_runtime_dispatch_audit": pair_audit,
    }
    _write_once(RUN / "smoke_result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true",
                      help="Read-only source/config/public-input preflight; creates no run files")
    mode.add_argument("--register", action="store_true",
                      help="Write a new write-once registration; does not start workers")
    mode.add_argument("--run-smoke", action="store_true",
                      help="Execute only a previously registered no-label engineering smoke")
    args = parser.parse_args(argv)
    if args.preflight_only:
        value = registration_contents()
        print(json.dumps({"decision": "PASS_READ_ONLY_PREFLIGHT_NOT_REGISTERED",
                          "registration": value}, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.register:
        register()
        return 0
    if args.run_smoke:
        run_smoke()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
