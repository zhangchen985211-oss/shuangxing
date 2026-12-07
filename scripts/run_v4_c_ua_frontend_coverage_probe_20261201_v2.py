"""Register and run a fixed-roster, public-only C/UA front-end coverage probe."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_v4_1_dev_preflight as isolated
import run_v4_c_ua_pair as pair
from v4_candidate_artifacts import digest, load, require

ROOT = Path(__file__).resolve().parents[1]
BATCH = "20261126_v4_uf_stratified_v1"
DATA = ROOT / "data/v4_fresh_dev" / BATCH
PUBLIC = DATA / "payload/anonymous_stage"
DATA_MANIFEST = DATA / "anonymous_manifest.json"
PUBLIC_ROSTER = DATA / "public_roster.json"
PRIOR_RUN = ROOT / "runs/20261126_v4_uf_stratified_v1"
PRIOR_PREDICTION_REG = PRIOR_RUN / "prediction_registration.json"
PRIOR_GENERATION_RECEIPT = PRIOR_RUN / "generation_receipt.json"
PRIOR_SMOKE_RUN = ROOT / "runs/20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v2"
PRIOR_SMOKE_REG = PRIOR_SMOKE_RUN / "smoke_registration.json"
PRIOR_SMOKE_RESULT = PRIOR_SMOKE_RUN / "smoke_result.json"
SCOPE_REPORT = ROOT / "reports/v4_C_UA公开输入覆盖探针范围审查_20261201.md"
ID = "20261201_v4_c_ua_frontend_coverage_probe_v2"
RUN = ROOT / "runs" / ID
REG = RUN / "probe_registration.json"
WORKER = "scripts/v4_c_ua_frontend_coverage_probe_worker_20261201_v2.py"
THREADPOOL_HELPER = "scripts/threadpool_runtime_receipt_20261201.py"
FINGERPRINT_HELPER = "scripts/solver_dispatch_receipt_20261201.py"
TEST = "dualstar_assoc/tests/test_v4_c_ua_frontend_coverage_probe_20261201_v2.py"
AUDITOR = "scripts/audit_v4_c_ua_frontend_coverage_probe_20261201_v2.py"
SCOPE_REPORT_REL = "reports/v4_C_UA公开输入覆盖探针范围审查_20261201.md"
SCOPE_REPORT_SHA256 = "cbffcd14425dba232ef9ddfc7b199da2541448206dcee15894ef15ee580fef49"
PRIOR_SMOKE_REG_SHA256 = "c563d52e718be510b2e8ee025570f2c1ae40bdba15e7a3e4190c13c4e46127dd"
PRIOR_SMOKE_RESULT_SHA256 = "b8db70e431b2477978b0cc69d2ea05124206553a7df933e5e75a9b87c3725b2f"
PRIOR_PREDICTION_REG_SHA256 = "278415084db134a6faea5fa099a61356e2a9db02236de41ce2084d0ee50b0f5e"
PRIOR_GENERATION_RECEIPT_SHA256 = "5133fa3b8683f0d3b36cd13362ad8475af540f8c0b3b26816388121eda3fb9c2"
PRESERVED_V1_RUN = ROOT / "runs/20261201_v4_c_ua_frontend_coverage_probe_v1"
PRESERVED_V1_REPORT = ROOT / "reports/20261201_v4_c_ua_frontend_coverage_probe_v1_failure_diagnostic.json"
PRESERVED_V1_REG_SHA256 = "6b06c261d5c8e679ae08e9e4701352f68e46e190926e0e7c541702f02d9b47a4"
PRESERVED_V1_RESULT_SHA256 = "bdb9e1cdfdd33883487625493ee726bcff0ca1d2aae63bfbaddd5ec916e298c0"
PRESERVED_V1_TERMINAL_SHA256 = "950b6ee98f8ed4f4fa9457cb30942d6d718aec506f3dbac2e017e082520a572d"
PRESERVED_V1_REPORT_SHA256 = "0bf032707aca32e70e93e7e30af3e4497f880c791688e986282f6764db1a2d79"
PRIOR_PREDICTION_ROSTER_SHA256 = "74d0ed329d8b9f52dcf504ee644a005b301e0ca233e57ce9dd116506c69217e7"
PRIOR_PUBLIC_MANIFEST_SHA256 = "9c2857151f978523693c546c75a0732a1708c91536ba04c48c9a801b9db0b53b"

# The existing 2-scene smoke is a fixed implementation cross-check, not a sample.
PILOT_IDS = ("S8878", "S6762")
PILOT_REFERENCE_ARMS = {"C": "FC_SC", "UA": "FU_SC"}
FRONTS = ("C", "UA")
MEMORY_BYTES = 2**31
FILE_BYTES = 64 * 2**20
WALL_S = 60.0
OUTER_S = 65.0
SOLVER_RESERVE_S = 2.0
FRONTEND_FINISH_RESERVE_S = 1.0

# Reuse the already smoke-tested read-only application snapshot. Its unused
# solver modules are mounted read-only; this worker has no solver import/call.
APP = tuple(dict.fromkeys((*pair.APP, WORKER, THREADPOOL_HELPER, FINGERPRINT_HELPER)))


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_once(path, value, mode=0o600):
    raw = _json_bytes(value)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


def _sha_bytes(value):
    return sha256(value).hexdigest()


def _job_configs():
    c = pair.worker.job_config("C")
    ua = pair.worker.job_config("UA")
    shared = ("exposures", "tracking", "adapter", "admission", "frontend_backend", "address_space_bytes",
              "outer_budget_s", "solver_reserve_s", "role", "release_authorized")
    require(all(c.get(name) == ua.get(name) for name in shared),
            "C/UA coverage probe requires identical public schedule, tracker, and admission config")
    require(c["release_authorized"] is False and ua["release_authorized"] is False,
            "Development-only release boundary changed")
    configs = {}
    for front, source in (("C", c), ("UA", ua)):
        cfg = {
            "kind": "v4_c_ua_frontend_coverage_probe_job_v1",
            "frontend": front,
            "exposures": source["exposures"],
            "tracking": source["tracking"],
            "adapter": source["adapter"],
            "admission": source["admission"],
            "frontend_backend": source["frontend_backend"],
            "frontend_doublefit": source.get("frontend_doublefit"),
            "address_space_bytes": MEMORY_BYTES,
            "outer_budget_s": WALL_S,
            "solver_reserve_s": SOLVER_RESERVE_S,
            "frontend_finish_reserve_s": FRONTEND_FINISH_RESERVE_S,
            "role": "engineering_coverage_probe_only",
            "release_authorized": False,
        }
        require("solver" not in cfg and "score" not in cfg and "truth" not in cfg and "evaluation" not in cfg,
                "Solver or evaluation fields leaked into public coverage job")
        if front == "C":
            require(cfg["frontend_doublefit"] is None, "C control must not activate the UA refit")
        else:
            require(cfg["frontend_doublefit"]["rule"] == "frozen_20261124_full_window_two_psf"
                    and cfg["frontend_doublefit"]["fit_source_sha256"] == pair.worker.job_config("UA")["frontend_doublefit"]["fit_source_sha256"],
                    "UA front-end fit source differs from its frozen configuration")
        configs[front] = cfg
    return configs


def _public_inputs():
    require(DATA.is_dir() and not DATA.is_symlink() and PUBLIC.is_dir() and not PUBLIC.is_symlink(),
            "Registered public data root is missing or symlinked")
    roster = load(PUBLIC_ROSTER)
    manifest = load(DATA_MANIFEST)
    require(isinstance(roster, list) and len(roster) == 48 and isinstance(manifest, dict),
            "The fixed public roster or manifest has an unexpected shape")
    ids = [row["opaque_id"] for row in roster]
    require(len(set(ids)) == 48 and {frozenset(row) for row in roster} == {frozenset(("baseline_km", "index", "n", "opaque_id"))},
            "Malformed or duplicate public roster")
    pred_reg = load(PRIOR_PREDICTION_REG)
    require(pred_reg["roster"] == ids and pred_reg["scenes"] == roster
            and digest(PRIOR_PREDICTION_REG) == PRIOR_PREDICTION_REG_SHA256
            and digest(PRIOR_GENERATION_RECEIPT) == PRIOR_GENERATION_RECEIPT_SHA256,
            "Fixed roster does not match its prior development registration")
    require(digest(PUBLIC_ROSTER) == PRIOR_PREDICTION_ROSTER_SHA256
            and digest(DATA_MANIFEST) == PRIOR_PUBLIC_MANIFEST_SHA256,
            "Public roster/manifest changed from the verified generation receipt")
    expected_keys = {f"anonymous_stage/{sid}/algorithm_input/{name}"
                     for sid in ids for name in ("A.npz", "B.npz", "camera.json")}
    require(set(manifest) == expected_keys and {p.name for p in PUBLIC.iterdir()} == set(ids),
            "Public directory/manifest is not exactly the registered 48-scene roster")
    inputs, scene_data = {}, {}
    for row in roster:
        sid = row["opaque_id"]
        folder = PUBLIC / sid
        require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == {"algorithm_input"},
                f"Unexpected files in public scene directory: {sid}")
        scene_files = {}
        for name in ("A.npz", "B.npz", "camera.json"):
            rel_manifest = f"anonymous_stage/{sid}/algorithm_input/{name}"
            rel_run = f"{sid}/algorithm_input/{name}"
            path = PUBLIC / rel_run
            require(path.is_file() and not path.is_symlink(), f"Missing or symlinked public input: {rel_run}")
            actual = digest(path)
            require(actual == manifest[rel_manifest], f"Public input hash differs from manifest: {rel_run}")
            scene_files[rel_run] = actual
        inputs.update(scene_files)
        scene_data[sid] = {**row, "files": scene_files}
    return roster, manifest, inputs, scene_data


def _source_paths():
    return tuple(dict.fromkeys((*APP, Path(__file__).resolve().relative_to(ROOT).as_posix(), TEST, AUDITOR,
        "scripts/v4_c_ua_frontend_coverage_probe_worker_20261201_v2.py",
        "reports/v4_C_UA公开输入覆盖探针范围审查_20261201.md")))


def registration_contents(*, require_absent=True):
    require(Path(sys.prefix).name == "shuangxing"
            and sys.executable == "/home/ps/anaconda3/envs/shuangxing/bin/python",
            "Launch from the pinned shuangxing environment")
    if require_absent:
        require(not os.path.lexists(RUN), f"Preserve existing run; path already exists: {RUN}")
    require(digest(SCOPE_REPORT) == SCOPE_REPORT_SHA256, "Public roster scope review changed")
    require(digest(PRIOR_SMOKE_REG) == PRIOR_SMOKE_REG_SHA256
            and digest(PRIOR_SMOKE_RESULT) == PRIOR_SMOKE_RESULT_SHA256,
            "Pinned no-label engineering smoke evidence changed")
    require(digest(PRESERVED_V1_RUN / "probe_registration.json") == PRESERVED_V1_REG_SHA256
            and digest(PRESERVED_V1_RUN / "worker/S8878/C/payload/result.json") == PRESERVED_V1_RESULT_SHA256
            and digest(PRESERVED_V1_RUN / "worker/S8878/C/terminal.json") == PRESERVED_V1_TERMINAL_SHA256
            and digest(PRESERVED_V1_REPORT) == PRESERVED_V1_REPORT_SHA256,
            "Preserved v1 receipt-mismatch attempt changed")
    require(Path("/usr/bin/bwrap").is_file() and Path("/usr/bin/prlimit").is_file(),
            "Bubblewrap or resource limiter is unavailable")
    roster, manifest, inputs, scene_data = _public_inputs()
    configs = _job_configs()
    config_hashes = {front: _sha_bytes(_json_bytes(cfg)) for front, cfg in configs.items()}
    runtime = pair.executor._runtime()
    require(runtime == {"python": "3.12.16", "numpy": "2.5.5", "scipy": "1.18.1", "Pillow": "13.0.0",
                        "threadpoolctl": "3.8.0", "opencv-python-headless": "5.0.0.93"},
            "Runtime differs from the previously verified C/UA smoke")
    source_sha256 = {rel: digest(ROOT / rel) for rel in _source_paths()}
    return {
        "kind": "v4_c_ua_frontend_coverage_probe_registration_v1",
        "batch_id": ID,
        "role": "engineering_coverage_probe_only",
        "release_authorized": False,
        "execution_authorized": True,
        "fixed_dataset": BATCH,
        "public_root": PUBLIC.relative_to(ROOT).as_posix(),
        "public_roster_sha256": digest(PUBLIC_ROSTER),
        "public_manifest_sha256": digest(DATA_MANIFEST),
        "prior_generation_receipt_sha256": digest(PRIOR_GENERATION_RECEIPT),
        "prior_prediction_registration_sha256": digest(PRIOR_PREDICTION_REG),
        "prior_smoke_registration_sha256": digest(PRIOR_SMOKE_REG),
        "prior_smoke_result_sha256": digest(PRIOR_SMOKE_RESULT),
        "supersedes_preserved_v1_attempt": {
            "registration_sha256": digest(PRESERVED_V1_RUN / "probe_registration.json"),
            "first_result_sha256": digest(PRESERVED_V1_RUN / "worker/S8878/C/payload/result.json"),
            "first_terminal_sha256": digest(PRESERVED_V1_RUN / "worker/S8878/C/terminal.json"),
            "failure_report_sha256": digest(PRESERVED_V1_REPORT),
            "disposition": "PRESERVED_ABORTED_AFTER_FIRST_WORKER_RUNTIME_RECEIPT_SCHEMA_MISMATCH",
        },
        "scope_review_sha256": digest(SCOPE_REPORT),
        "dataset_independence": False,
        "truth_access": False,
        "scoring": False,
        "solver_invoked": False,
        "candidate_or_prediction_output": False,
        "roster": [row["opaque_id"] for row in roster],
        "scenes": scene_data,
        "strata_counts": {f"n={n},baseline_km={baseline}": sum(
            row["n"] == n and row["baseline_km"] == baseline for row in roster)
            for n in (6, 8) for baseline in (0.3, 3.0)},
        "frontends": list(FRONTS),
        "jobs": configs,
        "job_sha256": config_hashes,
        "public_input_sha256": inputs,
        "execution_order": [*PILOT_IDS, *(sid for sid in [row["opaque_id"] for row in roster] if sid not in PILOT_IDS)],
        "pilot_crosscheck": {
            "fixed_scene_ids": list(PILOT_IDS),
            "C_reference_arm": PILOT_REFERENCE_ARMS["C"],
            "UA_reference_arm": PILOT_REFERENCE_ARMS["UA"],
            "prior_smoke_registration_sha256": PRIOR_SMOKE_REG_SHA256,
            "prior_smoke_result_sha256": PRIOR_SMOKE_RESULT_SHA256,
            "must_match_tracking_frames_admission_and_raw_batch_hashes": True,
            "not_a_sample_or_performance_subset": True,
        },
        "primary_engineering_condition": "tracking_sha256_C != tracking_sha256_UA AND C.admitted AND UA.admitted",
        "secondary_engineering_condition": "tracking_sha256_C != tracking_sha256_UA AND UA.admitted",
        "resource_contract": {"memory_bytes": MEMORY_BYTES, "file_bytes": FILE_BYTES, "wall_s": WALL_S,
                               "outer_s": OUTER_S, "threads": 1, "max_parallel_workers": 1},
        "runtime": runtime,
        "source_sha256": source_sha256,
        "app_source_sha256": {rel: digest(ROOT / rel) for rel in APP},
        "output_policy": {
            "persist_full_tracking": False,
            "persist_candidate_batch": False,
            "persist_candidate_or_prediction": False,
            "persist_only_hash_admission_fit_counts_resources": True,
        },
        "limitations": [
            "The 48-scene roster is a previously registered development dataset with existing prediction/evaluation artifacts; it is not independent.",
            "This probe measures only front-end tracking/admission observability and cannot establish precision, recall, accuracy, or solver quality.",
            "A positive engineering condition is not evidence that UA improves association correctness.",
        ],
    }


def _verify_registration(*, require_empty_outputs=True):
    require(RUN.is_dir() and not RUN.is_symlink(), "No registered probe run directory")
    require((RUN / "execution.lock").is_file() and not (RUN / "execution.lock").is_symlink(),
            "Missing coverage-probe execution lock")
    registration = load(REG)
    current = registration_contents(require_absent=False)
    require(registration == current, "Registered source/config/input roster changed")
    for front in FRONTS:
        job_path = RUN / "jobs" / f"{front}.json"
        require(digest(job_path) == registration["job_sha256"][front]
                and load(job_path) == registration["jobs"][front], f"Registered job differs: {front}")
    for rel, expected in registration["app_source_sha256"].items():
        path = RUN / "app" / rel
        require(path.is_file() and not path.is_symlink() and digest(path) == expected,
                f"Frozen app snapshot changed: {rel}")
    require(digest(Path(__file__).resolve()) == registration["source_sha256"][Path(__file__).resolve().relative_to(ROOT).as_posix()],
            "Host runner differs from registration")
    if require_empty_outputs:
        allowed = {"app", "jobs", "probe_registration.json", "execution.lock"}
        require({path.name for path in RUN.iterdir()} == allowed, "Run directory has unexpected pre-existing outputs")
        require(not (RUN / "worker").exists(), "Worker outputs already exist; do not resume or overwrite")
    return registration


def register():
    registration = registration_contents()
    RUN.mkdir(mode=0o700, exist_ok=False)
    app_root = RUN / "app"
    jobs_root = RUN / "jobs"
    app_root.mkdir(mode=0o700)
    jobs_root.mkdir(mode=0o700)
    for rel, expected in registration["app_source_sha256"].items():
        destination = app_root / rel
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with destination.open("xb") as stream:
            stream.write((ROOT / rel).read_bytes())
        require(digest(destination) == expected, f"Source changed while snapshotting: {rel}")
        destination.chmod(0o444)
    for front, job in registration["jobs"].items():
        _write_once(jobs_root / f"{front}.json", job)
    reg_sha = _write_once(REG, registration)
    _write_once(RUN / "execution.lock", {"registration_sha256": reg_sha, "write_once": True})
    print(json.dumps({"decision": "REGISTERED_PUBLIC_COVERAGE_PROBE_NOT_EXECUTED",
                      "batch_id": ID, "registration_sha256": reg_sha,
                      "roster_count": len(registration["roster"]),
                      "task_count": len(registration["roster"]) * len(FRONTS)}, ensure_ascii=False, indent=2))


def _command(front, sid, output, deadline, registration):
    source_job = RUN / "jobs" / f"{front}.json"
    argv = isolated._command(WORKER, APP, source_job, output, scene=PUBLIC / sid)
    snapshots = {f"/app/{rel}": str(RUN / "app" / rel) for rel in APP}
    for index, flag in enumerate(argv[:-2]):
        if flag == "--ro-bind" and argv[index + 2] in snapshots:
            argv[index + 1] = snapshots.pop(argv[index + 2])
    require(not snapshots, "Missing frozen worker source mounts")
    fsize_args = [arg for arg in argv if arg.startswith("--fsize=")]
    require(not fsize_args, "Unexpected pre-existing file-size limit")
    prlimit_index = argv.index("/usr/bin/prlimit")
    argv.insert(prlimit_index + 1, f"--fsize={registration['resource_contract']['file_bytes']}:{registration['resource_contract']['file_bytes']}")
    argv.append(str(deadline))
    return argv


def _check_isolation(result, sid, host_namespaces):
    iso = result["isolation"]
    from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV
    mounts = {path: set(opts.split(",")) for path, opts in iso["mounts"]}
    read_only = {"/", "/config.json", "/runtime", *isolated.SYSTEM_RO,
                 *(f"/app/{rel}" for rel in APP), f"/input/{sid}"}
    writable = {"/dev", "/proc", "/tmp", "/output"}
    require(iso["backend"] == "bwrap_unshare_all"
            and iso["read_only"] == dict.fromkeys(READ_ONLY, True)
            and iso["writable"] == {"/output": True, "/tmp": True}
            and iso["unavailable"] == dict.fromkeys(("/home/DATA", "/eval", f"/input/{sid}/evaluation_only"), True)
            and iso["thread_environment"] == dict.fromkeys(THREAD_ENV, "1")
            and set(host_namespaces) == set(iso["namespaces"]) == set(NAMESPACES)
            and all(host_namespaces[key] != iso["namespaces"][key] for key in NAMESPACES)
            and len(mounts) == len(iso["mounts"]) and read_only | writable <= mounts.keys()
            and all("ro" in mounts[path] and "rw" not in mounts[path] for path in read_only)
            and all("rw" in mounts[path] and "ro" not in mounts[path] for path in writable)
            and all(path in read_only | writable or path.startswith("/dev/") for path in mounts),
            f"Worker namespace/mount isolation differs: {sid}")


def _validate_result(result, sid, front, registration):
    require(set(result) == {"kind", "opaque_id", "frontend", "job_sha256", "isolation", "arrays", "windows_sha256",
                            "tracking_frames_sha256", "tracking_sha256", "fit", "admission", "resources", "phase_s",
                            "truth_opened", "scoring_performed", "solver_invoked", "candidate_output_present",
                            "batch_object_persisted", "elapsed_s"}, "Unexpected coverage payload fields")
    require(result["kind"] == "v4_c_ua_frontend_coverage_probe_result_v1" and result["opaque_id"] == sid
            and result["frontend"] == front and result["job_sha256"] == registration["job_sha256"][front],
            f"Worker identity or frozen job differs: {front}/{sid}")
    arrays = result["arrays"]
    require(set(arrays) == {"A", "B"} and all(
                arrays[side]["dtype"] == "uint16" and arrays[side]["shape"] == [61, 512, 512]
                and len(arrays[side]["pixels_le_c_order_sha256"]) == 64
                and len(arrays[side]["timestamps_le_sha256"]) == 64 for side in ("A", "B"))
            and result["truth_opened"] is False and result["scoring_performed"] is False
            and result["solver_invoked"] is False and result["candidate_output_present"] is False
            and result["batch_object_persisted"] is False, "Truth/solver/output boundary violated")
    require(all(isinstance(result[name], str) and len(result[name]) == 64
                for name in ("windows_sha256", "tracking_frames_sha256", "tracking_sha256")),
            "Malformed public state digest")
    admission = result["admission"]
    require(set(admission) == {"admitted", "primary_reason", "reasons", "actual_track_counts",
                               "complete_track_counts", "raw_batch_sha256", "decision_sha256"}
            and type(admission["admitted"]) is bool and isinstance(admission["reasons"], list)
            and isinstance(admission["decision_sha256"], str) and len(admission["decision_sha256"]) == 64
            and ((admission["raw_batch_sha256"] is None) or
                 (isinstance(admission["raw_batch_sha256"], str) and len(admission["raw_batch_sha256"]) == 64)),
            "Malformed admission summary")
    fit = result["fit"]
    require(set(fit) == {"refit_frame_count", "attempt_count", "accepted_count"}
            and all(type(v) is int and v >= 0 for v in fit.values()), "Malformed fit summary")
    require((front == "C" and fit == {"refit_frame_count": 0, "attempt_count": 0, "accepted_count": 0})
            or (front == "UA" and fit["refit_frame_count"] == 34
                and fit["accepted_count"] <= fit["attempt_count"]), "Front-end fit receipt differs")
    resources = result["resources"]
    require(resources["address_space_limits"] == [MEMORY_BYTES, MEMORY_BYTES]
            and resources["file_size_limits"] == [FILE_BYTES, FILE_BYTES]
            and resources["library_threads"] and set(resources["library_threads"]) == {1}
            and resources["opencv_threads"] == 1
            and resources["threadpool_receipt"]["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK"
            and not resources["threadpool_receipt"]["issues"]
            and resources["runtime"] == registration["runtime"]
            and 0 < resources["worker_peak_rss_kib"] <= MEMORY_BYTES // 1024,
            "Worker resource/runtime receipt differs")
    _check_isolation(result, sid, load(RUN / "launch.json")["host_namespaces"])
    return {
        "frontend": front,
        "arrays": arrays,
        "admitted": admission["admitted"],
        "primary_reason": admission["primary_reason"],
        "reasons": admission["reasons"],
        "actual_track_counts": admission["actual_track_counts"],
        "complete_track_counts": admission["complete_track_counts"],
        "raw_batch_sha256": admission["raw_batch_sha256"],
        "admission_sha256": admission["decision_sha256"],
        "tracking_frames_sha256": result["tracking_frames_sha256"],
        "tracking_sha256": result["tracking_sha256"],
        "fit": fit,
        "elapsed_s": result["elapsed_s"],
        "worker_peak_rss_kib": resources["worker_peak_rss_kib"],
    }


def _run_one(sid, front, registration):
    scene_root = RUN / "worker" / sid / front
    scene_root.mkdir(parents=True, exist_ok=False)
    output = scene_root / "payload"
    output.mkdir(mode=0o700)
    input_paths = registration["scenes"][sid]["files"]
    for rel, expected in input_paths.items():
        require(digest(PUBLIC / rel) == expected, f"Public input changed before worker: {rel}")
    start = time.monotonic()
    deadline = start + WALL_S
    command = _command(front, sid, output, deadline, registration)
    stdout_path, stderr_path = scene_root / "worker.stdout.log", scene_root / "worker.stderr.log"
    code = None
    error = None
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        try:
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                  timeout=max(0.1, start + OUTER_S - time.monotonic()), check=False)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            error = "outer_timeout"
    result_path = output / "result.json"
    summary = None
    if code == 0 and result_path.is_file():
        try:
            require({path.name for path in output.iterdir()} == {"result.json"},
                    f"Unexpected output files: {front}/{sid}")
            require(stderr_path.stat().st_size == 0 and stdout_path.stat().st_size == 0,
                    f"Worker stdout/stderr is not empty: {front}/{sid}")
            result = load(result_path)
            summary = _validate_result(result, sid, front, registration)
            status = "passed"
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError) as exc:
            status = "receipt_invalid"
            error = f"{type(exc).__name__}: {exc}"
    else:
        status = "failed"
        if error is None:
            error = f"worker_returncode={code}; result_exists={result_path.exists()}"
    terminal = {"opaque_id": sid, "frontend": front, "status": status, "returncode": code,
                "error": error, "process_wall_s": time.monotonic() - start,
                "stdout_sha256": digest(stdout_path), "stderr_sha256": digest(stderr_path),
                "result_sha256": digest(result_path) if result_path.is_file() else None,
                "summary": summary}
    _write_once(scene_root / "terminal.json", terminal)
    print(f"{sid}/{front}: {status}".lower(), flush=True)
    require(status == "passed", f"Public coverage worker failed; preserve all artifacts and stop: {sid}/{front}: {error}")
    return summary


def _pilot_check(registration, summaries):
    require(digest(PRIOR_SMOKE_REG) == registration["prior_smoke_registration_sha256"]
            and digest(PRIOR_SMOKE_RESULT) == registration["prior_smoke_result_sha256"],
            "Prior public smoke changed before pilot cross-check")
    prior = load(PRIOR_SMOKE_RESULT)
    checks = {}
    for sid in PILOT_IDS:
        checks[sid] = {}
        for front, arm in PILOT_REFERENCE_ARMS.items():
            expected = prior["results"][sid][arm]
            actual = summaries[sid][front]
            prior_registration = load(PRIOR_SMOKE_REG)
            expected_arrays = prior_registration["inputs"][sid]["arrays"]
            check = {
                "arrays_match": actual["arrays"] == expected_arrays,
                "tracking_frames_match": actual["tracking_frames_sha256"] == expected["tracking_frames_sha256"],
                "admission_match": actual["admission_sha256"] == expected["admission_sha256"],
                "raw_batch_match": actual["raw_batch_sha256"] == expected["raw_batch_sha256"],
                "admitted_match": actual["admitted"] == expected["admitted"],
            }
            require(all(check.values()), f"No-label public pilot differs from frozen smoke: {sid}/{front}")
            checks[sid][front] = check
    return {"kind": "v4_c_ua_frontend_coverage_probe_pilot_check_v1",
            "decision": "PASS_MATCHED_EXISTING_PUBLIC_SMOKE_NO_TRUTH_NO_SCORE",
            "fixed_scenes": list(PILOT_IDS), "checks": checks,
            "prior_smoke_registration_sha256": digest(PRIOR_SMOKE_REG),
            "prior_smoke_result_sha256": digest(PRIOR_SMOKE_RESULT)}


def _aggregate(registration, summaries):
    rows = {}
    strata_counts = Counter()
    primary = []
    secondary = []
    changed = ua_admitted = c_admitted = admission_changed = 0
    for sid in registration["roster"]:
        c, ua = summaries[sid]["C"], summaries[sid]["UA"]
        meta = registration["scenes"][sid]
        key = f"n={meta['n']},baseline_km={meta['baseline_km']}"
        strata_counts[key] += 1
        require(c["arrays"] == ua["arrays"], f"Paired C/UA input pixel/time digest differs: {sid}")
        tracking_changed = c["tracking_sha256"] != ua["tracking_sha256"]
        changed += tracking_changed
        c_admitted += c["admitted"]
        ua_admitted += ua["admitted"]
        admission_changed += c["admission_sha256"] != ua["admission_sha256"]
        primary_observable = tracking_changed and c["admitted"] and ua["admitted"]
        secondary_observable = tracking_changed and ua["admitted"]
        if primary_observable:
            primary.append(sid)
        if secondary_observable:
            secondary.append(sid)
        rows[sid] = {"n": meta["n"], "baseline_km": meta["baseline_km"],
                     "C": c, "UA": ua,
                     "tracking_changed": tracking_changed,
                     "admission_changed": c["admission_sha256"] != ua["admission_sha256"],
                     "both_frontends_admitted_and_tracking_changed": primary_observable,
                     "UA_admitted_and_tracking_changed": secondary_observable}
    require(dict(strata_counts) == registration["strata_counts"], "Completed roster/stratum denominator differs")
    return {
        "kind": "v4_c_ua_frontend_coverage_probe_result_v1",
        "batch_id": ID,
        "decision": "COMPLETED_NO_PERFORMANCE_CLAIM",
        "truth_opened": False,
        "scoring_performed": False,
        "solver_invoked": False,
        "candidate_or_prediction_output": False,
        "independent_validation": False,
        "roster_count": len(rows),
        "strata_counts": dict(strata_counts),
        "tracking_changed_count": changed,
        "admission_changed_count": admission_changed,
        "C_admitted_count": c_admitted,
        "UA_admitted_count": ua_admitted,
        "primary_engineering_condition_count": len(primary),
        "primary_engineering_condition_scenes": primary,
        "secondary_engineering_condition_count": len(secondary),
        "secondary_engineering_condition_scenes": secondary,
        "rows": rows,
    }


def run_probe():
    registration = _verify_registration(require_empty_outputs=True)
    host_namespaces = pair.executor.namespace_ids()
    _write_once(RUN / "launch.json", {"registration_sha256": digest(REG), "host_namespaces": host_namespaces,
                                      "public_root": registration["public_root"],
                                      "only_public_scene_mounts": True})
    (RUN / "worker").mkdir(mode=0o700)
    summaries = {sid: {} for sid in registration["roster"]}
    execution_order = registration["execution_order"]
    for sid in PILOT_IDS:
        scene = registration["scenes"][sid]
        for front in FRONTS:
            summaries[sid][front] = _run_one(sid, front, registration)
    pilot = _pilot_check(registration, summaries)
    _write_once(RUN / "pilot_check.json", pilot)
    for sid in execution_order:
        if sid in PILOT_IDS:
            continue
        for front in FRONTS:
            summaries[sid][front] = _run_one(sid, front, registration)
    result = _aggregate(registration, summaries)
    result["registration_sha256"] = digest(REG)
    result["pilot_check_sha256"] = digest(RUN / "pilot_check.json")
    _write_once(RUN / "probe_result.json", result)
    outputs = {path.relative_to(RUN).as_posix(): digest(path)
               for path in sorted(RUN.rglob("*")) if path.is_file() and path.name != "coverage_lock.json"}
    lock = {"kind": "v4_c_ua_frontend_coverage_probe_output_lock_v1",
            "registration_sha256": digest(REG), "roster": registration["roster"], "frontends": list(FRONTS),
            "task_count": len(registration["roster"]) * len(FRONTS), "artifact_sha256": outputs}
    _write_once(RUN / "coverage_lock.json", lock)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true", help="Read-only source/input contract check")
    mode.add_argument("--register", action="store_true", help="Create a write-once registration; no worker start")
    mode.add_argument("--run-probe", action="store_true", help="Run the preregistered no-label/no-solver probe")
    mode.add_argument("--verify-registration", action="store_true", help="Read-only check of the registered empty run")
    args = parser.parse_args(argv)
    if args.preflight_only:
        registration = registration_contents()
        print(json.dumps({"decision": "PASS_READ_ONLY_PREFLIGHT_NOT_REGISTERED",
                          "batch_id": ID,
                          "roster_count": len(registration["roster"]),
                          "strata_counts": registration["strata_counts"],
                          "task_count": len(registration["roster"]) * len(FRONTS),
                          "public_manifest_sha256": registration["public_manifest_sha256"],
                          "registration_sha256": _sha_bytes(_json_bytes(registration)),
                          "dataset_independence": registration["dataset_independence"],
                          "solver_invoked": registration["solver_invoked"],
                          "scoring": registration["scoring"]}, ensure_ascii=False, indent=2))
        return 0
    if args.register:
        register()
        return 0
    if args.verify_registration:
        reg = _verify_registration(require_empty_outputs=True)
        print(json.dumps({"decision": "PASS_REGISTERED_EMPTY_PUBLIC_PROBE",
                          "registration_sha256": digest(REG), "roster_count": len(reg["roster"]),
                          "task_count": len(reg["roster"]) * len(FRONTS)}, indent=2))
        return 0
    if args.run_probe:
        run_probe()
        return 0
    return 2


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
