"""Run a no-label, public-only four-combination worker smoke for V4 C/UA factors."""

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
from v4_candidate_artifacts import digest, require

ROOT = pair.ROOT
ID = "20261201_v4_c_ua_factorial_engineering_smoke_v4"
RUN = ROOT / "runs" / ID
WORKER = "scripts/v4_c_ua_factorial_smoke_worker_20261201.py"
APP = tuple(dict.fromkeys((*pair.APP, WORKER)))
PUBLIC = ROOT / "data/v4_fresh_dev/20261126_v4_uf_stratified_v1/payload/anonymous_stage"
SMOKE_RUN = ROOT / "runs/20261201_v4_c_ua_independent_replication_v4/engineering_smoke"
ROSTER = ("S8878", "S6762")  # admitted candidate + UA-front-end refusal control; public inputs only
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


def _snapshot_app():
    for rel in APP:
        source = ROOT / rel
        require(source.is_file() and not source.is_symlink(), f"Missing/invalid smoke source: {rel}")
        dest = RUN / "app" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        require(digest(dest) == digest(source), f"Smoke source snapshot differs: {rel}")
        os.chmod(dest, 0o444)
    for folder, _, _ in os.walk(RUN / "app", topdown=False):
        os.chmod(folder, 0o555)


def _validate(sid, arm, result, expected_input):
    require(result["kind"] == "v4_c_ua_factorial_public_engineering_smoke_v1"
            and result["opaque_id"] == sid and result["arm"] == arm
            and result["frontend_factor"] == ARMS[arm][0]
            and result["solver_factor"] == ARMS[arm][1], "Smoke result identity/factor differs")
    require(result["arrays"] == expected_input["arrays"]
            and result["isolation"]["backend"] == "bwrap_unshare_all"
            and result["isolation"]["unavailable"]["/input/" + sid + "/evaluation_only"] is True
            and result["truth_opened"] is False and result["scoring_performed"] is False,
            "Smoke input, isolation, or no-label receipt differs")
    require(result["resources"]["address_space_limits"] == [2**31, 2**31]
            and result["resources"]["file_size_limits"] == [64 * 2**20, 64 * 2**20]
            and set(result["resources"]["library_threads"]) == {1}
            and result["resources"]["opencv_threads"] == 1,
            "Smoke resource/thread contract differs")
    admitted = result["admission"]["admitted"]
    pred = result["prediction"]
    require((pred is None) == (not admitted), "Smoke prediction/admission handoff differs")
    if pred is not None:
        require(pred["confirmation_policy"] == "candidate_only"
                and pred["state"] in ("candidate_only", "undetermined"), "Invalid smoke output policy")
    return {"status": "passed", "admitted": admitted,
            "terminal": "no_candidate_due_to_refusal" if pred is None else pred["state"],
            "frontend": result["frontend_factor"], "solver": result["solver_factor"],
            "elapsed_s": result["elapsed_s"], "tracking_sha256": result["frontend_receipt"]["tracking_frames_sha256"],
            "arrays_sha256": expected_input["arrays_sha256"]}


def main():
    require(not RUN.exists(), f"Preserve existing run; smoke output path already exists: {RUN}")
    require(PUBLIC.is_dir() and SMOKE_RUN.is_dir(), "Missing fixed public smoke input")
    os.umask(0o077)
    RUN.mkdir(mode=0o700)
    jobs = _job_configs()
    expected_inputs = {}
    src_manifest = json.loads((SMOKE_RUN / "public_manifest.json").read_text(encoding="utf-8"))
    for sid in ROSTER:
        require(sid in src_manifest["scenes"], f"Scene absent from fixed smoke manifest: {sid}")
        files = {rel: sha for rel, sha in src_manifest["files"].items() if rel.startswith(sid + "/")}
        require(set(files) == {f"{sid}/algorithm_input/{name}" for name in ("A.npz", "B.npz", "camera.json")},
                "Unexpected public-only input file roster")
        for rel, expected in files.items():
            require(digest(PUBLIC / rel) == expected, f"Public smoke input changed: {rel}")
        scene = src_manifest["scenes"][sid]
        expected_inputs[sid] = {"arrays": scene["arrays"], "arrays_sha256": sha256(_json_bytes(scene["arrays"])).hexdigest(),
                                "files": files, "n": scene["n"], "baseline_km": scene["baseline_km"]}
    _snapshot_app()
    source_hashes = {rel: digest(ROOT / rel) for rel in APP}
    job_hashes = {}
    for arm, job in jobs.items():
        job_hashes[arm] = _write_once(RUN / f"{arm}_job.json", job)
        (RUN / arm).mkdir(mode=0o700)
    registration = {"kind": "v4_c_ua_factorial_public_engineering_smoke_registration_v4",
                    "batch_id": ID, "release_authorized": False, "output_policy": "candidate_only",
                    "truth_access": False, "scoring": False, "formal_data_modified": False,
                    "roster": list(ROSTER), "arms": {a: {"frontend": f[0], "solver": f[1]} for a, f in ARMS.items()},
                    "inputs": expected_inputs, "app_source_sha256": source_hashes,
                    "job_sha256": job_hashes, "worker": WORKER, "host_runner_sha256": digest(ROOT / "scripts/run_v4_c_ua_factorial_smoke_20261201.py")}
    _write_once(RUN / "smoke_registration.json", registration)
    (RUN / "execution.lock").touch(mode=0o600, exist_ok=False)

    # Run each combination on the two pre-existing public smoke cases, in fixed order.
    summaries = {}
    old_app, old_worker = pair.executor.APP, pair.executor.WORKER
    pair.executor.APP, pair.executor.WORKER = APP, WORKER
    try:
        for sid in ROSTER:
            summaries[sid] = {}
            for arm in ARMS:
                out = RUN / arm / sid / "payload"
                out.mkdir(parents=True, mode=0o700)
                scene_dir = RUN / arm / sid
                input_dir = PUBLIC / sid
                start = time.monotonic()
                deadline = start + pair.executor.WALL
                command = pair.executor._command(arm, RUN, out, input_dir, deadline)
                with (scene_dir / "worker.log").open("xb") as log:
                    try:
                        proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                              timeout=pair.executor.OUTER, check=False)
                        code = proc.returncode
                    except subprocess.TimeoutExpired:
                        code = None
                payload = out / "result.json"
                if code == 0 and payload.is_file():
                    result = json.loads(payload.read_text(encoding="utf-8"))
                    summaries[sid][arm] = _validate(sid, arm, result, expected_inputs[sid])
                    terminal = {"opaque_id": sid, "arm": arm, "status": "smoke_pass",
                                "returncode": code, "payload_sha256": digest(payload),
                                "worker_wall_s": time.monotonic() - start,
                                "summary": summaries[sid][arm]}
                else:
                    terminal = {"opaque_id": sid, "arm": arm, "status": "smoke_fail",
                                "returncode": code, "worker_wall_s": time.monotonic() - start,
                                "log_sha256": digest(scene_dir / "worker.log")}
                    _write_once(scene_dir / "terminal.json", terminal)
                    raise RuntimeError(f"Public engineering smoke failed: {arm}/{sid}; inspect preserved log")
                _write_once(scene_dir / "terminal.json", terminal)
                print(f"{arm}/{sid}: smoke_pass; admitted={summaries[sid][arm]['admitted']}".lower(), flush=True)
    finally:
        pair.executor.APP, pair.executor.WORKER = old_app, old_worker
    report = {"kind": "v4_c_ua_factorial_public_engineering_smoke_result_v4",
              "batch_id": ID, "decision": "ENGINEERING_SMOKE_PASS_NO_PERFORMANCE_CLAIM",
              "truth_opened": False, "scoring_performed": False,
              "formal_data_modified": False, "results": summaries,
              "prediction_locks_modified": False}
    _write_once(RUN / "smoke_result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
