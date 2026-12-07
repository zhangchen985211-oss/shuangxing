"""Preregister and run only the frozen v4 train/control candidate roster."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from dualstar.baselines.g0_v4 import BUDGET_S, METHOD, solver_configuration
from dualstar.io.v4_candidate import K, THRESHOLD, admit_candidate, admission_configuration, canonical_json
from run_v4_tracklets_train import APP_FILES as PARENT_APP
from v4_candidate_artifacts import (ADAPTER, ADAPTER_REG, CONFIG, LOCK_NAME, PROTOCOL, RECEIPT_FILES, REG, ROOT, RUN,
                                    SYNTH, TRACKING, TRACKING_REG, check_hashes, digest, load, require, verify_frozen, write)
from v4_candidate_worker import runtime_versions
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, namespace_ids


WORKER = "scripts/v4_candidate_worker.py"
ADAPTER_VALIDATED = ROOT / "reports/v4_tracklets_validation_20261119.json"
TRACKING_VALIDATED = ROOT / "reports/v4_f0_tracking_validation_20261119.json"
APP_FILES = (*dict.fromkeys(PARENT_APP), WORKER, "scripts/v4_candidate_artifacts.py",
             *(f"dualstar_assoc/dualstar/{p}" for p in ("baselines/g0_v4.py", "io/v4_candidate.py",
                                                      "geometry/objective_v2.py", "geometry/refinement.py")))
SYSTEM_RO = ("/usr", "/lib", "/lib64")
WORKER_TIMEOUT_S = int(BUDGET_S) + 5
MEMORY_BYTES = 2**31
KIND = "v4_train_control_candidate_g0_v1"


def _context(sid):
    return ADAPTER / "scenes" / sid / "payload/result.json", TRACKING / "scenes" / sid / "payload/result.json"


def raw_configuration():
    return {"admission": admission_configuration(), "solver": solver_configuration()}


def _select(receipt):
    [view] = [w for w in receipt["windows"] if w["k"] == K and w["threshold"] == THRESHOLD]
    return view


def _hashes(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def registration_contents():
    synth = load(SYNTH)
    require(synth["status"] == "V4_CANDIDATE_SYNTHETIC_GATES_PASSED" and synth["isolation_verified"] is True,
            "No accepted synthetic or isolation evidence")
    check_hashes(ROOT, synth["artifact_sha256"])
    require(load(CONFIG) == raw_configuration(), "Candidate config changed")
    validation_a, validation_t = load(ADAPTER_VALIDATED), load(TRACKING_VALIDATED)
    require(validation_a["status"] == "TRAIN_ONLY_RAW_TRACKLET_ADAPTATION_VALIDATED_SOLVER_BLOCKED"
            and validation_t["status"] == "TRAIN_ONLY_F0_MONOCULAR_TRACKING_VALIDATED", "Unaccepted parent receipts")
    parents = (ADAPTER_VALIDATED, TRACKING_VALIDATED, ADAPTER_REG, TRACKING_REG, ADAPTER / "audit.json", TRACKING / "audit.json")
    artifacts = _hashes(parents)
    for p, v in ((ADAPTER_REG, validation_a), (TRACKING_REG, validation_t), (ADAPTER / "audit.json", validation_a),
                 (TRACKING / "audit.json", validation_t)):
        rel = str(p.relative_to(ROOT))
        require(artifacts[rel] == v["artifact_sha256"][rel], "Frozen parent changed: " + rel)
    roster = load(ADAPTER_REG)["roster"]
    require(roster == load(TRACKING_REG)["roster"] and Counter(roster.values()) == {6: 5, 8: 7}, "Unexpected roster")
    a_rows, t_rows = ({r["opaque_id"]: r for r in load(p / "audit.json")["sequences"]} for p in (ADAPTER, TRACKING))
    require(a_rows.keys() == t_rows.keys() == roster.keys(), "Parent roster mismatch")
    inputs = {}
    for sid in sorted(roster):
        a, t = _context(sid)
        ar, tr = a_rows[sid], t_rows[sid]
        require(ar["status"] == tr["status"] == "complete" and ar["isolation_verified"] and tr["isolation_verified"]
                and ar["host_replay_verified"] and digest(a) == ar["result_sha256"] and digest(t) == tr["result_sha256"],
                f"Invalid parent scene receipts: {sid}")
        raw, track = load(a), load(t)
        require(raw["opaque_id"] == track["opaque_id"] == sid, f"Parent scene identity differs: {sid}")
        view = _select(raw)
        [window] = [w for w in track["windows"] if w["k"] == K and w["duration_s"] == 32.]
        if view["batch"] is not None:
            flags = view["batch"]["quality_flags"]
            require(flags["selected_exposures"] == window["pairs"] and flags["tracking_result_sha256"] == tr["result_sha256"],
                    f"Parent exposures differ: {sid}")
        inputs[sid] = {"selected_raw_view_sha256": sha256(canonical_json(view)).hexdigest(),
                       "tracking_sha256": tr["result_sha256"], "adapter_sha256": ar["result_sha256"]}
        artifacts.update(_hashes((a, t)))
    artifacts.update(_hashes((SYNTH, CONFIG, PROTOCOL, ROOT / "scripts/run_v4_candidate_train.py", *(ROOT / p for p in APP_FILES))))
    artifacts.update(synth["artifact_sha256"])
    return {"kind": KIND, "role": "train_only_development", "roster": sorted(roster), "inputs": inputs,
            "artifact_sha256": artifacts, "configuration": raw_configuration(), "runtime_versions": runtime_versions(),
            "outputs": list(RECEIPT_FILES), "prediction_schema": METHOD, "eval_protocol_sha256": digest(PROTOCOL),
            "resource_policy": {"workers": 1, "math_threads": 1, "opencv_threads": 1, "wall_timeout_s": WORKER_TIMEOUT_S,
                                "address_space_limit_bytes": MEMORY_BYTES, "solver_wall_budget_s": BUDGET_S},
            "solver_allowlist": {"input": ["/input/<opaque_id>/raw_view.json", "/config.json"], "code": list(APP_FILES),
                                 "system_ro": [*SYSTEM_RO, "/runtime"], "persistent_output": ["/output"], "network": False},
            "evaluator_allowlist": ["frozen public receipts", "same roster only: complete.json",
                                    "same roster only: evaluation_only/{A,B}_truth.npz"],
            "timing_scope": {"front_end": "reuse only: parent wall receipt separately", "worker_wall": "includes launch, receipt load, admission and solver",
                             "solver": "all rank and refinement", "evaluator": "separately measured", "cold_e2e_validated": False}}


def _command(sid, scene):
    require(re.fullmatch(r"S[0-9]{4}", sid) is not None, "Invalid isolated scene")
    bwrap = shutil.which("bwrap")
    require(bwrap is not None and Path("/usr/bin/prlimit").is_file(), "Missing bwrap or prlimit")
    argv = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    for name in SYSTEM_RO:
        argv.extend(("--ro-bind", name, name))
    mounts = [(Path(sys.prefix).resolve(), "/runtime"), (scene / "job.json", "/config.json"),
              (scene / "raw_view.json", f"/input/{sid}/raw_view.json")]
    mounts.extend((ROOT / rel, f"/app/{rel}") for rel in APP_FILES)
    for origin, target in mounts:
        argv.extend(("--ro-bind", str(origin), target))
    argv += ["--bind", str(scene / "payload"), "/output", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--remount-ro", "/", "--chdir", "/app"]
    for key, value in {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc", "PYTHONNOUSERSITE": "1",
                       "PYTHONDONTWRITEBYTECODE": "1", **dict.fromkeys(THREAD_ENV, "1")}.items():
        argv.extend(("--setenv", key, value))
    python = Path(sys.executable).relative_to(sys.prefix)
    return argv + ["/usr/bin/prlimit", f"--as={MEMORY_BYTES}:{MEMORY_BYTES}", "--", f"/runtime/{python}", f"/app/{WORKER}", sid]


def _check_isolation(sid, iso, host_ns):
    mounts = {p: set(options.split(",")) for p, options in iso["mounts"]}
    readonly = {"/", "/config.json", "/runtime", *SYSTEM_RO, *(f"/app/{p}" for p in APP_FILES), f"/input/{sid}/raw_view.json"}
    writable = {"/output", "/tmp", "/proc", "/dev"}
    require(iso["backend"] == "bwrap_unshare_all" and iso["read_only"] == dict.fromkeys(READ_ONLY, True)
            and iso["writable"] == {"/output": True, "/tmp": True}
            and iso["unavailable"] == dict.fromkeys(("/home/DATA", "/eval", f"/input/{sid}/evaluation_only"), True)
            and iso["thread_environment"] == dict.fromkeys(THREAD_ENV, "1")
            and set(iso["namespaces"]) == set(host_ns) == set(NAMESPACES)
            and all(iso["namespaces"][key] != host_ns[key] for key in NAMESPACES)
            and len(mounts) == len(iso["mounts"]) and readonly | writable <= mounts.keys()
            and all("ro" in mounts[p] and "rw" not in mounts[p] for p in readonly)
            and all("rw" in mounts[p] and "ro" not in mounts[p] for p in writable)
            and all(p in readonly | writable or p.startswith("/dev/") for p in mounts), f"Isolation failed: {sid}")


def run_one(sid, scene, view, job, host_ns):
    scene.mkdir(parents=True, exist_ok=False)
    (scene / "payload").mkdir()
    with (scene / "raw_view.json").open("xb") as f:
        f.write(canonical_json(view))
    require(digest(scene / "raw_view.json") == job["selected_raw_view_sha256"], "Staged selected view differs")
    write(scene / "job.json", job)
    start = time.monotonic()
    with (scene / "worker.log").open("xb") as log:
        try:
            proc = subprocess.run(_command(sid, scene), stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=WORKER_TIMEOUT_S, check=False)
            status, code = ("complete" if proc.returncode == 0 else "worker_error"), proc.returncode
        except subprocess.TimeoutExpired:
            status, code = "worker_timeout", None
    wall = time.monotonic() - start
    a, p = scene / "payload/admission.json", scene / "payload/prediction.json"
    decision, prediction = None, None
    host_start = time.monotonic()
    if a.exists():
        admission = load(a)
        _check_isolation(sid, admission["isolation"], host_ns)
        require(admission["scene_id"] == sid and admission["job_sha256"] == digest(scene / "job.json")
                and admission["opencv_threads"] == 1 and admission["thread_pools"]
                and all(x["num_threads"] == 1 for x in admission["thread_pools"]), "Admission receipt binding or thread count differs")
        expected = admit_candidate(view, scene_id=sid, tracking_sha256=job["tracking_sha256"])[1]
        decision = admission["decision"]
        require(decision == expected, f"Admission host replay differs: {sid}")
    if p.exists():
        prediction = load(p)
        require(decision and decision["admitted"] and prediction["scene_id"] == sid and prediction["method"] == METHOD
                and prediction["input_hash"] == decision["raw_batch_sha256"]
                and prediction["confirmation_policy"] == "candidate_only"
                and prediction["state"] in ("candidate_only", "undetermined"), f"Invalid prediction receipt: {sid}")
    require(status != "complete" or decision is not None and decision["admitted"] == (prediction is not None),
            f"Complete worker lacks an expected receipt: {sid}")
    terminal = {"opaque_id": sid, "status": status, "returncode": code, "host_wall_seconds": wall,
                "host_admission_replay_s": time.monotonic() - host_start, "isolation_verified": decision is not None,
                "admitted": decision["admitted"] if decision is not None else None,
                "disposition": status if status != "complete" else (prediction["state"] if prediction else "admission_rejected"),
                "association_state": prediction["state"] if prediction is not None else None}
    write(scene / "terminal.json", terminal)
    return terminal


def run():
    reg = load(REG)
    require(reg == registration_contents(), "Preregistered inputs or code changed")
    host_ns = namespace_ids()
    RUN.mkdir(exist_ok=False)
    write(RUN / "launch.json", {"host_namespaces": host_ns, "registration_sha256": digest(REG)})
    frozen = {}
    for sid in reg["roster"]:
        a, _ = _context(sid)
        require(digest(a) == reg["inputs"][sid]["adapter_sha256"], "Adapter receipt changed")
        view = _select(load(a))
        scene = RUN / "scenes" / sid
        job = {k: reg["inputs"][sid][k] for k in ("selected_raw_view_sha256", "tracking_sha256")}
        job.update(configuration=reg["configuration"], runtime_versions=reg["runtime_versions"])
        terminal = run_one(sid, scene, view, job, host_ns)
        frozen[sid] = {name: digest(scene / name) for name in RECEIPT_FILES if (scene / name).exists()}
        print(sid, terminal["status"], terminal["admitted"], terminal["association_state"], flush=True)
    write(RUN / LOCK_NAME, {"registration_sha256": digest(REG), "roster": reg["roster"], "scene_artifacts": frozen})
    verify_frozen(REG, RUN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "run", "verify"))
    args = parser.parse_args()
    if args.step == "prepare":
        write(REG, registration_contents())
    elif args.step == "run":
        run()
    else:
        verify_frozen(REG, RUN)


if __name__ == "__main__":
    main()
