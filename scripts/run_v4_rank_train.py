"""Register, run and verify the isolated v4 train/control ranking ablation."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from dualstar.baselines.g0_v4_rank import ARMS, configuration
from dualstar.io.v4_candidate import admit_candidate, admission_configuration
from run_v4_candidate_train import APP_FILES as BASE_APP, MEMORY_BYTES, SYSTEM_RO, WORKER_TIMEOUT_S
from v4_candidate_artifacts import (LOCK_NAME, PROTOCOL, RECEIPT_FILES, REG as BASE_REG, ROOT, RUN as BASE_RUN,
                                    digest, load, require, verify_frozen, write)
from v4_candidate_worker import runtime_versions
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, namespace_ids


WORKER = "scripts/v4_rank_train_worker.py"
APP_FILES = (*BASE_APP, WORKER, "dualstar_assoc/dualstar/baselines/g0_v4_rank.py")
KIND = "v4_train_control_rank_ablation_v1"
RUN = ROOT / "runs/20261119_v4_rank_ablation_v1"
REG = ROOT / "reports/20261119_v4_rank_ablation_v1_registration.json"
SEED_RUN = ROOT / "runs/20261119_v4_rank_seed_ablation_v1"
SEED_REG = ROOT / "reports/20261119_v4_rank_seed_ablation_v1_registration.json"
EVAL_NAME = "evaluation.json"
BASE_EVAL_SHA = "3c418c24d9c865e1b2708d91365d537b48d45a7487c7eaf17e5f509e762c94c9"
BASE_REG_SHA = "280acee92464816edb8d347cdd41e1e53b5e98540add178b502aa043f51f99ed"
BASE_LOCK_SHA = "3d1c059f6e0b2d18d27f466666cec7295603880b51bd8735def0413a257da9cb"
SEED_RULE = {"minimum_gain_in_correct_beam_count": 1, "require_complete_no_timeouts_in_all_rank_arms": True,
             "require_exact_linear_control_replay": True, "require_correct_in_beam_but_not_winner": True,
             "selection_order": ["max_correct_in_beam", "max_correct_anonymous_mapping", "min_FP", "norm_e_before_norm_r2"],
             "control_subsets": 1, "experimental_subsets": 4, "refine_seeds": 4,
             "eligibility_scope": "development_only_not_a_release_gate"}


def arm_configuration(arm, subsets):
    return {"arm": arm, "subsets": subsets,
            "configuration": {"admission": admission_configuration(), "solver": configuration(arm, subsets)}}


def job_for(reg, arm, sid):
    return {**reg["inputs"][sid], **reg["arms"][arm], "runtime_versions": reg["runtime_versions"]}


def paths(stage):
    return (REG, RUN) if stage == "rank" else (SEED_REG, SEED_RUN)


def registration_contents(stage):
    require(digest(BASE_REG) == BASE_REG_SHA and digest(BASE_RUN / LOCK_NAME) == BASE_LOCK_SHA, "Baseline snapshot differs")
    baseline, _ = verify_frozen(BASE_REG, BASE_RUN)
    versions = runtime_versions()
    require(versions == baseline["runtime_versions"], "Runtime differs from the frozen control")
    parent_paths = (BASE_REG, BASE_RUN / LOCK_NAME, PROTOCOL)
    if stage == "rank":
        arms = {arm: arm_configuration(arm, 1) for arm in ARMS}
        seed_parent = None
    else:
        rank, _ = verify_stage(REG, RUN)
        score = load(RUN / EVAL_NAME)
        require(rank["seed_rule"] == SEED_RULE and score["status"] == "scored_train_only_rank_ablation"
                and score["prediction_lock_sha256"] == digest(RUN / LOCK_NAME), "Unbound ranking score")
        # Derive the next experiment again from the frozen ranking outputs.
        from evaluate_v4_rank_train import evaluate
        expected = evaluate("rank", REG, RUN)
        require(score == expected and expected["seed_gate"]["selected_arm"] is not None,
                "Ranking has no verified eligible seed ablation")
        selected = expected["seed_gate"]["selected_arm"]
        arms = {"subsets4": arm_configuration(selected, SEED_RULE["experimental_subsets"])}
        parent_paths += (REG, RUN / LOCK_NAME, RUN / EVAL_NAME)
        seed_parent = {"control_arm": selected, "control_prediction_lock_sha256": digest(RUN / selected / LOCK_NAME)}
    sources = (*APP_FILES, "scripts/run_v4_candidate_train.py", "scripts/run_v4_rank_train.py",
               "scripts/evaluate_v4_candidate_train.py", "scripts/evaluate_v4_rank_train.py",
               "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py")
    artifacts = {**baseline["artifact_sha256"], **{rel: digest(ROOT / rel) for rel in sources},
                 **{str(p.relative_to(ROOT)): digest(p) for p in parent_paths}}
    inputs = {sid: {k: v[k] for k in ("selected_raw_view_sha256", "tracking_sha256")}
              for sid, v in baseline["inputs"].items()}
    return {"kind": KIND, "stage": stage, "role": "train_only_development", "roster": baseline["roster"], "inputs": inputs,
            "artifact_sha256": artifacts, "runtime_versions": versions, "arms": arms, "seed_parent": seed_parent,
            "eval_protocol_sha256": baseline["eval_protocol_sha256"], "evaluation_source_sha256": BASE_EVAL_SHA,
            "seed_rule": SEED_RULE, "worker_timeout_s": WORKER_TIMEOUT_S, "memory_as_bytes": MEMORY_BYTES,
            "worker_allowlist": {"input": ["/input/<opaque_id>/raw_view.json", "/config.json"], "code": list(APP_FILES),
                                 "system_ro": [*SYSTEM_RO, "/runtime"], "persistent_output": ["/output"],
                                 "network": False, "threads": 1}}


def _command(sid, scene):
    require(re.fullmatch(r"S[0-9]{4}", sid) is not None, "Invalid anonymous scene")
    bwrap = shutil.which("bwrap")
    require(bwrap is not None and Path("/usr/bin/prlimit").is_file(), "Missing bwrap or prlimit")
    argv = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    mounts = [(name, name) for name in SYSTEM_RO]
    mounts += [(Path(sys.prefix).resolve(), "/runtime"), (scene / "job.json", "/config.json"),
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
            and all(iso["namespaces"][k] != host_ns[k] for k in NAMESPACES)
            and len(mounts) == len(iso["mounts"]) and readonly | writable <= mounts.keys()
            and all("ro" in mounts[p] and "rw" not in mounts[p] for p in readonly)
            and all("rw" in mounts[p] and "ro" not in mounts[p] for p in writable)
            and all(p in readonly | writable or p.startswith("/dev/") for p in mounts), f"Isolation failed: {sid}")


def check_receipts(sid, scene, job, host_ns, status):
    a, p = (scene / f"payload/{name}.json" for name in ("admission", "prediction"))
    decision, pred = None, None
    if a.exists():
        admission = load(a)
        _check_isolation(sid, admission["isolation"], host_ns)
        require(admission["scene_id"] == sid and admission["job_sha256"] == digest(scene / "job.json")
                and admission["opencv_threads"] == 1 and admission["versions"] == job["runtime_versions"]
                and admission["thread_pools"] and all(p["num_threads"] == 1 for p in admission["thread_pools"]),
                f"Admission receipt differs: {sid}")
        decision = admission["decision"]
        require(decision == admit_candidate(load(scene / "raw_view.json"), scene_id=sid, tracking_sha256=job["tracking_sha256"])[1],
                f"Admission host replay differs: {sid}")
    if p.exists():
        pred = load(p)
        cfg = job["configuration"]["solver"]
        require(decision and decision["admitted"] and pred["scene_id"] == sid and pred["method"] == cfg["method"]
                and pred["input_hash"] == decision["raw_batch_sha256"] and pred["objective_version"] == cfg["objective_version"]
                and pred["confirmation_policy"] == "candidate_only" and pred["state"] in ("candidate_only", "undetermined"),
                f"Prediction binding differs: {sid}")
    require(status != "complete" or decision is not None and decision["admitted"] == (pred is not None),
            f"Complete worker lacks expected receipts: {sid}")
    return {"isolation_verified": decision is not None, "admitted": decision["admitted"] if decision is not None else None,
            "disposition": status if status != "complete" else pred["state"] if pred else "admission_rejected",
            "association_state": pred["state"] if pred is not None else None}


def run_one(sid, scene, raw, job, host_ns):
    scene.mkdir(parents=True, exist_ok=False)
    (scene / "payload").mkdir()
    (scene / "raw_view.json").write_bytes(raw)
    require(digest(scene / "raw_view.json") == job["selected_raw_view_sha256"], "Staged raw view differs")
    write(scene / "job.json", job)
    argv = _command(sid, scene)
    start = time.monotonic()
    with (scene / "worker.log").open("xb") as log:
        try:
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=WORKER_TIMEOUT_S, check=False)
            status, code = ("complete" if proc.returncode == 0 else "worker_error"), proc.returncode
        except subprocess.TimeoutExpired:
            status, code = "worker_timeout", None
        except OSError as exc:
            log.write(str(exc).encode())
            status, code = "worker_error", None
    wall = time.monotonic() - start
    start = time.monotonic()
    details = check_receipts(sid, scene, job, host_ns, status)
    terminal = {"opaque_id": sid, "status": status, "returncode": code, "host_wall_seconds": wall,
                "host_admission_replay_s": time.monotonic() - start, **details}
    write(scene / "terminal.json", terminal)
    return terminal


def verify_stage(reg_path, run):
    reg = load(reg_path)
    lock = load(run / LOCK_NAME)
    names = set(reg["arms"])
    require(reg["kind"] == KIND and names and names == lock["arm_locks"].keys()
            and names <= {*ARMS, "subsets4"} and lock["registration_sha256"] == digest(reg_path)
            and lock["launch_sha256"] == digest(run / "launch.json"), "Stage lock mismatch")
    launch = load(run / "launch.json")
    require(launch["registration_sha256"] == lock["registration_sha256"], "Launch binding differs")
    for arm in reg["arms"]:
        require(lock["arm_locks"][arm] == digest(run / arm / LOCK_NAME), f"Arm lock mismatch: {arm}")
        _, a_lock = verify_frozen(reg_path, run / arm)
        require(a_lock["arm"] == arm, "Frozen arm differs")
        for sid in reg["roster"]:
            scene = run / arm / "scenes" / sid
            job, term = job_for(reg, arm, sid), load(scene / "terminal.json")
            require(load(scene / "job.json") == job and term["opaque_id"] == sid, "Frozen job or terminal differs")
            require(all(term[k] == v for k, v in check_receipts(sid, scene, job, launch["host_namespaces"], term["status"]).items()),
                    f"Frozen terminal differs: {arm}/{sid}")
    return reg, lock


def run_stage(stage, reg_path, run):
    reg = load(reg_path)
    require(reg == registration_contents(stage), "Preregistered inputs or code changed")
    host_ns = namespace_ids()
    reg_sha = digest(reg_path)
    run.mkdir(exist_ok=False)
    write(run / "launch.json", {"host_namespaces": host_ns, "registration_sha256": reg_sha})
    locks = {}
    for arm in ARMS if stage == "rank" else ("subsets4",):
        frozen = {}
        for sid in reg["roster"]:
            scene = run / arm / "scenes" / sid
            raw = (BASE_RUN / "scenes" / sid / "raw_view.json").read_bytes()
            term = run_one(sid, scene, raw, job_for(reg, arm, sid), host_ns)
            frozen[sid] = {name: digest(scene / name) for name in RECEIPT_FILES if (scene / name).exists()}
            print(arm, sid, term["status"], term["disposition"], flush=True)
        path = run / arm / LOCK_NAME
        write(path, {"registration_sha256": reg_sha, "roster": reg["roster"], "scene_artifacts": frozen, "arm": arm})
        locks[arm] = digest(path)
    require(digest(reg_path) == reg_sha, "Registration changed during run")
    write(run / LOCK_NAME, {"registration_sha256": reg_sha, "launch_sha256": digest(run / "launch.json"), "arm_locks": locks})
    verify_stage(reg_path, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rank", "seeds"))
    parser.add_argument("step", choices=("prepare", "run", "verify"))
    args = parser.parse_args()
    reg, run = paths(args.stage)
    if args.step == "prepare":
        write(reg, registration_contents(args.stage))
    elif args.step == "run":
        run_stage(args.stage, reg, run)
    else:
        verify_stage(reg, run)


if __name__ == "__main__":
    main()
