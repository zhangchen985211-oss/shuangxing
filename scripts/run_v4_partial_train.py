"""Preregister, execute once, and verify v4 partial matching on the original train roster."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import psutil

from dualstar.baselines.v4_partial_unknown import WALL_S
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_partial_candidate import admit_partial
from v4_candidate_artifacts import (
    LOCK_NAME, PROTOCOL, RECEIPT_FILES, REG as BASE_REG, ROOT, RUN as BASE_RUN, TRACKING,
    check_hashes, digest, load, require, verify_frozen, write,
)
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, namespace_ids
from v4_partial_train_verify import check_prediction, finite_nonnegative
from v4_partial_train_worker import METHOD, MEMORY_BYTES, runtime_versions, settings

KIND = "v4_train_control_partial_unknown_single_round_v1"
REG = ROOT / "reports/20261120_v4_partial_unknown_train_v1_registration.json"
RUN = ROOT / "runs/20261120_v4_partial_unknown_train_v1"
PREFLIGHT = ROOT / "reports/v4_partial_train_synthetic_preflight_20261120.json"
PREFLIGHT_AUDIT = "reports/v4_partial_train_synthetic_replay_20261120.json"
PREFLIGHT_LOGS = ("runs/logs/20261120_v4_partial_train_v1_focused_tests.log",
                  "runs/logs/20261120_v4_partial_train_v1_full_tests.log")
CONFIG = ROOT / "configs/v4_partial_unknown_train_v1.json"
WORKER = "scripts/v4_partial_train_worker.py"
SYSTEM_RO = ("/usr", "/lib", "/lib64")
WORKER_TIMEOUT_S = int(WALL_S) + 5
GATE_B1 = "runs/20261120_v4_partial_unknown_synthetic_v1/audit.json"
GATE_B1_SHA = "f4784e7d1eeb10586ead5229916e563df9c9d9a535f70ccb0dfcfa0b840f7a9a"
APP_FILES = (WORKER, "scripts/v4_candidate_artifacts.py", "scripts/v4_f0_worker.py",
             *(f"dualstar_assoc/dualstar/{rel}" for rel in (
                 "__init__.py", "f0.py", "schema.py", "io/__init__.py", "io/v4_reader.py", "io/v4_tracklets.py",
                 "io/v4_candidate.py", "io/v4_partial_candidate.py", "baselines/v4_partial_fixed.py",
                 "baselines/v4_partial_unknown.py", "geometry/__init__.py", "geometry/essential.py", "geometry/objective.py",
                 "geometry/objective_v2.py", "geometry/refinement.py", "search/assignment.py", "search/partial_assignment.py")))
PREFLIGHT_SOURCES = (*APP_FILES, "scripts/run_v4_partial_train.py", "scripts/v4_partial_train_verify.py",
                     "scripts/evaluate_v4_partial_train.py", "scripts/audit_v4_partial_train_preflight.py",
                     "dualstar_assoc/tests/test_v4_partial_train_pipeline.py",
                     "dualstar_assoc/tests/test_v4_partial_unknown.py", "dualstar_assoc/tests/test_v4_candidate.py",
                     "dualstar_assoc/tests/test_v4_tracklets.py", "dualstar_assoc/dualstar/f0_tracking.py",
                     "docs/审查附件/v4部分匹配开发与止损门禁_v1.0.md")
BASE_REG_SHA = "280acee92464816edb8d347cdd41e1e53b5e98540add178b502aa043f51f99ed"
BASE_LOCK_SHA = "3d1c059f6e0b2d18d27f466666cec7295603880b51bd8735def0413a257da9cb"
RANK_REG = ROOT / "reports/20261119_v4_rank_ablation_v1_registration.json"
RANK_RUN = ROOT / "runs/20261119_v4_rank_ablation_v1"
# Score contents/strata are not opened by the launcher. These published digests
# bind evaluation-only inputs without giving even their hashes to the worker.
EVAL_INPUTS = {
    "labels": {"path": "runs/20261119_v4_candidate_g0_v1/evaluation.json",
               "sha256": "3c418c24d9c865e1b2708d91365d537b48d45a7487c7eaf17e5f509e762c94c9"},
    "norm_r2": {"path": "runs/20261119_v4_rank_ablation_v1/evaluation.json",
                "sha256": "6ec91b2dbb49b3ad88552ab93c229a620bb8cedaa9be3bb66fa221f393e2ca15"},
}
COMPARISON = {"primary": "norm_r2_single_five_point_subset", "historical": "G0",
              "scenes": 12, "common_ids": 86, "original_refused_scenes": 5, "original_admitted_scenes": 7,
              "primary_score": {"TP": 40, "FP": 7, "FN": 46, "scene_exact": 4},
              "original_refused": "trial_TP_gt_control_TP_and_trial_TP_gt_trial_FP",
              "original_admitted": "trial_TP_ge_control_TP_and_trial_exact_ge_control_exact_and_trial_FP_le_control_FP",
              "require_all_worker_and_public_replays_valid_no_timeouts_and_resource_failures": True,
              "comparison_scope": "joint_admission_objective_search_effect_train_development_only",
              "max_rounds": 1, "allow_retuning_retry_more_seeds_or_single_frame": False}


def preflight_sources():
    return {rel: digest(ROOT / rel) for rel in PREFLIGHT_SOURCES}


def job_for(reg, sid):
    source = reg["inputs"][sid]
    return {**{k: source[k] for k in ("selected_raw_view_sha256", "tracking_sha256")},
            "configuration": reg["configuration"], "runtime_versions": reg["runtime_versions"]}


def registration_contents():
    synth = load(PREFLIGHT)
    require(synth["status"] == "B2_SYNTHETIC_PIPELINE_PASSED" and synth["source_sha256"] == preflight_sources()
            and synth["runtime_versions"] == runtime_versions() and synth["configuration"] == settings(), "No accepted synthetic preflight")
    require(set(synth["evidence_sha256"]) == {PREFLIGHT_AUDIT, *PREFLIGHT_LOGS}, "Synthetic evidence incomplete")
    check_hashes(ROOT, synth["evidence_sha256"])
    audit = load(ROOT / PREFLIGHT_AUDIT)
    require(audit["status"] == "SYNTHETIC_REPLAY_PASSED" and audit["source_sha256"] == synth["source_sha256"]
            and audit["all_isolated"] and audit["exact_replay_without_timing_or_rss"], "Synthetic replay not passed")
    require(load(CONFIG) == settings() and digest(ROOT / GATE_B1) == GATE_B1_SHA, "B.1 core or trial configuration differs")
    check_hashes(ROOT, load(ROOT / GATE_B1)["artifact_sha256"])
    require(digest(BASE_REG) == BASE_REG_SHA and digest(BASE_RUN / LOCK_NAME) == BASE_LOCK_SHA, "G0 snapshot differs")
    require(digest(RANK_REG) == "a2d85c412735ad49eaa70a34ee4f1b2952037f2f852532e26736db982f29768c"
            and digest(RANK_RUN / LOCK_NAME) == "06e881d7c1d7c75e5dfa1edfc29c77f70a0287cd05682cfc057f7a8ebfd58394", "Rank snapshot differs")
    base, rank = load(BASE_REG), load(RANK_REG)
    check_hashes(ROOT, base["artifact_sha256"])
    check_hashes(ROOT, rank["artifact_sha256"])
    require(digest(RANK_RUN / "norm_r2" / LOCK_NAME) == load(RANK_RUN / LOCK_NAME)["arm_locks"]["norm_r2"],
            "Primary control lock differs")
    roster = base["roster"]
    require(len(roster) == COMPARISON["scenes"] and roster == rank["roster"] and runtime_versions() == base["runtime_versions"]
            and base["eval_protocol_sha256"] == rank["eval_protocol_sha256"] == digest(PROTOCOL)
            and rank["arms"]["norm_r2"]["subsets"] == 1 and rank["memory_as_bytes"] == MEMORY_BYTES,
            "Control roster, configuration or runtime differs")
    inputs = {sid: {k: base["inputs"][sid][k] for k in ("selected_raw_view_sha256", "tracking_sha256")} for sid in roster}
    require(inputs == rank["inputs"], "Primary control used different observations")
    for sid in roster:
        # Check the pre-search graph on all pinned public inputs, not against truth or solve results.
        source = BASE_RUN / "scenes" / sid / "raw_view.json"
        require(digest(source) == digest(RANK_RUN / "norm_r2" / "scenes" / sid / "raw_view.json")
                == inputs[sid]["selected_raw_view_sha256"], f"Selected observations differ: {sid}")
        raw = load(source)
        _, decision = admit_partial(raw, scene_id=sid, tracking_sha256=inputs[sid]["tracking_sha256"])
        require("INPUT_INVALID" not in decision["reasons"], f"Invalid registered public view: {sid}")
        track = TRACKING / "scenes" / sid / "payload/result.json"
        require(digest(track) == inputs[sid]["tracking_sha256"], f"Tracking provenance differs: {sid}")
        [window] = [w for w in load(track)["windows"] if w["k"] == 2 and w["duration_s"] == 32.]
        require(window["status"] == "paired" and decision["selected_exposures"] == window["pairs"]
                and all(w["time_a_s"] == w["time_b_s"] == w["target_s"] for w in window["pairs"]), f"Frozen exposure differs: {sid}")
        inputs[sid]["public_admission_sha256"] = sha256(canonical_json(decision)).hexdigest()
    pinned = (BASE_REG, BASE_RUN / LOCK_NAME, RANK_REG,
              RANK_RUN / LOCK_NAME, RANK_RUN / "norm_r2" / LOCK_NAME, CONFIG, PREFLIGHT, ROOT / GATE_B1)
    artifacts = {**base["artifact_sha256"], **rank["artifact_sha256"], **preflight_sources(), **synth["evidence_sha256"],
                 **{str(p.relative_to(ROOT)): digest(p) for p in pinned}}
    return {"kind": KIND, "method": METHOD, "role": "train_control_development_only", "roster": roster, "inputs": inputs,
            "runtime_versions": runtime_versions(), "artifact_sha256": artifacts, "eval_protocol_sha256": digest(PROTOCOL),
            "configuration": settings(), "comparison": COMPARISON, "evaluation_only_inputs": EVAL_INPUTS,
            "resource_policy": {"as_bytes": MEMORY_BYTES, "solver_cooperative_wall_s": WALL_S, "worker_timeout_s": WORKER_TIMEOUT_S,
                                "workers": 1, "math_threads": 1, "opencv_threads": 1, "require_within_wall_limits_for_pass": True,
                                "frozen_norm_r2_solver_wall_s": rank["arms"]["norm_r2"]["configuration"]["solver"]["budget_s"],
                                "frozen_norm_r2_worker_timeout_s": rank["worker_timeout_s"]},
            "worker_allowlist": {"files": ["/config.json", "/input/<opaque_id>/raw_view.json"], "source_code": list(APP_FILES),
                                 "runtime_read_only": ["/runtime", *SYSTEM_RO], "persistent_output": "/output",
                                 "truth_labels_pose_design_n_control_stratum_available": False},
            "timing_scope": "frozen_public_view_reuse_not_cold_images_to_score"}


def _command(sid, scene):
    require(re.fullmatch(r"S[0-9]{4}", sid) is not None, "Invalid isolated scene ID")
    bwrap = shutil.which("bwrap")
    require(bwrap is not None and Path("/usr/bin/prlimit").is_file(), "Missing bwrap or prlimit")
    argv = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    mounts = [(Path(name), name) for name in SYSTEM_RO] + [(Path(sys.prefix).resolve(), "/runtime"),
             (scene / "job.json", "/config.json"), (scene / "raw_view.json", f"/input/{sid}/raw_view.json")]
    mounts += [(ROOT / f, f"/app/{f}") for f in APP_FILES]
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


def _resource(rss):
    require(type(rss) is int and 0 < rss <= MEMORY_BYTES // 1024, "Invalid or excessive worker peak RSS")


def check_receipts(sid, scene, job, host_ns, status, *, expected_admission_sha=None):
    # Run this check with the worker's native numerical thread counts, too.
    from threadpoolctl import threadpool_limits

    require(load(scene / "job.json") == job and digest(scene / "raw_view.json") == job["selected_raw_view_sha256"], "Public job differs")
    with threadpool_limits(limits=1):
        batch, decision = admit_partial(load(scene / "raw_view.json"), scene_id=sid, tracking_sha256=job["tracking_sha256"])
        admission_path, pred_path = (scene / "payload" / f"{name}.json" for name in ("admission", "prediction"))
        admission = load(admission_path) if admission_path.exists() else None
        pred = load(pred_path) if pred_path.exists() else None
        if expected_admission_sha is not None:
            require(sha256(canonical_json(decision)).hexdigest() == expected_admission_sha, "Preregistered public graph differs")
        if admission is not None:
            _check_isolation(sid, admission["isolation"], host_ns)
            pools = admission["thread_pools"]
            require(admission["scene_id"] == sid and admission["job_sha256"] == digest(scene / "job.json")
                    and admission["decision"] == decision and admission["versions"] == job["runtime_versions"], "Admission did not replay")
            require(pools and all(p["num_threads"] == 1 for p in pools) and admission["opencv_threads"] == 1
                    and admission["address_space_rlimit"] == [MEMORY_BYTES, MEMORY_BYTES], "Worker resource contract failed")
            require(all(finite_nonnegative(admission[k]) for k in ("public_load_s", "admission_s")), "Bad worker timing")
            _resource(admission["peak_rss_kib"])
        if pred is not None:
            require(admission is not None and batch is not None, "Prediction without public admission")
            check_prediction(pred, batch, decision, sid)
            require(finite_nonnegative(pred["solver_s"]), "Invalid solver timing")
            _resource(pred["peak_rss_kib"])
        require(status != "complete" or admission is not None and decision["admitted"] == (pred is not None)
                and not any((scene / "payload" / f"{name}.pending").exists() for name in ("admission", "prediction")),
                "Missing or unfinished worker receipt")
    return {"isolation_verified": admission is not None, "resource_verified": admission is not None,
            "admitted": decision["admitted"] if admission is not None else None,
            "solver_timed_out": pred is not None and pred["termination"] == "WALL_TIMEOUT",
            "association_state": pred["state"] if pred is not None else "undetermined" if status == "complete" else None,
            "disposition": status if status != "complete" else pred["state"] if pred is not None else "admission_rejected",
            "validation_error": None}


def _receipt_error(exc, status):
    return {"isolation_verified": False, "resource_verified": False, "admitted": None, "solver_timed_out": None,
            "association_state": None, "disposition": "receipt_invalid" if status == "complete" else status, "validation_error": str(exc)}


def _replay(sid, scene, job, host_ns, status, expected_admission_sha):
    try:
        return check_receipts(sid, scene, job, host_ns, status, expected_admission_sha=expected_admission_sha)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        return _receipt_error(exc, status)


def run_one(sid, scene, raw, job, host_ns, *, expected_admission_sha=None):
    scene.mkdir(parents=True, exist_ok=False)
    (scene / "payload").mkdir()
    with (scene / "raw_view.json").open("xb") as stream:
        stream.write(raw)
    require(digest(scene / "raw_view.json") == job["selected_raw_view_sha256"], "Staged view differs")
    write(scene / "job.json", job)
    start = time.monotonic()
    with (scene / "worker.log").open("xb") as log:
        try:
            proc = subprocess.run(_command(sid, scene), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=WORKER_TIMEOUT_S, check=False)
            status, code = ("complete" if proc.returncode == 0 else "worker_error"), proc.returncode
        except subprocess.TimeoutExpired:
            status, code = "worker_timeout", None
        except (OSError, ValueError) as exc:
            log.write(str(exc).encode())
            status, code = "worker_error", None
    worker_s = time.monotonic() - start
    start = time.monotonic()
    details = _replay(sid, scene, job, host_ns, status, expected_admission_sha)
    terminal = {"opaque_id": sid, "status": status, "returncode": code, "host_wall_seconds": worker_s,
                "public_receipt_replay_s": time.monotonic() - start, **details}
    write(scene / "terminal.json", terminal)
    return terminal


def freeze(reg_path, run, reg):
    frozen = {sid: {name: digest(run / "scenes" / sid / name) for name in RECEIPT_FILES
                    if (run / "scenes" / sid / name).exists()} for sid in reg["roster"]}
    write(run / LOCK_NAME, {"registration_sha256": digest(reg_path), "launch_sha256": digest(run / "launch.json"),
                            "roster": reg["roster"], "scene_artifacts": frozen})


def verify_run(reg_path, run):
    reg, lock = verify_frozen(reg_path, run)
    require(reg["kind"] == KIND and reg["method"] == METHOD and reg["configuration"] == settings()
            and reg["runtime_versions"] == runtime_versions() and set(reg["inputs"]) == set(reg["roster"]) and reg["roster"], "Unsupported registration")
    require(lock["launch_sha256"] == digest(run / "launch.json"), "Launch hash mismatch")
    launch = load(run / "launch.json")
    require(launch["registration_sha256"] == lock["registration_sha256"], "Launch registration binding differs")
    for sid in reg["roster"]:
        scene = run / "scenes" / sid
        term = load(scene / "terminal.json")
        status, code = term["status"], term["returncode"]
        require(term["opaque_id"] == sid and (status == "complete" and type(code) is int and code == 0
                or status == "worker_error" and (code is None or type(code) is int and code != 0)
                or status == "worker_timeout" and code is None)
                and all(finite_nonnegative(term[k]) for k in ("host_wall_seconds", "public_receipt_replay_s")), "Terminal state differs")
        details = _replay(sid, scene, job_for(reg, sid), launch["host_namespaces"], status, reg["inputs"][sid]["public_admission_sha256"])
        require(all(term[k] == v for k, v in details.items()), "Terminal receipt did not replay")
    return reg, lock


def run_once(reg_path, run):
    require(not run.exists(), "The single-round output directory already exists; no retries")
    reg = load(reg_path)
    require(reg == registration_contents(), "Preregistered artifacts or settings changed")
    host, memory = namespace_ids(), psutil.virtual_memory()
    require(memory.available >= MEMORY_BYTES, "Insufficient available RAM for the registered trial")
    # Create the one-use directory before the first worker launch.
    run.mkdir(exist_ok=False)
    reg_sha = digest(reg_path)
    write(run / "launch.json", {"registration_sha256": reg_sha, "host_namespaces": host,
                               "host_resources": {"RAM_total_bytes": memory.total, "RAM_available_bytes": memory.available,
                                                  "CPU_affinity": len(psutil.Process().cpu_affinity()),
                                                  "free_output_bytes": shutil.disk_usage(run).free}})
    for sid in reg["roster"]:
        raw = (BASE_RUN / "scenes" / sid / "raw_view.json").read_bytes()
        term = run_one(sid, run / "scenes" / sid, raw, job_for(reg, sid), host,
                       expected_admission_sha=reg["inputs"][sid]["public_admission_sha256"])
        print(sid, term["status"], term["disposition"], "solver_timeout=" + str(term["solver_timed_out"]), flush=True)
    require(digest(reg_path) == reg_sha, "Registration changed during run")
    freeze(reg_path, run, reg)
    verify_run(reg_path, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "run", "verify"))
    args = parser.parse_args()
    if args.step == "prepare":
        require(not RUN.exists(), "The single-round output directory already exists")
        write(REG, registration_contents())
    elif args.step == "run":
        run_once(REG, RUN)
    else:
        verify_run(REG, RUN)


if __name__ == "__main__":
    main()
