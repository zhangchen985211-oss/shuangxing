"""Register, run and verify the raw TrackletBatch gate on frozen v4 train receipts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import run_v4_f0_train as base
from dualstar.io.v4_reader import sequence_id
from dualstar.io.v4_tracklets import POLICY_UNSET, PROTOCOL
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, file_sha256, namespace_ids, write_json
from v4_tracklets_worker import adapt_files


ROOT = base.ROOT
PARENT_REG = ROOT / "reports/20261119_v4_f0_tracking_v1_registration.json"
PARENT_RUN = ROOT / "runs/20261119_v4_f0_tracking_v1"
PARENT_VALIDATION = ROOT / "reports/v4_f0_tracking_validation_20261119.json"
F0_REG = ROOT / "reports/20261119_v4_f0_train_v1_registration.json"
PARENT_KIND = "v4_train_control_f0_monocular_tracking_v1"
KIND = "v4_train_control_raw_tracklet_batch_v1"
WORKER = "scripts/v4_tracklets_worker.py"
APP_FILES = (base.WORKER, WORKER, *(f"dualstar_assoc/{p}" for p in base.MODULES),
             *(f"dualstar_assoc/dualstar/{p}" for p in ("schema.py", "io/v4_tracklets.py", "geometry/__init__.py",
                                                        "geometry/essential.py", "geometry/objective.py")))
CODE = (*APP_FILES, "scripts/run_v4_f0_train.py", "scripts/run_v4_tracklets_train.py",
        "dualstar_assoc/tests/test_v4_tracklets.py")
TIMEOUT_S = 30
WORKERS = 4
SYSTEM_RO = ("/usr", "/lib", "/lib64", "/runtime")
SCOPE = {**base.SCOPE, "tracklet_batch": True, "detector_rerun": False, "tracking_rerun": False,
         "image_reads": False, "calibration": False, "formal_test": False, "solver_calls": 0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_paths(sid):
    sequence_id(sid)
    return {"tracking": PARENT_RUN / "scenes" / sid / "payload/result.json",
            "camera": base.VIEW / sid / "algorithm_input/camera.json"}


def digest_file(path):
    require(path.is_file() and path.resolve() == path, f"Expected a regular file on the registered path: {path}")
    return file_sha256(path)


def parent_rows():
    rows = base.load(PARENT_RUN / "audit.json")["sequences"]
    result = {sequence_id(row["opaque_id"]): row for row in rows}
    require(len(result) == len(rows), "Duplicate v4 parent sequence receipt")
    return result


def registration_contents():
    validation = base.load(PARENT_VALIDATION)
    require(validation["status"] == "TRAIN_ONLY_F0_MONOCULAR_TRACKING_VALIDATED"
            and validation["usage_status"] == "development", "Missing accepted train-only tracking evidence")
    parents = {}
    for path in (PARENT_REG, *(PARENT_RUN / p for p in ("config.json", "launch.json", "audit.json"))):
        rel, digest = str(path.relative_to(ROOT)), digest_file(path)
        require(validation["artifact_sha256"].get(rel) == digest, f"Frozen parent evidence changed: {rel}")
        parents[rel] = digest
    validation_rel = str(PARENT_VALIDATION.relative_to(ROOT))
    parents[validation_rel] = digest_file(PARENT_VALIDATION)
    parent = base.load(PARENT_REG)
    f0_rel, f0_sha = str(F0_REG.relative_to(ROOT)), digest_file(F0_REG)
    require(parent["base_artifact_sha256"].get(f0_rel) == f0_sha, "Frozen F0 registration changed")
    parents[f0_rel] = f0_sha
    f0 = base.load(F0_REG)
    roster = parent["roster"]
    require(parent["kind"] == PARENT_KIND and f0["kind"] == base.RUN_KIND
            and parent["declared_role"] == f0["declared_role"] == "train_only_development"
            and roster == f0["roster"] and Counter(roster.values()) == {6: 5, 8: 7}
            and len(roster) == validation["sequence_denominator"], "Unexpected train/control roster")
    exposures = parent["configuration"]["exposures"]
    require(exposures == f0["configuration"], "Parent exposure policies differ")
    rows = parent_rows()
    require(rows.keys() == roster.keys(), "Parent coverage differs from roster")
    inputs = {}
    for sid, n in roster.items():
        row, paths = rows[sid], source_paths(sid)
        require(row["status"] == "complete" and row["isolation_verified"] is True and row["design_n"] == n,
                f"Parent tracking receipt is not accepted: {sid}")
        inputs[sid] = {f"{key}_sha256": digest_file(path) for key, path in paths.items()}
        require(inputs[sid]["tracking_sha256"] == row["result_sha256"], f"Frozen tracking payload changed: {sid}")
        camera_rel = str(paths["camera"].relative_to(base.VIEW))
        require(inputs[sid]["camera_sha256"] == f0["public_file_sha256"].get(camera_rel),
                f"Frozen public camera changed: {sid}")
    return {"kind": KIND, "declared_role": "train_only_development", "roster": roster,
            "parent_artifact_sha256": parents, "input_sha256": inputs,
            "code_sha256": {p: digest_file(ROOT / p) for p in CODE}, "scope": SCOPE,
            "configuration": {"primary_duration_s": exposures["primary_duration_s"],
                              "epochs": exposures["epochs"], "thresholds": exposures["f0"]["thresholds"]},
            "batch_protocol": PROTOCOL, "quality_policy": POLICY_UNSET,
            "isolation": "bwrap_required_exact_file_mounts", "wall_timeout_seconds_per_sequence": TIMEOUT_S,
            "max_parallel_workers": WORKERS}


def registered(path):
    sha = digest_file(path)
    reg = base.load(path)
    require(reg == registration_contents() and sha == digest_file(path), "v4 adapter registration or inputs changed")
    return reg, sha


def command(bwrap, sid, job, output, sources):
    sequence_id(sid)
    python = Path(sys.executable).relative_to(sys.prefix)
    argv = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user",
            "--cap-drop", "ALL", "--clearenv"]
    for name in SYSTEM_RO[:-1]:
        argv += ["--ro-bind", name, name]
    argv += ["--ro-bind", str(Path(sys.prefix).resolve()), "/runtime", "--ro-bind", str(job), "/config.json"]
    for name in ("camera", "tracking"):
        argv += ["--ro-bind", str(sources[name]), f"/input/{sid}/{name}.json"]
    for rel in APP_FILES:
        argv += ["--ro-bind", str(ROOT / rel), f"/app/{rel}"]
    argv += ["--bind", str(output), "/output", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--remount-ro", "/", "--chdir", "/app"]
    for key, value in {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc",
                       "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                       **dict.fromkeys(THREAD_ENV, "1")}.items():
        argv += ["--setenv", key, value]
    return argv + [f"/runtime/{python}", f"/app/{WORKER}", sid]


def execute(bwrap, sid, job, scene):
    payload = scene / "payload"
    payload.mkdir(parents=True)
    job_path, log_path, result = scene / "job.json", scene / "worker.log", payload / "result.json"
    write_json(job_path, job)
    start = time.monotonic()
    with log_path.open("xb") as log:
        try:
            proc = subprocess.run(command(bwrap, sid, job_path, payload, source_paths(sid)), stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            status, code = "timeout", None
        else:
            code = proc.returncode
            status = "complete" if code == 0 else "worker_error"
    elapsed = time.monotonic() - start
    write_json(scene / "execution.json", {"status": status, "returncode": code, "host_wall_seconds": elapsed,
                                          "job_sha256": digest_file(job_path), "log_sha256": digest_file(log_path),
                                          "result_sha256": digest_file(result) if result.exists() else None})
    print(f"{sid} {status} {elapsed:.3f}s", flush=True)


def check_isolation(sid, iso, host_ns):
    ro = {"/", "/config.json", *SYSTEM_RO, *(f"/app/{p}" for p in APP_FILES),
          *(f"/input/{sid}/{p}.json" for p in ("camera", "tracking"))}
    rw = {"/output", "/tmp", "/proc", "/dev"}
    mounts = {path: set(options.split(",")) for path, options in iso["mounts"]}
    require(iso["backend"] == "bwrap_unshare_all"
            and iso["read_only"] == dict.fromkeys(READ_ONLY, True)
            and iso["writable"] == {"/output": True, "/tmp": True}
            and iso["unavailable"] == dict.fromkeys(("/home/DATA", "/eval", f"/input/{sid}/evaluation_only"), True)
            and iso["thread_environment"] == dict.fromkeys(THREAD_ENV, "1")
            and set(host_ns) == set(iso["namespaces"]) == set(NAMESPACES)
            and all(re.fullmatch(fr"{key}:\[\d+\]", iso["namespaces"][key])
                    and iso["namespaces"][key] != host_ns[key] for key in NAMESPACES)
            and len(mounts) == len(iso["mounts"]) and ro | rw <= mounts.keys()
            and all("ro" in mounts[p] and "rw" not in mounts[p] for p in ro)
            and all("rw" in mounts[p] and "ro" not in mounts[p] for p in rw)
            and all(p in ro | rw or p.startswith("/dev/") for p in mounts),
            f"Unexpected v4 adapter mount, namespace or thread environment: {sid}")


def check_payload(sid, result, job_sha, job, host_ns, sources):
    require(result["opaque_id"] == sid and result["job_sha256"] == job_sha, f"Wrong v4 adapter job: {sid}")
    check_isolation(sid, result["isolation"], host_ns)
    require(result["thread_pools"] and all(p["num_threads"] == 1 for p in result["thread_pools"]),
            f"Unexpected v4 adapter thread pools: {sid}")
    expected = adapt_files(sid, sources["tracking"], sources["camera"], job)
    require(result["windows"] == expected, f"v4 adapter output differs on host replay: {sid}")
    return expected


def cell(k, threshold):
    return f"K{k}/{threshold:g}"


def audit(run_dir, reg, registration_sha):
    launch = base.load(run_dir / "launch.json")
    require(launch["registration_sha256"] == registration_sha, "Adapter registration digest differs")
    cfg, parents = reg["configuration"], parent_rows()
    scene_root = run_dir / "scenes"
    require({p.name for p in scene_root.iterdir()} == reg["roster"].keys(), "Unexpected adapter output roster")
    grid = {cell(k, t): {"status_counts": Counter(), "structural_reasons": Counter(), "quality_reasons": Counter(),
                        "batches_constructed": 0, "valid_observation_cells": 0, "solver_ready": 0}
            for k in cfg["epochs"] for t in cfg["thresholds"]}
    sequences, quarantine = [], []
    for sid, n in reg["roster"].items():
        scene = scene_root / sid
        payload = scene / "payload/result.json"
        job_path, exec_path = scene / "job.json", scene / "execution.json"
        job = {**reg["input_sha256"][sid], "configuration": cfg}
        require(exec_path.is_file() and exec_path.resolve() == exec_path, f"Missing adapter execution receipt: {sid}")
        execution = base.load(exec_path)
        status, code = execution["status"], execution["returncode"]
        expected_return = (status == "complete" and type(code) is int and code == 0
                           or status == "worker_error" and type(code) is int and code != 0
                           or status == "timeout" and code is None)
        require(scene.resolve() == scene and payload.parent.resolve() == payload.parent
                and {p.name for p in scene.iterdir()} == {"execution.json", "job.json", "payload", "worker.log"}
                and {p.name for p in payload.parent.iterdir()} in (set(), {"result.json"})
                and not payload.is_symlink() and expected_return
                and base.load(job_path) == job and execution["job_sha256"] == digest_file(job_path)
                and execution["log_sha256"] == digest_file(scene / "worker.log")
                and execution["result_sha256"] == (digest_file(payload) if payload.exists() else None),
                f"Unexpected v4 adapter artifacts: {sid}")
        row = {"opaque_id": sid, "design_n": n, **execution}
        sequences.append(row)
        if status != "complete":
            for counts in grid.values():
                counts["status_counts"]["worker_failed"] += 1
            continue
        result = base.load(payload)
        windows = check_payload(sid, result, execution["job_sha256"], job, launch["host_namespaces"], source_paths(sid))
        old = {cell(w["k"], v["threshold"]): w for v in parents[sid]["variants"] for w in v["windows"]}
        require(len(windows) == len(grid) and {cell(w["k"], w["threshold"]) for w in windows} == grid.keys() == old.keys(),
                f"Unexpected v4 adapter window grid: {sid}")
        row.update(isolation_verified=True, host_replay_verified=True, versions=result["versions"], windows=[])
        for w in windows:
            key = cell(w["k"], w["threshold"])
            counts, batch, parent = grid[key], w["batch"], old[key]
            if w["status"] == "input_invalid":
                quarantine.append({"opaque_id": sid, "k": w["k"], "threshold": w["threshold"],
                                   "reason": "INPUT_INVALID", "detail": w["detail"], **reg["input_sha256"][sid]})
            else:
                require(set(parent["reasons"]) <= set(w["structural_reasons"]) and
                        (w["status"] == "blocked_by_quality_policy") == (parent["status"] == "complete_public_tracks"),
                        f"v4 adapter disposition differs from accepted tracking handoff: {sid}/{key}")
            require(w["solver_ready"] is False and (batch is None or POLICY_UNSET in w["quality_reasons"]),
                    f"Raw v4 batch bypassed the quality gate: {sid}/{key}")
            counts["status_counts"][w["status"]] += 1
            counts["structural_reasons"].update(w["structural_reasons"])
            counts["quality_reasons"].update(w["quality_reasons"])
            counts["batches_constructed"] += batch is not None
            counts["valid_observation_cells"] += w.get("diagnostics", {}).get("valid_observations", 0)
            row["windows"].append({**{k: v for k, v in w.items() if k != "batch"},
                                   "batch_sha256": batch["input_hash"] if batch else None})
    require(all(sum(group["status_counts"].values()) == len(sequences) for group in grid.values()),
            "A v4 adapter window was lost from the denominator")
    return {"kind": KIND, "registration_sha256": registration_sha, "sequence_denominator": len(sequences),
            "scope": reg["scope"], "window_grid": grid, "quarantined_windows": len(quarantine),
            "sequences": sequences}, quarantine


def quarantine_jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def run(registration, run_dir):
    reg, reg_sha = registered(registration)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bwrap is required; there is no unisolated fallback")
    run_dir.mkdir()
    write_json(run_dir / "launch.json", {"registration_sha256": reg_sha, "host_namespaces": namespace_ids()})
    with ThreadPoolExecutor(max_workers=WORKERS) as workers:
        futures = [workers.submit(execute, bwrap, sid, {**reg["input_sha256"][sid], "configuration": reg["configuration"]},
                                  run_dir / "scenes" / sid) for sid in reg["roster"]]
        for future in futures:
            future.result()
    require(registered(registration) == (reg, reg_sha), "Registration changed during v4 adaptation")
    summary, quarantine = audit(run_dir, reg, reg_sha)
    with (run_dir / "quarantine.jsonl").open("x", encoding="utf-8") as stream:
        stream.write(quarantine_jsonl(quarantine))
    write_json(run_dir / "audit.json", summary)
    return summary


def verify(registration, run_dir):
    reg, reg_sha = registered(registration)
    summary, quarantine = audit(run_dir, reg, reg_sha)
    require(summary == base.load(run_dir / "audit.json")
            and quarantine_jsonl(quarantine) == (run_dir / "quarantine.jsonl").read_text(encoding="utf-8"),
            "v4 adapter audit differs on read-only replay")
    print(f"Replayed {summary['sequence_denominator']} frozen v4 adapter sequence receipts without writes")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("registration", type=lambda p: Path(p).absolute())
    parser.add_argument("run_directory", type=lambda p: Path(p).absolute(), nargs="?")
    args = parser.parse_args()
    if (args.action == "prepare") != (args.run_directory is None):
        parser.error("run directory is required for run/verify only")
    if args.action == "prepare":
        reg = registration_contents()
        write_json(args.registration, reg)
        print(f"Registered raw v4 adaptation of {len(reg['roster'])} frozen train sequences")
    elif args.action == "run":
        summary = run(args.registration, args.run_directory)
        if summary["quarantined_windows"] or any(row["status"] != "complete" for row in summary["sequences"]):
            sys.exit(1)
    else:
        verify(args.registration, args.run_directory)


if __name__ == "__main__":
    main()
