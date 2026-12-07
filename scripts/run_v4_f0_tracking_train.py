"""Register, execute and read-only verify one bounded v4 train tracking batch."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from dualstar.f0_tracking import TrackingConfig
import run_v4_f0_train as base
from v4_f0_track_worker import frame_indices, track_windows
from v4_f0_worker import file_sha256, namespace_ids, pair_windows, write_json


ROOT = base.ROOT
BASE_REG = ROOT / "reports/20261119_v4_f0_train_v1_registration.json"
BASE_RUN = ROOT / "runs/20261119_v4_f0_train_v1"
BASE_VALIDATION = ROOT / "reports/v4_f0_train_validation_20261119.json"
WORKER = "scripts/v4_f0_track_worker.py"
TRACKING_MODULE = "dualstar/f0_tracking.py"
CODE = (*base.CODE, f"dualstar_assoc/{TRACKING_MODULE}", WORKER,
        "scripts/run_v4_f0_tracking_train.py", "dualstar_assoc/tests/test_v4_f0_tracking.py")
KIND = "v4_train_control_f0_monocular_tracking_v1"
TIMEOUT_S = 90
WORKERS = 4
SCOPE = {**base.SCOPE, "tracking": True, "tracklet_batch": False, "formal_test": False}


def registration_contents():
    old = base.load_registration(BASE_REG)
    validation = base.load(BASE_VALIDATION)
    sources = [BASE_REG, base.public_manifest_path(BASE_REG), BASE_RUN / "audit.json"]
    frozen = {str(p.relative_to(ROOT)): file_sha256(p) for p in sources}
    if any(validation["artifact_sha256"].get(p) != h for p, h in frozen.items()):
        raise ValueError("The frozen v4 detection evidence has changed")
    return {"kind": KIND, "declared_role": "train_only_development", "roster": old["roster"],
            "base_artifact_sha256": frozen, "code_sha256": {p: file_sha256(ROOT / p) for p in CODE},
            "scope": SCOPE, "isolation": "bwrap_required", "wall_timeout_seconds_per_sequence": TIMEOUT_S,
            "max_parallel_workers": WORKERS, "configuration": {"exposures": old["configuration"],
                                                               "tracking": asdict(TrackingConfig())}}


def registered(path):
    reg = base.load(path)
    if reg != registration_contents():
        raise ValueError("v4 tracking registration, source or frozen view changed")
    return reg


def command(bwrap, sid, config, output):
    # Keep the frozen v1 mount contract; add only the tracking module and entry point.
    argv = base.command(bwrap, sid, config, output)
    i = argv.index("--proc")
    argv[i:i] = ["--ro-bind", str(ROOT / "dualstar_assoc" / TRACKING_MODULE), f"/app/dualstar_assoc/{TRACKING_MODULE}",
                 "--ro-bind", str(ROOT / WORKER), f"/app/{WORKER}"]
    argv[-2] = f"/app/{WORKER}"
    return argv


def execute(bwrap, sid, config, scene):
    payload = scene / "payload"
    payload.mkdir(parents=True)
    log_path, result_path = scene / "worker.log", payload / "result.json"
    start = time.monotonic()
    with log_path.open("xb") as log:
        try:
            proc = subprocess.run(command(bwrap, sid, config, payload), stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            status, code = "timeout", None
        else:
            code = proc.returncode
            status = "complete" if code == 0 else "worker_error"
    elapsed = time.monotonic() - start
    write_json(scene / "execution.json", {"status": status, "returncode": code, "host_wall_seconds": elapsed,
                                          "log_sha256": file_sha256(log_path),
                                          "result_sha256": file_sha256(result_path) if result_path.is_file() else None})
    print(f"{sid} {status} {elapsed:.3f}s", flush=True)


def check_payload(sid, result, old, config, config_sha, host_ns, old_payload):
    exposures = config["exposures"]
    iso = result["isolation"]
    required_mounts = {f"/input/{sid}", "/config.json", *(f"/app/dualstar_assoc/{p}" for p in base.MODULES),
                       f"/app/{base.WORKER}", f"/app/{WORKER}", f"/app/dualstar_assoc/{TRACKING_MODULE}"}
    if not required_mounts <= {p for p, options in iso["mounts"] if "ro" in options.split(",")}:
        raise ValueError(f"v4 tracking worker read-only mounts missing: {sid}")
    frames = result["frames"]
    selected = {(cam, i) for cam, indices in frame_indices(result["windows"], exposures, continuous=False) for i in indices}
    selected_frames = [entry for entry in frames if (entry["camera"], entry["frame"]) in selected]
    windows = base.check_result(sid, {**result, "frames": selected_frames}, old, config_sha, host_ns)
    expected = []
    for cam, indices in frame_indices(windows, exposures, continuous=True):
        with np.load(base.VIEW / sid / "algorithm_input" / f"{cam}.npz", allow_pickle=False) as file:
            timestamps = file["timestamps_s"]
            expected.extend((cam, i, float(timestamps[i])) for i in indices)
    if [(e["camera"], e["frame"], e["timestamp_s"]) for e in frames] != expected:
        raise ValueError(f"Missing, duplicated or changed continuous v4 exposure: {sid}")

    def peaks(entries):
        return {(e["camera"], e["frame"], e["timestamp_s"]): e["peaks"] for e in entries}

    if peaks(selected_frames) != peaks(old_payload["frames"]):
        raise ValueError(f"Repeat localization differs from frozen F0 smoke: {sid}")
    if result["variants"] != track_windows(frames, windows, config):
        raise ValueError(f"Tracking replay differs from worker output: {sid}")
    return len(selected_frames)


def variant_stats(variant):
    return {"threshold": variant["threshold"],
            "cameras": {cam: {"tracks": len(result["tracks"]), "stable": sum(t["stable"] for t in result["tracks"]),
                              "events": dict(Counter(e["kind"] for e in result["events"])),
                              "terminal_reasons": dict(Counter(t["end_reason"] for t in result["tracks"]))}
                        for cam, result in variant["tracking"].items()},
            "windows": [{"k": w["k"], "status": w["status"], "reasons": w["reasons"],
                         "a": len(w["cameras"].get("A", {}).get("eligible", ())),
                         "b": len(w["cameras"].get("B", {}).get("eligible", ()))} for w in variant["windows"]]}


def audit(run_dir, reg, registration_sha):
    config_path = run_dir / "config.json"
    config, exposures = reg["configuration"], reg["configuration"]["exposures"]
    launch = base.load(run_dir / "launch.json")
    if base.load(config_path) != config or launch["registration_sha256"] != registration_sha:
        raise ValueError("Tracking output configuration differs from registration")
    config_sha = file_sha256(config_path)
    old = base.load(BASE_REG)
    old_rows = {row["opaque_id"]: row for row in base.load(BASE_RUN / "audit.json")["sequences"]}
    sequences, frames = [], []
    counts = {f"K{k}/{t:g}": Counter() for k in exposures["epochs"] for t in exposures["f0"]["thresholds"]}
    shared_frames = 0
    for sid, n in reg["roster"].items():
        scene = run_dir / "scenes" / sid
        payload = scene / "payload" / "result.json"
        execution = base.load(scene / "execution.json")
        if (payload.is_symlink() or {p.name for p in payload.parent.iterdir()} not in (set(), {"result.json"})
                or execution["result_sha256"] != (file_sha256(payload) if payload.is_file() else None)
                or execution["log_sha256"] != file_sha256(scene / "worker.log")):
            raise ValueError(f"Unexpected tracking artifacts: {sid}")
        row = {"opaque_id": sid, "design_n": n, **execution}
        sequences.append(row)
        if execution["status"] != "complete":
            for counter in counts.values():
                counter["worker_failed"] += 1
            continue
        old_payload = BASE_RUN / "scenes" / sid / "payload" / "result.json"
        if old_rows[sid]["result_sha256"] != file_sha256(old_payload):
            raise ValueError(f"Frozen v4 payload differs from its audit: {sid}")
        result = base.load(payload)
        shared = check_payload(sid, result, old, config, config_sha, launch["host_namespaces"], base.load(old_payload))
        variants = [variant_stats(v) for v in result["variants"]]
        for variant in variants:
            for w in variant["windows"]:
                counts[f"K{w['k']}/{variant['threshold']:g}"][w["status"]] += 1
        frames.extend(result["frames"])
        shared_frames += shared
        row.update(variants=variants, frame_count=len(result["frames"]), shared_frames_identical=shared,
                   isolation_verified=True, worker_peak_rss_kib=result["worker_peak_rss_kib"],
                   worker_elapsed_s=result["worker_elapsed_s"], tracking_elapsed_s=result["tracking_elapsed_s"],
                   versions=result["versions"])
    if any(sum(group.values()) != len(sequences) for group in counts.values()):
        raise ValueError("A v4 tracking window was lost from the denominator")
    return {"kind": KIND, "registration_sha256": registration_sha, "config_sha256": config_sha,
            "sequence_denominator": len(sequences), "f0_frame_count": len(frames),
            "f0_frame_grid": base.frame_stats(frames, exposures["f0"]["thresholds"]),
            "shared_frames_identical_to_smoke": shared_frames, "window_status": counts,
            "scope": reg["scope"], "sequences": sequences}


def run(registration, run_dir):
    reg = registered(registration)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bwrap is required; there is no unisolated fallback")
    run_dir.mkdir()
    config_path = run_dir / "config.json"
    write_json(config_path, reg["configuration"])
    reg_sha = file_sha256(registration)
    write_json(run_dir / "launch.json", {"registration_sha256": reg_sha, "host_namespaces": namespace_ids()})
    with ThreadPoolExecutor(max_workers=WORKERS) as workers:
        futures = [workers.submit(execute, bwrap, sid, config_path, run_dir / "scenes" / sid) for sid in reg["roster"]]
        for future in futures:
            future.result()
    registered(registration)
    summary = audit(run_dir, reg, reg_sha)
    write_json(run_dir / "audit.json", summary)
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
        print(f"Registered continuous-window tracking of {len(reg['roster'])} train sequences")
    elif args.action == "run":
        summary = run(args.registration, args.run_directory)
        if any(row["status"] != "complete" for row in summary["sequences"]):
            sys.exit(1)
    else:
        path = args.registration
        summary = audit(args.run_directory, registered(path), file_sha256(path))
        if summary != base.load(args.run_directory / "audit.json"):
            raise ValueError("v4 tracking audit differs on read-only replay")
        print(f"Replayed {summary['sequence_denominator']} v4 tracking receipts without writes or detector reruns")


if __name__ == "__main__":
    main()
