"""Test whether restoring just the endpoint peaks changes frozen v4 admission."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp
import time

import audit_v4_cu_f0_doublefit_20261124 as endpoint
from audit_v4_1_g2_preflight import scene_view
from dualstar.io.v4_reader import _camera
from run_v4_1_dev_preflight import _command
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_f0_worker import namespace_ids


ROOT, RANK = endpoint.ROOT, endpoint.detector.rank
OUT = ROOT / "runs/20261124_v4_cu_f0_doublefit_tracking_v1"
SCREEN = "shuangxing_v4_cu_f0_doublefit_tracking_20261124"
WORKER = "scripts/v4_cu_f0_doublefit_tracking_worker_20261124.py"
APP = (*endpoint.APP, WORKER, "scripts/v4_cu_f0_doublefit_localization_20261124.py",
       "scripts/v4_f0_track_worker.py", "dualstar_assoc/dualstar/f0_tracking.py")
END_LOCK = {"analysis.json": "8926c6c52c4a575cfa0591747dca27b325a8d865035c4235b77a44b7159bfb50",
            "verification.json": "a9d515a4dd48af6bb2ffb54839a5e972efd0a33c5c77725502beaabe41dd7b0d",
            "predictions_frozen.json": "6ff087ca67ddbd99a7ff9dce03ebbfa941a884c472b233ca2393e6ec7d3b38e9",
            "registration.json": "7ee72412a8a2f24aa7dd47c3f66e19761211f967e3675116e3df1c0f363b1cc0"}


def _inputs():
    check_hashes(endpoint.OUT, END_LOCK)
    score = load(endpoint.OUT / "analysis.json")
    verified = load(endpoint.OUT / "verification.json")
    require(score["endpoint_gate_passed"] and verified["exact_replay"], "Endpoint gate did not pass")
    opened, f0_reg, frozen = endpoint.detector.load_frozen()
    end_reg = load(endpoint.OUT / "registration.json")
    end_lock = load(endpoint.OUT / "predictions_frozen.json")
    require(end_lock["registration_sha256"] == END_LOCK["registration.json"], "Different endpoint registration")
    names = (*APP, Path(__file__).relative_to(ROOT).as_posix(), "scripts/run_v4_cu_f0_doublefit_tracking_screen_20261124.sh",
             "scripts/v4_1_full_dev_worker.py", "dualstar_assoc/dualstar/io/v4_tracklets.py",
             "dualstar_assoc/dualstar/io/v4_candidate.py")
    reg = {"scope": "endpoint_only_changes_with_original_17_frame_tracker_and_adapter",
           "endpoint_artifacts_sha256": END_LOCK, "source_sha256": {p: digest(ROOT / p) for p in names},
           "batches": {batch: {"roster": row["roster"], "inputs": opened[batch][1]}
                       for batch, row in end_reg["batches"].items()},
           "gate": "one or more gained admissions, none lost; no target identity or full scene claim",
           "interior_frames_changed": False, "formal_assets_accessed": False, "truth_archives_reopened": False,
           "association_solver_runs": 0, "screen_name": SCREEN}
    return opened, end_reg, end_lock, frozen, reg


def _read_checkpoint(folder, ref):
    attempt = ref["attempt"]
    require(re.fullmatch(r"attempt-[a-z0-9_]+", attempt) and 0 < ref["wall_s"] < endpoint.WALL_S, "Invalid checkpoint")
    check_hashes(folder / attempt, {"payload/result.json": ref["result_sha256"], "worker.log": ref["worker_log_sha256"]})
    return load(folder / attempt / "payload/result.json")


def _validate(sid, result, job, job_sha, host, expected_arrays):
    iso = result["isolation"]
    require(result["opaque_id"] == sid and result["job_sha256"] == job_sha and result["arrays"] == expected_arrays
            and result["limits"] == [endpoint.MEMORY]*2 and result["threads"] == [1] and result["opencv_threads"] == 1
            and iso["backend"] == "bwrap_unshare_all" and all(iso["read_only"].values()) and all(iso["unavailable"].values())
            and host.keys() == iso["namespaces"].keys() and all(host[k] != iso["namespaces"][k] for k in host),
            f"Tracking worker input/resources differ: {sid}")
    old, new = job["original"], result["tracking"]
    require(new["opaque_id"] == sid and new["windows"] == old["windows"], "Changed tracking window")
    for a, b in zip(old["frames"], new["frames"], strict=True):
        if a["frame"] not in endpoint.ENDPOINTS:
            require(a == b, "Interior F0 data changed")
            continue
        probe = job["probe"][a["camera"]][str(a["frame"])]
        require({**b, "peaks": a["peaks"]} == a and len(b["peaks"]) == len(probe["doublefit"]), "Changed endpoint metadata")
        for lean, peak in zip(probe["doublefit"], b["peaks"], strict=True):
            if "doublefit_parent" in lean:
                require({**lean, "location": {k: peak["location"][k] for k in ("u", "v")}} == lean
                        and all(peak[k] == lean[k] for k in ("score", "status", "doublefit_parent")), "Split geometry changed")
            else:
                require(peak == lean, "Unsplit peak changed")


def _scene(batch, sid, source, end_reg, end_lock, frozen, reg_sha, *, predict):
    run, public, reg, _, pred_lock, _ = source
    original = RANK._locked_json(run / "C" / sid / "payload/result.json", pred_lock["scene_artifacts"]["C"][sid]["payload/result.json"])
    cfg = reg["jobs"]["C"]
    binding = end_reg["batches"][batch]
    probe_folder = endpoint.OUT / "worker" / batch / sid
    pin = RANK._locked_json(probe_folder / "checkpoint.json", end_lock["cases"][batch][sid])
    probe = endpoint._checkpoint(batch, sid, end_reg, endpoint._job(sid, frozen, end_reg), pin, probe_folder)
    job = {"original": original["tracking"], "probe": probe["predictions"], "config": cfg,
           "fit_sha256": end_reg["source_sha256"][endpoint.TOY]}
    files = binding["input_files"][sid]
    folder = OUT / "worker" / batch / sid
    checkpoint, job_path = folder / "checkpoint.json", folder / "job.json"
    if not checkpoint.is_file():
        require(predict, "Verification cannot run missing tracking workers")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        _save_atomic(job_path, job)
        attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
        output, log = attempt / "payload", attempt / "worker.log"
        output.mkdir()
        scene = scene_view(public, sid, files)
        host = namespace_ids()
        start = time.monotonic()
        with log.open("xb") as stream:
            rc = subprocess.run(_command(WORKER, APP, job_path, output, scene=scene), stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=endpoint.WALL_S, check=False).returncode
        require(rc == 0, f"Tracking worker failed: {batch}/{sid}; see {log}")
        path = output / "result.json"
        _validate(sid, load(path), job, digest(job_path), host, binding["array_digests"][sid])
        elapsed = time.monotonic() - start
        require(elapsed < endpoint.WALL_S, "Tracking worker exceeded wall budget")
        _save_atomic(checkpoint, {"attempt": attempt.name, "job_sha256": digest(job_path), "registration_sha256": reg_sha,
            "result_sha256": digest(path), "worker_log_sha256": digest(log), "wall_s": elapsed, "host_namespaces": host})
    saved = load(checkpoint)
    require(load(job_path) == job and digest(job_path) == saved["job_sha256"] and saved["registration_sha256"] == reg_sha,
            "Tracking checkpoint/source binding changed")
    replay = _read_checkpoint(folder, saved)
    _validate(sid, replay, job, saved["job_sha256"], saved["host_namespaces"], binding["array_digests"][sid])
    relative = f"{sid}/algorithm_input/camera.json"
    require(digest(public / relative) == files[relative], "Public camera calibration changed")
    camera = _camera(public / relative)
    base, old = admitted(job["original"], camera, cfg)
    new, decision = admitted(replay["tracking"], camera, cfg)
    require(old == original["admission"], "Original admission failed exact replay")
    result = {"opaque_id": sid, "baseline_admitted": base is not None, "endpoint_only_admitted": new is not None,
              "baseline_reasons": old["reasons"], "endpoint_only_reasons": decision["reasons"],
              "baseline_complete_tracks": old.get("complete_track_counts"), "endpoint_only_complete_tracks": decision.get("complete_track_counts"),
              "split_endpoint_frames": sum(any(a["accepted"] for a in p["attempts"]) for side in probe["predictions"].values() for p in side.values()),
              "checkpoint_sha256": digest(checkpoint)}
    if predict:
        print(f"DOUBLEFIT_TRACK {batch}/{sid} baseline={base is not None} endpoint_only={new is not None} split_frames={result['split_endpoint_frames']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    mode = parser.parse_args().mode
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == endpoint.detector.PYTHON,
            "Use the dedicated tracking screen and environment")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        opened, end_reg, end_lock, frozen, reg = _inputs()
        registration, path = OUT / "registration.json", OUT / "analysis.json"
        if mode == "run":
            _save_atomic(registration, reg)
        else:
            require(load(registration) == reg, "Tracking registration drifted")
        reg_sha = digest(registration)
        result = {"registration_sha256": reg_sha, "batches": {}, "truth_archives_reopened": False,
                  "formal_assets_accessed": False, "association_solver_runs": 0}
        for batch, (source, _) in opened.items():
            rows = [_scene(batch, sid, source, end_reg, end_lock, frozen[batch][sid], reg_sha, predict=mode == "run")
                    for sid in reg["batches"][batch]["roster"]]
            before = {r["opaque_id"] for r in rows if r["baseline_admitted"]}
            after = {r["opaque_id"] for r in rows if r["endpoint_only_admitted"]}
            result["batches"][batch] = {"baseline_admitted": len(before), "endpoint_only_admitted": len(after),
                "gained": sorted(after-before), "lost": sorted(before-after), "rows": rows}
        batches = result["batches"].values()
        result["admission_screen_passed"] = any(r["gained"] for r in batches) and not any(r["lost"] for r in batches)
        if mode == "run":
            _save_atomic(path, result)
        else:
            require(load(path) == result, "Tracking adapter verification changed")
            _save_atomic(OUT / "verification.json", {"analysis_sha256": digest(path), "registration_sha256": reg_sha,
                         "exact_adapter_replay": True, "worker_predictions_recomputed": False})
        print(f"DOUBLEFIT_TRACKING_{mode.upper()} sha256={digest(path)} gate={result['admission_screen_passed']}", flush=True)
        for batch, r in result["batches"].items():
            print(batch, {k: v for k, v in r.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
