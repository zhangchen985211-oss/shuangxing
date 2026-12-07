"""Lock then score an endpoint-only two-PSF probe on the same used-dev roster."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from tempfile import mkdtemp

import numpy as np

import audit_v4_cu_f0_threshold4_attribution_20261124 as detector
import audit_v4_cu_f0_endpoint_competition_20261124 as competition
from dualstar.evaluation.v4_candidate_metrics import FIELDS, _detections, match_frame, truth_camera
from run_v4_1_dev_preflight import _command
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from audit_v4_1_g2_preflight import scene_view
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_f0_worker import namespace_ids
from v4_cu_f0_doublefit_worker_20261124 import BASE, ENDPOINTS, MEMORY, SIDES, TOY_FILENAME


ROOT, F0_OUT = detector.ROOT, detector.OUT
OUT = ROOT / "runs/20261124_v4_cu_f0_doublefit_endpoint_v1"
TOY_OUT = ROOT / "runs/20261124_v4_cu_f0_psf_toy_v1"
SCREEN = "shuangxing_v4_cu_f0_doublefit_20261124"
WORKER, TOY = "scripts/v4_cu_f0_doublefit_worker_20261124.py", f"scripts/{TOY_FILENAME}"
APP = (WORKER, TOY, "scripts/v4_candidate_artifacts.py", "scripts/v4_f0_worker.py",
       "dualstar_assoc/dualstar/__init__.py", "dualstar_assoc/dualstar/f0.py",
       "dualstar_assoc/dualstar/io/__init__.py", "dualstar_assoc/dualstar/io/v4_reader.py")
WALL_S = 60.


def _register(f0_reg, frozen, scoring):
    toy_reg = detector.rank._locked_json(TOY_OUT / "registration.json",
        "81caa8026a0d27b9ea796ebb7ae003322274c9b531a54930b4c260a371ef9e77")
    toy_report = detector.rank._locked_json(TOY_OUT / "analysis.json",
        "242f4f91fa289015428a34c287aef32b7e5d728843512f3765168ba06e49c7db")
    toy_verified = detector.rank._locked_json(TOY_OUT / "verification.json",
        "29a93a5baede742c2f511dbdefb11043bb3c7b6e7ad079193481a233a78b40e8")
    require(toy_report["artificial_gate_passed"] and toy_verified["score_replayed"]
            and toy_verified["analysis_sha256"] == digest(TOY_OUT / "analysis.json")
            and toy_reg["code_sha256"] == digest(ROOT / TOY), "Toy gate or fixed fit source changed")
    source_names = (*APP, Path(__file__).resolve().relative_to(ROOT).as_posix(), "scripts/audit_v4_1_g2_preflight.py",
                    "scripts/run_v4_1_dev_preflight.py", "scripts/audit_v4_cu_f0_endpoint_competition_20261124.py",
                    "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py", "dualstar_assoc/dualstar/search/assignment.py",
                    "scripts/run_v4_cu_f0_doublefit_screen_20261124.sh")
    return {"scope": "64_endpoint_frames_same_16_used_development_families", "frames": list(ENDPOINTS),
        "source_sha256": {name: digest(ROOT / name) for name in source_names},
        "previous_F0_prediction_sha256": scoring["prediction_lock_sha256"],
        "previous_F0_scoring_sha256": competition.SCORING_LOCK_SHA,
        "toy_registration_sha256": digest(TOY_OUT / "registration.json"), "fit_gate": toy_reg["split_gate"],
        "batches": {batch: {"roster": row["roster"], "refused": row["refused"], "controls": row["controls"],
            "data_id": row["inputs"]["data_id"], "input_files": row["input_files"],
            "array_digests": {sid: result["arrays"] for sid, result in frozen[batch].items()}}
            for batch, row in f0_reg["batches"].items()},
        "plan": {"crop": "11x11 centered on rounded original F0 position", "attempts": "original score>=5 status ok; skip groups with another eligible peak linked within 4px; skip border",
           "parent_guard_px": 1.5, "other_detection_exclusion_px": 1.5, "non_accept": "leave original F0 unchanged",
           "candidate_output": "u/v/status/parent score for endpoint matching only; no bearing or covariance",
           "stage_gate": "at least one full originally missed endpoint group recovered; zero originally matched endpoint losses; zero control splits; no increase in endpoint FP in either batch"},
        "worker_wall_s": WALL_S, "memory_bytes": MEMORY, "native_threads": 1,
        "truth_access_before_prediction_lock": False, "formal_assets_accessed": False,
        "track_or_solver_runs": 0, "release_authorized": False}


def _job(sid, worker, reg):
    return {"opaque_id": sid, "frames": list(ENDPOINTS), "sides": list(SIDES),
            "fit_source_sha256": reg["source_sha256"][TOY],
            "baseline": {side: {str(f["frame"]): f["baseline_5"] for f in worker["frames"]
                         if f["camera"] == side and f["frame"] in ENDPOINTS} for side in SIDES}}


def _check_scene(sid, result, batch_reg, job, job_sha, host):
    iso = result["isolation"]
    require(result["opaque_id"] == sid and result["job_sha256"] == job_sha
            and result["limits"] == [MEMORY, MEMORY] and result["opencv_threads"] == 1
            and result["native_threads"] == [1] and iso["backend"] == "bwrap_unshare_all"
            and host.keys() == iso["namespaces"].keys() and all(host[k] != iso["namespaces"][k] for k in host)
            and all(iso["read_only"].values()) and all(iso["unavailable"].values())
            and result["arrays"] == batch_reg["array_digests"][sid], f"Scene resource/input binding differs: {sid}")
    for side in SIDES:
        frames = result["predictions"][side]
        require(set(frames) == {str(f) for f in ENDPOINTS}, "Unexpected endpoint index")
        for frame, row in frames.items():
            baseline = job["baseline"][side][frame]
            require(row["baseline"] == baseline and row["timestamp_s"] == 2. * int(frame), "Baseline/frame changed")
            accepted = {a["source_detection"] for a in row["attempts"] if a["accepted"]}
            require(all(type(p["source_detection"]) is int and 0 <= p["source_detection"] < len(baseline)
                        and p["accepted"] == (p["reason"] is None) for p in row["attempts"])
                    and [p for p in row["doublefit"] if "doublefit_parent" not in p]
                    == [p for i, p in enumerate(baseline) if i not in accepted]
                    and sorted(p["doublefit_parent"] for p in row["doublefit"] if "doublefit_parent" in p)
                    == sorted(2 * list(accepted)), "Failed fit did not fall back or accepted split was incomplete")


def _checkpoint(batch, sid, reg, job, saved, folder):
    attempt = saved["attempt"]
    job_path = folder / "job.json"
    require(re.fullmatch(r"attempt-[a-z0-9_]+", attempt) and saved["job_sha256"] == digest(job_path)
            and load(job_path) == job and saved["registration_sha256"] == digest(OUT / "registration.json")
            and 0 < saved["wall_s"] < WALL_S, "Invalid endpoint checkpoint")
    check_hashes(folder / attempt, {"payload/result.json": saved["result_sha256"], "worker.log": saved["worker_log_sha256"]})
    result = load(folder / attempt / "payload/result.json")
    _check_scene(sid, result, reg["batches"][batch], job, saved["job_sha256"], saved["host_namespaces"])
    return result


def _scene(batch, sid, source, reg, original, *, predict):
    folder = OUT / "worker" / batch / sid
    checkpoint = folder / "checkpoint.json"
    job = _job(sid, original, reg)
    if not checkpoint.is_file():
        require(predict, "Scoring cannot execute missing double-fit predictions")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        job_path = folder / "job.json"
        _save_atomic(job_path, job)
        attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
        output, log = attempt / "payload", attempt / "worker.log"
        output.mkdir()
        batch_reg = reg["batches"][batch]
        files = batch_reg["input_files"][sid]
        scene = scene_view(source[1], sid, files)
        host = namespace_ids()
        command = _command(WORKER, APP, job_path, output, scene=scene)
        started = time.monotonic()
        with log.open("xb") as stream:
            rc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=WALL_S, check=False).returncode
        require(rc == 0, f"Double-fit worker failed: {batch}/{sid}, see {log}")
        path = output / "result.json"
        _check_scene(sid, load(path), batch_reg, job, digest(job_path), host)
        scene_view(source[1], sid, files)
        wall = time.monotonic() - started
        require(wall < WALL_S, "Endpoint worker and validation exceeded budget")
        _save_atomic(checkpoint, {"attempt": attempt.name, "job_sha256": digest(job_path),
            "registration_sha256": digest(OUT / "registration.json"), "result_sha256": digest(path),
            "worker_log_sha256": digest(log), "wall_s": wall, "host_namespaces": host})
        print(f"DOUBLEFIT_PREDICT {batch}/{sid} 4 endpoint frames wall_s={wall:.3f}", flush=True)
    return digest(checkpoint), _checkpoint(batch, sid, reg, job, load(checkpoint), folder)


def _score_frame(side, frame, worker, true, saved):
    truth = true.geometry[frame]
    require(worker["timestamp_s"] == true.time_s[frame], "Exposure/label time changed")
    detections = _detections({"peaks": worker["baseline"]}, BASE), _detections({"peaks": worker["doublefit"]}, BASE)
    before, after = (match_frame(d, truth) for d in detections)
    require([{"detection": i, "target_id": t, "pixel_error": e} for i, (t, e) in before.items()] == saved,
            "Original endpoint match did not replay exactly")
    a, b = ({t for t, _ in m.values()} for m in (before, after))
    counts = [{"TP": len(m), "FP": len(d) - len(m), "FN": len(truth) - len(m)}
              for m, d in zip((before, after), detections, strict=True)]
    return {"camera": side, "frame": frame, "baseline": counts[0], "doublefit": counts[1], "recovered": sorted(b-a),
            "lost": sorted(a-b), "attempts": len(worker["attempts"]),
            "splits": sum(p["accepted"] for p in worker["attempts"])}


def _score(opened, reg, predictions, scoring, mode, gate):
    earlier = F0_OUT / "label_access/score"
    check_hashes(earlier, scoring["score_contact_sha256"])
    allowed = load(F0_OUT / "scoring_registration.json")["allowed_truth_paths"]
    focus = detector.rank._locked_json(detector.ENDPOINT_PATH, detector.ENDPOINT_SHA)["cases"]
    contact_path = OUT / "label_access" / mode
    contact_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    report, contacts = {}, {}
    for batch, (source, _) in opened.items():
        row = reg["batches"][batch]
        data = ROOT / "data/v4_fresh_dev" / row["data_id"] / "payload"
        rows = []
        for sid in row["roster"]:
            idx = source[2]["roster"].index(sid)
            original = {(r["camera"], r["frame"]): r["matches"] for r in source[3]["rows"]["C"][idx]["score"]["detections"]}
            for side in SIDES:
                rel = f"private_truth/{sid}/{side}_truth.npz"
                require(rel in allowed[batch], "Label not registered for endpoint score")
                name = f"{batch}_{sid}_{side}_truth"
                prior = load(earlier / f"{name}.json")
                require((prior["batch"], prior["opaque_id"], prior["camera"]) == (batch, sid, side), "Label identity differs")
                path, expected = data / rel, prior["truth_sha256"]
                check_hashes(OUT, gate)
                contacts[f"{name}.json"] = competition._receipt(contact_path, name, {"batch": batch, "opaque_id": sid,
                    "camera": side, "truth_sha256": expected, "gate_sha256": gate})
                require(digest(path) == expected, "Used-dev truth hash mismatch")
                with np.load(path, allow_pickle=False) as archive:
                    true = truth_camera({k: archive[k] for k in FIELDS})
                require(digest(path) == expected, "Used-dev truth changed during endpoint read")
                for j in ENDPOINTS:
                    p = predictions[batch][sid]["predictions"][side][str(j)]
                    rows.append({"opaque_id": sid, **_score_frame(side, j, p, true, original[side, j])})
        recovered = {(r["opaque_id"], r["camera"], r["frame"], t) for r in rows for t in r["recovered"]}
        needed = {sid: {(sid, t["camera"], j, t["target_id"]) for t in focus[batch][sid] for j in t["missing_endpoints"]}
                  for sid in row["refused"]}
        misses = set().union(*needed.values())
        require(len(misses) == 9 and len(rows) == 32, "Locked endpoint analysis denominator changed")
        report[batch] = {"families": len(row["roster"]), "frames": len(rows), "missed_endpoints": len(misses),
            "scored": {arm: {k: sum(r[arm][k] for r in rows) for k in ("TP", "FP", "FN")} for arm in ("baseline", "doublefit")},
            "missed_endpoints_recovered": len(misses & recovered), "originally_matched_lost": sum(len(r["lost"]) for r in rows),
            "all_missed_endpoints_recovered_in": [sid for sid, keys in needed.items() if keys <= recovered],
            "control_splits": sum(r["splits"] for r in rows if r["opaque_id"] in row["controls"].values()),
            "attempts": sum(r["attempts"] for r in rows), "accepted_splits": sum(r["splits"] for r in rows), "rows": rows}
    require(len(contacts) == 32 and set(contacts) == {p.name for p in contact_path.glob("*.json")}, "Truth contact roster differs")
    reasons = []
    if not any(r["all_missed_endpoints_recovered_in"] for r in report.values()):
        reasons.append("no_original_refusal_with_all_recorded_missing_endpoints_recovered")
    for batch, r in report.items():
        if r["originally_matched_lost"]:
            reasons.append(f"{batch}_original_endpoint_match_lost")
        if r["control_splits"]:
            reasons.append(f"{batch}_original_exact_control_split")
        if r["scored"]["doublefit"]["FP"] > r["scored"]["baseline"]["FP"]:
            reasons.append(f"{batch}_endpoint_fp_increased")
    check_hashes(OUT, gate)
    return {"gate_sha256": gate, "batches": report, "endpoint_gate_passed": not reasons, "stop_reasons": reasons,
            "scope": "used_dev_endpoints_not_track_admission_or_scene_exact", "formal_assets_accessed": False,
            "association_solver_runs": 0, "raw_images_read_by_scorer": False, "truth_read_after_prediction_lock": True}, contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "score", "verify"))
    args = parser.parse_args()
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == detector.PYTHON,
            "Use the registered double-fit screen and existing shuangxing environment")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scoring = detector.rank._locked_json(F0_OUT / "scoring_lock.json", competition.SCORING_LOCK_SHA)
        detector.rank._locked_json(F0_OUT / "verification.json", competition.VERIFICATION_SHA)
        check_hashes(F0_OUT, {"scoring_registration.json": scoring["scoring_registration_sha256"],
                              "predictions_frozen.json": scoring["prediction_lock_sha256"]})
        opened, f0_reg, frozen = detector.load_frozen()
        reg = _register(f0_reg, frozen, scoring)
        reg_path, lock_path = OUT / "registration.json", OUT / "predictions_frozen.json"
        if args.mode == "predict":
            _save_atomic(reg_path, reg)
        else:
            require(load(reg_path) == reg and lock_path.is_file(), "Endpoint registration/lock unavailable or differs")
        reg_sha = digest(reg_path)
        cases, predictions = {}, {}
        for batch, (source, _) in opened.items():
            cases[batch], predictions[batch] = {}, {}
            for sid in reg["batches"][batch]["roster"]:
                cases[batch][sid], predictions[batch][sid] = _scene(batch, sid, source, reg, frozen[batch][sid],
                                                                   predict=args.mode == "predict")
        document = {"registration_sha256": reg_sha, "cases": cases, "frames": 64}
        if args.mode == "predict":
            _save_atomic(lock_path, document)
            print(f"DOUBLEFIT_ENDPOINT_PREDICTION_LOCK sha256={digest(lock_path)}", flush=True)
            return
        require(load(lock_path) == document, "Endpoint prediction lock differs")
        gate = {reg_path.name: reg_sha, lock_path.name: digest(lock_path)}
        output = OUT / "analysis.json"
        if args.mode == "verify":
            prior = load(OUT / "scoring_lock.json")
            require(prior["analysis_sha256"] == digest(output) and prior["gate_sha256"] == gate, "Prior score lock differs")
            check_hashes(OUT / "label_access/score", prior["label_contact_sha256"])
        report, contacts = _score(opened, reg, predictions, scoring, args.mode, gate)
        if args.mode == "score":
            _save_atomic(output, report)
        else:
            require(load(output) == report, "Double-fit scores did not replay")
        _save_atomic(OUT / ("scoring_lock.json" if args.mode == "score" else "verification.json"),
                     {"analysis_sha256": digest(output), "gate_sha256": gate, "label_contact_sha256": contacts,
                      "exact_replay": args.mode == "verify"})
        print(f"DOUBLEFIT_{args.mode.upper()} sha256={digest(output)} gate={report['endpoint_gate_passed']} stop={report['stop_reasons']}", flush=True)
        for batch, result in report["batches"].items():
            print(batch, {k: v for k, v in result.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
