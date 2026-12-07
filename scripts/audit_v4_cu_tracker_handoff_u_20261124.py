"""Quantify U association after the one tracker change, using saved detections."""

import argparse
from hashlib import sha256
from pathlib import Path
import fcntl
import os
import subprocess
import sys
from tempfile import mkdtemp
import time

import audit_v4_cu_tracker_admission_20261124 as tracker
from audit_v4_fresh_dev_arms_20261123 import fate, target_mapping
from dualstar.evaluation.v4_candidate_metrics import _detections, _label_tracks
from dualstar.io.v4_candidate import admit_candidate, canonical_json
from dualstar.io.v4_tracklets import adapt_result
from run_v4_1_dev_preflight import _command
from run_v4_cl_uniform_refit_20261124 import APP, _save_atomic, _uniform_receipt
from run_v4_fresh_dev_arms_20261123 import _replay_candidate
from v4_cl_uniform_refit_pilot_scoring import score_from_frozen
from v4_f0_worker import namespace_ids


ROOT, PYTHON, BATCHES, MEMORY = tracker.ROOT, tracker.PYTHON, tracker.BATCHES, tracker.MEMORY
digest, load, require = tracker.digest, tracker.load, tracker.require
OUT = ROOT / "runs/20261124_v4_cu_tracker_handoff_u_v1"
SCREEN = "shuangxing_v4_cu_tracker_handoff_u_20261124"
WORKER = "scripts/v4_cu_tracker_handoff_u_worker.py"
TRACKER_VERIFY_SHA = "7474f6025569705f3f3927ba13e86c435c2c7a8701729fa6ebdeede089fb5c89"
WALL = 60.


def _case_input(source, index, row):
    run, public, reg, evaluation, pred_lock, manifest = source
    sid = row["opaque_id"]
    require(sid == reg["roster"][index] and evaluation["rows"]["U"][index]["terminal"] == "refused",
            "Case was not a frozen U admission refusal")
    c = tracker._locked_json(run / "C" / sid / "payload/result.json",
                             pred_lock["scene_artifacts"]["C"][sid]["payload/result.json"])
    camera_rel = f"{sid}/algorithm_input/camera.json"
    require(digest(public / camera_rel) == manifest["files"][camera_rel], f"Camera receipt changed: {sid}")
    camera = tracker._camera(public / camera_rel)
    job = reg["jobs"]["U"]
    cfg = {**job, "tracking": {**job["tracking"], tracker.CONFIG_KEY: tracker.CONFIGS["accel_00006"]}}
    frozen = c["tracking"]
    tracking = {**frozen, "variants": tracker.track_windows(frozen["frames"], frozen["windows"], cfg)}
    source_sha = sha256(canonical_json(tracking)).hexdigest()
    [view] = adapt_result(tracking, camera, cfg["adapter"], source_sha)
    batch, decision = admit_candidate(view, scene_id=sid, tracking_sha256=source_sha)
    require(batch is not None and batch.input_hash == row["variants"]["accel_00006"]["candidate_input_hash"],
            f"New public candidate input does not match recorded tracker replay: {sid}")
    return tracking, batch, decision, view, source_sha, job["solver"]


def _verified_candidate(output, job_sha, batch, decision, solver):
    pred = output["prediction"]
    require(output["job_sha256"] == job_sha and output["admission"] == decision and output["limits"] == [MEMORY] * 2
            and set(output["threads"]) == {1} and output["isolation"]["backend"] == "bwrap_unshare_all",
            "Invalid public-only solver receipt")
    _replay_candidate(pred, batch, batch, solver["method"])
    extra = pred["diagnostics"]["uniform_refit"]
    _uniform_receipt(pred, {"input_hash": batch.input_hash, "diagnostics": {
        "ranked_beam": pred["diagnostics"]["ranked_beam"], "candidates": extra["baseline_candidates"]}}, "U")
    return ("solver_timeout" if pred["diagnostics"]["timed_out"] else
            "candidate" if pred["state"] == "candidate_only" else "undetermined")


def _solve(folder, case, verify):
    _, batch, decision, view, source_sha, solver = case
    sid = batch.scene_id
    path = folder / "prediction.json"
    case_dir = folder / "input" / sid
    view_path = case_dir / "raw_view.json"
    config_path = folder / "job.json"
    if not verify:
        case_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        _save_atomic(view_path, view)
    require(load(view_path) == view, f"Public input view changed: {sid}")
    job = {"input_hash": batch.input_hash, "view_sha256": digest(view_path),
           "tracking_sha256": source_sha, "solver": solver}
    if not verify:
        _save_atomic(config_path, job)
    require(load(config_path) == job, f"U solver job changed: {sid}")
    job_sha = digest(config_path)
    if path.is_file() or verify:
        return load(path)
    # A killed screen may leave an attempt directory. Each retry uses a new one.
    attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
    output = attempt / "payload"
    output.mkdir()
    start, host = time.monotonic(), namespace_ids()
    stop = start + WALL
    command = _command(WORKER, (*APP, WORKER), config_path, output, scene=case_dir)
    with (attempt / "worker.log").open("xb") as log:
        try:
            completed = subprocess.run([*command, str(stop - 2.)], stdout=log, stderr=subprocess.STDOUT,
                                       timeout=max(.01, stop - time.monotonic()), check=False)
            status = "worker_error" if completed.returncode else "returned"
        except subprocess.TimeoutExpired:
            status = "wall_timeout"
    result = None
    if status == "returned":
        result = load(output / "result.json")
        worker = result["isolation"]["namespaces"]
        require(set(worker) == set(host) and all(host[k] != worker[k] for k in host),
                "Public solver is not isolated from the scorer")
        status = _verified_candidate(result, job_sha, batch, decision, solver)
    elapsed = time.monotonic() - start
    if elapsed >= WALL:
        status = "wall_timeout"
    receipt = {"input_hash": batch.input_hash, "job_sha256": job_sha, "terminal": status,
               "worker_to_host_validation_s": elapsed, "output": result}
    _save_atomic(path, receipt)
    print(f"U_HANDOFF {sid} {status} wall_s={elapsed:.3f}", flush=True)
    return receipt


def _score(case, output, saved_score):
    tracking, batch, decision, _, _, solver = case
    require(output["input_hash"] == batch.input_hash, "Solver receipt is bound to the wrong input")
    term, result = output["terminal"], output["output"]
    if result is not None:
        disposition = _verified_candidate(result, output["job_sha256"], batch, decision, solver)
        require(term in (disposition, "wall_timeout"), "U resolver disposition changed")
    require(term != "candidate" or (result is not None and 0 < output["worker_to_host_validation_s"] < WALL),
            "Accepted U candidate is missing its timely receipt")
    prediction = result["prediction"] if term == "candidate" else None
    public_tracks = tracking["variants"][0]["tracking"]
    scored_tracks = {}
    for side in tracker.SIDES:
        matches = {row["frame"]: {m["detection"]: (m["target_id"], m["pixel_error"]) for m in row["matches"]}
                   for row in saved_score["detections"] if row["camera"] == side}
        valid = {f["frame"]: set(_detections(f, 5.)) for f in tracking["frames"] if f["camera"] == side}
        selected = [getattr(pair, f"frame_{side.lower()}") for pair in batch.exposures]
        _, scored_tracks[side], _ = _label_tracks(public_tracks[side]["tracks"], matches, valid, selected)
    rescored = score_from_frozen({**saved_score, "tracks": scored_tracks}, term, {
        "tracking": tracking, "admission": decision, "prediction": prediction})
    correct, scope = target_mapping(rescored, batch)
    require(scope == "full_common_set", "New tracker handoff does not cover the full common set")
    return {"scene_exact": rescored["scene_exact"], "edges": {k: rescored["edges"][k] for k in ("TP", "FP", "FN")},
            "terminal": term, "worker_to_host_validation_s": output["worker_to_host_validation_s"],
            "fate": fate(term, prediction, correct, scope=scope, scene_exact=rescored["scene_exact"])}


def audit(verify):
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the named screen and shuangxing environment")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tracker_lock = tracker._locked_json(tracker.OUT / "verification.json", TRACKER_VERIFY_SHA)
        study = tracker._locked_json(tracker.OUT / "analysis.json", tracker_lock["analysis_sha256"])
        require(digest(tracker.OUT / "registration.json") == tracker_lock["registration_sha256"]
                == study["registration_sha256"] and tracker_lock["replayed_families"] == 64,
                "Missing verified tracker analysis binding")
        opened = {key: tracker._open_batch(key) for key in BATCHES}
        for source, _ in opened.values():
            require(all(digest(ROOT / name) == source[2]["source_sha256"][name] for name in APP),
                    "Frozen solver sources changed")
        chosen = {key: [row for row in study["cases"][key] if not row["variants"]["baseline"]["adapter_admitted"]
                        and row["variants"]["accel_00006"]["adapter_admitted"]] for key in BATCHES}
        require(all(not study["summaries"][key]["adapter_admitted"]["lost"]
                    and not study["summaries"][key]["both_admitted_input_changed"]
                    and [row["opaque_id"] for row in study["cases"][key]] == opened[key][1]["roster"] for key in BATCHES),
                "All changed cases are not covered by newly admitted scenes")
        registration = {"kind": OUT.name, "tracker_verification_sha256": TRACKER_VERIFY_SHA,
                        "cases": {key: [r["opaque_id"] for r in rows] for key, rows in chosen.items()},
                        "inputs": {key: bound for key, (_, bound) in opened.items()},
                        "worker_sha256": digest(ROOT / WORKER), "driver_sha256": digest(Path(__file__).resolve()),
                        "single_tracking_field": {tracker.CONFIG_KEY: tracker.CONFIGS},
                        "scope": "newly_admitted_only_fixed_U_from_frozen_detections_not_full_frame_timing",
                        "worker_validation_limit_s": WALL, "screen": SCREEN}
        reg_path = OUT / "registration.json"
        if verify:
            require(load(reg_path) == registration, "Handoff experiment registration changed")
        else:
            _save_atomic(reg_path, registration)

        cases, prediction_hashes = {}, {}
        for key, rows in chosen.items():
            source, binding = opened[key]
            for row in rows:
                sid = row["opaque_id"]
                index = binding["roster"].index(sid)
                case = _case_input(source, index, row)
                folder = OUT / "cases" / key / sid
                receipt = _solve(folder, case, verify)
                require(receipt["job_sha256"] == digest(folder / "job.json"), "Prediction job binding changed")
                cases[key, sid] = (case, receipt, source[3]["rows"]["U"][index]["score"])
                prediction_hashes[f"{key}/{sid}"] = digest(folder / "prediction.json")
        prediction_lock = {"registration_sha256": digest(reg_path), "prediction_sha256": prediction_hashes}
        if verify:
            require(load(OUT / "predictions_frozen.json") == prediction_lock, "Handoff prediction lock differs")
        else:
            _save_atomic(OUT / "predictions_frozen.json", prediction_lock)

        scored = {key: {sid: _score(*record) for (b, sid), record in cases.items() if b == key} for key in BATCHES}
        analysis = {"scope": registration["scope"], "prediction_lock_sha256": digest(OUT / "predictions_frozen.json"),
                    "raw_images_opened": False, "truth_archives_opened": False, "formal_assets_accessed": False,
                    "cases": scored}
        path = OUT / "analysis.json"
        if verify:
            require(load(path) == analysis, "Frozen handoff score did not replay")
            _save_atomic(OUT / "verification.json", {"analysis_sha256": digest(path),
                         "prediction_lock_sha256": analysis["prediction_lock_sha256"], "cases": len(cases)})
        else:
            _save_atomic(path, analysis)
        print(f"CU_TRACKER_HANDOFF_U_{'VERIFIED' if verify else 'COMPLETE'} cases={len(cases)} "
              f"exact={sum(r['scene_exact'] for rows in scored.values() for r in rows.values())} sha256={digest(path)}",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    audit(parser.parse_args().mode == "verify")
