"""Score the frozen two-PSF rule across continuous 17-frame used-dev windows."""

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

import audit_v4_cu_f0_doublefit_20261124 as endpoint
import audit_v4_cu_f0_doublefit_tracking_20261124 as endpoint_tracking
import audit_v4_cu_f0_endpoint_competition_20261124 as competition
import audit_v4_cu_f0_threshold4_attribution_20261124 as detector
from audit_v4_1_g2_preflight import scene_view
from dualstar.evaluation import v4_candidate_metrics as metrics
from dualstar.io.v4_reader import _camera
from run_v4_1_dev_preflight import _command
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_cu_f0_doublefit_full_tracking_worker_20261124 import FRAMES, digest_json, strip_split
from v4_f0_track_worker import track_windows
from v4_f0_worker import namespace_ids


ROOT = endpoint.ROOT
OUT = ROOT / "runs/20261124_v4_cu_f0_doublefit_full_tracking_v1"
ENDPOINT_OUT = endpoint.OUT
TRACK_OUT = endpoint_tracking.OUT
SCREEN = "shuangxing_v4_cu_f0_doublefit_full_tracking_20261124"
WORKER = "scripts/v4_cu_f0_doublefit_full_tracking_worker_20261124.py"
SHELL = "scripts/run_v4_cu_f0_doublefit_full_tracking_screen_20261124.sh"
TOY = f"scripts/{endpoint.TOY_FILENAME}"
APP = (*endpoint.APP, WORKER, "scripts/v4_cu_f0_doublefit_localization_20261124.py",
       "scripts/v4_f0_track_worker.py", "dualstar_assoc/dualstar/f0_tracking.py")
PIN = {
    "endpoint/analysis.json": "8926c6c52c4a575cfa0591747dca27b325a8d865035c4235b77a44b7159bfb50",
    "endpoint/verification.json": "a9d515a4dd48af6bb2ffb54839a5e972efd0a33c5c77725502beaabe41dd7b0d",
    "endpoint/predictions_frozen.json": "6ff087ca67ddbd99a7ff9dce03ebbfa941a884c472b233ca2393e6ec7d3b38e9",
    "endpoint/registration.json": "7ee72412a8a2f24aa7dd47c3f66e19761211f967e3675116e3df1c0f363b1cc0",
    "endpoint/scoring_lock.json": "66e04386d0482a12b9a2dfd64cf3ba71c6c6571fe01951c8ebff8a9a9f41d8c9",
    "endpoint_track/analysis.json": "9a44c6146375270dedd0f38d8f2e725bc03a448824da87eedbd3af05cb4e2cdd",
    "endpoint_track/verification.json": "0a8617f8d4458d28127dc106b632477f441185a9af59ecb9194823679653fc1d",
    "endpoint_track/registration.json": "22aef87f43069fce0e6ece1e98c715cacb13c6afcf8c81ebd80cdcb0cd7134e7",
}
F0_SCORING_SHA = "ef0f5c683961eb9d58df32ae550caa4e5442062aa5dd7f8cc756f391b5ce3511"


def _inputs():
    check_hashes(ENDPOINT_OUT, {k.removeprefix("endpoint/"): v for k, v in PIN.items() if k.startswith("endpoint/")})
    check_hashes(TRACK_OUT, {k.removeprefix("endpoint_track/"): v for k, v in PIN.items() if k.startswith("endpoint_track/")})
    prior_score = load(ENDPOINT_OUT / "scoring_lock.json")
    prior_verify = load(ENDPOINT_OUT / "verification.json")
    require(prior_verify["exact_replay"] and load(ENDPOINT_OUT / "analysis.json")["endpoint_gate_passed"]
            and load(TRACK_OUT / "verification.json")["exact_adapter_replay"]
            and not load(TRACK_OUT / "analysis.json")["admission_screen_passed"], "Endpoint verification or gate differs")
    check_hashes(ENDPOINT_OUT / "label_access/score", prior_score["label_contact_sha256"])
    opened, detector_reg, frozen = detector.load_frozen()
    end_reg = load(ENDPOINT_OUT / "registration.json")
    end_lock = load(ENDPOINT_OUT / "predictions_frozen.json")
    allowed = detector.rank._locked_json(detector.OUT / "scoring_registration.json", F0_SCORING_SHA)["allowed_truth_paths"]
    endpoint_track_reg = load(TRACK_OUT / "registration.json")
    for b, row in detector_reg["batches"].items():
        require(row["roster"] == end_reg["batches"][b]["roster"] == endpoint_track_reg["batches"][b]["roster"]
                and row["input_files"] == end_reg["batches"][b]["input_files"]
                and set(allowed[b]) == {f"private_truth/{sid}/{s}_truth.npz" for sid in row["roster"] for s in endpoint.SIDES},
                "Continuous roster differs from the verified endpoint roster")
    source_names = (*APP, SHELL, Path(__file__).relative_to(ROOT).as_posix(),
                    "scripts/audit_v4_cu_f0_doublefit_20261124.py",
                    "scripts/audit_v4_cu_f0_doublefit_tracking_20261124.py",
                    "scripts/audit_v4_cu_f0_endpoint_competition_20261124.py",
                    "scripts/audit_v4_1_g2_preflight.py", "scripts/run_v4_1_dev_preflight.py",
                    "scripts/run_v4_cl_uniform_refit_20261124.py", "scripts/v4_1_full_dev_worker.py",
                    "dualstar_assoc/dualstar/io/v4_candidate.py", "dualstar_assoc/dualstar/io/v4_tracklets.py",
                    "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py", "dualstar_assoc/dualstar/search/assignment.py")
    registration = {
        "scope": "same_16_used_dev_families_all_17_continuous_frames_both_cameras",
        "endpoint_artifacts_sha256": PIN, "f0_scoring_reg_sha256": F0_SCORING_SHA,
        "source_sha256": {p: digest(ROOT / p) for p in source_names},
        "batches": {b: {"inputs": opened[b][1], "roster": row["roster"],
                         "controls": sorted(row["controls"].values()), "persistent_refusals": row["refused"],
                         "input_files": row["input_files"],
                         "array_digests": end_reg["batches"][b]["array_digests"]}
                    for b, row in detector_reg["batches"].items()},
        "frames": list(FRAMES), "frame_count_per_camera": len(FRAMES), "f0_threshold": endpoint.BASE,
        "fit_rule": "same endpoint fit/veto on every original isolated status-ok score>=5 peak",
        "tracker_and_adapter": "unchanged original v4 17-frame tracker and admission adapter",
        "identity_rule": "original 95% matched identity purity and matching IDs at both endpoints; one admitted track per common ID in both cameras",
        "decision_gate": "at least one gained admission with full common-ID coverage; no gained admission with invalid coverage, no lost admission; controls keep TP, FP and full identity coverage",
        "worker_wall_s": endpoint.WALL_S, "memory_bytes": endpoint.MEMORY, "native_threads": 1,
        "formal_assets_accessed": False, "truth_archives_reopened_before_prediction_lock": False,
        "association_solver_runs": 0, "release_authorized": False, "screen_name": SCREEN,
    }
    sources = {batch: source for batch, (source, _) in opened.items()}
    return sources, end_reg, end_lock, frozen, registration, allowed, prior_score


def _job(batch, sid, source, end_reg, end_lock, frozen):
    run, _, reg, _, pred_lock, _ = source
    original_path = run / "C" / sid / "payload/result.json"
    expected = pred_lock["scene_artifacts"]["C"][sid]["payload/result.json"]
    original_result = detector.rank._locked_json(original_path, expected)
    original = original_result["tracking"]
    endpoint_folder = ENDPOINT_OUT / "worker" / batch / sid
    endpoint_checkpoint = detector.rank._locked_json(endpoint_folder / "checkpoint.json", end_lock["cases"][batch][sid])
    endpoint_job = endpoint._job(sid, frozen[batch][sid], end_reg)
    endpoint_result = endpoint._checkpoint(batch, sid, end_reg, endpoint_job, endpoint_checkpoint, endpoint_folder)
    binding = end_reg["batches"][batch]
    return {"opaque_id": sid, "original": original, "config": reg["jobs"]["C"],
            "fit_sha256": end_reg["source_sha256"][TOY], "expected_arrays": binding["array_digests"][sid],
            "endpoint_probes": endpoint_result["predictions"]}, binding["input_files"][sid], original_result["admission"]


def _run_worker(batch, sid, source, files, job, registration_sha, *, predict):
    folder = OUT / "worker" / batch / sid
    job_path, checkpoint = folder / "job.json", folder / "checkpoint.json"
    if not checkpoint.exists():
        require(predict, "Full-window prediction checkpoint missing")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        _save_atomic(job_path, job)
        attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
        output, log = attempt / "payload", attempt / "worker.log"
        output.mkdir()
        scene = scene_view(source[1], sid, files)
        host = namespace_ids()
        started = time.monotonic()
        with log.open("xb") as stream:
            rc = subprocess.run(_command(WORKER, APP, job_path, output, scene=scene), stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=endpoint.WALL_S, check=False).returncode
        require(rc == 0, f"Full-window worker failed for {batch}/{sid}, see {log}")
        result_path = output / "result.json"
        result = load(result_path)
        _validate_worker(sid, result, job, digest(job_path), host, job["expected_arrays"])
        scene_view(source[1], sid, files)
        elapsed = time.monotonic() - started
        require(elapsed < endpoint.WALL_S, "Full-window fit and validation exceeded per-scene budget")
        _save_atomic(checkpoint, {"attempt": attempt.name, "job_sha256": digest(job_path),
                    "registration_sha256": registration_sha, "result_sha256": digest(result_path),
                    "worker_log_sha256": digest(log), "wall_s": elapsed, "host_namespaces": host})
        print(f"DOUBLEFIT_FULL_PREDICT {batch}/{sid} wall_s={elapsed:.3f}", flush=True)
    saved = load(checkpoint)
    require(load(job_path) == job and saved["registration_sha256"] == registration_sha
            and saved["job_sha256"] == digest(job_path) and 0 < saved["wall_s"] < endpoint.WALL_S,
            "Full-window checkpoint binding changed")
    attempt = saved["attempt"]
    require(re.fullmatch(r"attempt-[a-z0-9_]+", attempt) is not None, "Invalid full-window attempt")
    check_hashes(folder / attempt, {"payload/result.json": saved["result_sha256"], "worker.log": saved["worker_log_sha256"]})
    result = load(folder / attempt / "payload/result.json")
    _validate_worker(sid, result, job, saved["job_sha256"], saved["host_namespaces"], job["expected_arrays"])
    return digest(checkpoint), result, saved["wall_s"]


def _check_frame(base, current, receipt):
    require({**current, "peaks": base["peaks"]} == base and
            (receipt["camera"], receipt["frame"]) == (base["camera"], base["frame"]), "Original frame provenance changed")
    attempts = receipt["attempts"]
    parents = [a["source_detection"] for a in attempts]
    old, new = base["peaks"], current["peaks"]
    require(len(parents) == len(set(parents)) and all(type(p) is int and 0 <= p < len(old) for p in parents),
            "Invalid doublefit parent indices")
    accepted = {a["source_detection"] for a in attempts if a["accepted"]}
    require(len(new) == len(old) + len(accepted), "Wrong split peak count")
    index = 0
    for j, peak in enumerate(old):
        if j not in accepted:
            require(new[index] == peak, "Unsplit F0 peak changed")
            index += 1
            continue
        for p in new[index:index + 2]:
            require(p["doublefit_parent"] == j and p["status"] == peak["status"] == "ok"
                    and p["score"] == peak["score"] >= endpoint.BASE, "Invalid split provenance")
            for field in ("covariance_px2", "covariance_tangent_rad2"):
                cov = np.asarray(p["location"][field], dtype=float)
                require(cov.shape == (2, 2) and np.array_equal(cov, cov.T) and np.linalg.eigvalsh(cov)[0] > 0,
                        "Invalid split covariance")
        index += 2


def _validate_worker(sid, result, job, job_sha, host, expected_arrays):
    iso = result["isolation"]
    require(result["opaque_id"] == sid and result["job_sha256"] == job_sha and result["arrays"] == expected_arrays
            and result["limits"] == [endpoint.MEMORY] * 2 and result["threads"] == [1]
            and result["opencv_threads"] == 1 and iso["backend"] == "bwrap_unshare_all"
            and all(iso["read_only"].values()) and all(iso["unavailable"].values())
            and host.keys() == iso["namespaces"].keys() and all(host[k] != iso["namespaces"][k] for k in host),
            f"Full-window worker isolation or source differs: {sid}")
    original, tracking = job["original"], result["tracking"]
    require({**tracking, "frames": original["frames"], "variants": original["variants"]} == original
            and [(f["camera"], f["frame"]) for f in original["frames"]] == [(s, i) for s in endpoint.SIDES for i in FRAMES],
            "Full-window frame roster changed")
    probes = job["endpoint_probes"]
    for base, current, receipt in zip(original["frames"], tracking["frames"], result["refit_attempts"], strict=True):
        _check_frame(base, current, receipt)
        require(result["baseline_peak_sha256"][base["camera"]][str(base["frame"])] == digest_json(base["peaks"]),
                "Baseline F0 peaks changed")
        if base["frame"] in endpoint.ENDPOINTS:
            probe = probes[base["camera"]][str(base["frame"])]
            require(base["peaks"] == probe["baseline"] and [strip_split(p) for p in current["peaks"]] == probe["doublefit"]
                    and receipt["attempts"] == probe["attempts"],
                    "Continuous endpoint fit differs from its locked precursor")
    require(track_windows(original["frames"], original["windows"], job["config"]) == original["variants"]
            and tracking["variants"] == track_windows(tracking["frames"], tracking["windows"], job["config"]),
            "Continuous tracker replay differs")


def _admission(tracking, camera, config):
    candidate, decision = admitted(tracking, camera, config)
    return {"decision": decision, "ids": {"A": list(candidate.ids_a), "B": list(candidate.ids_b)} if candidate is not None else None,
            "candidate_input_hash": candidate.input_hash if candidate is not None else None}


def _read_truth(batch, sid, data, allowed, gate, contact_dir, prior_contacts):
    truth, hashes = {}, {}
    for side in endpoint.SIDES:
        relative = f"private_truth/{sid}/{side}_truth.npz"
        require(relative in allowed[batch], "Label is outside the consumed-dev allowlist")
        key = f"{batch}_{sid}_{side}_truth"
        prior = detector.rank._locked_json(ENDPOINT_OUT / "label_access/score" / f"{key}.json", prior_contacts[f"{key}.json"])
        require((prior["batch"], prior["opaque_id"], prior["camera"]) == (batch, sid, side), "Prior label contact identity changed")
        check_hashes(OUT, gate)
        expected = prior["truth_sha256"]
        hashes[f"{key}.json"] = competition._receipt(contact_dir, key, {"batch": batch, "opaque_id": sid,
            "camera": side, "truth_sha256": expected, "gate_sha256": gate})
        path = data / relative
        require(digest(path) == expected, "Used-dev truth changed")
        with np.load(path, allow_pickle=False) as archive:
            truth[side] = metrics.truth_camera({k: archive[k] for k in metrics.FIELDS})
        require(digest(path) == expected, "Used-dev truth changed during read")
    require(truth["A"].target_ids == truth["B"].target_ids, "Used-dev truth rosters differ")
    return truth, hashes


def _identity_covered(ids, stable, common):
    labels = [stable.get(tid) for tid in ids]
    return bool(common) and len(labels) == len(common) and set(labels) == common


def _score_arm(tracking, admission, truth, *, original=None):
    source, matches, valid, detections = metrics._frames_and_matches(tracking["frames"], truth, endpoint.BASE)
    selected = metrics._selected(source, tracking["windows"][0]["pairs"])
    require(all(tuple(source[s]) == FRAMES and tuple(selected[s]) == endpoint.ENDPOINTS for s in endpoint.SIDES),
            "Truth-scored continuous windows or endpoints differ")
    common = set.intersection(*(set(truth[s].geometry[i]) for s in endpoint.SIDES for i in selected[s]))
    [variant] = tracking["variants"]
    [handoff] = variant["windows"]
    per_camera, labeled_tracks = {}, {}
    for side in endpoint.SIDES:
        stable, rows, conflicts = metrics._label_tracks(variant["tracking"][side]["tracks"], matches[side], valid[side], selected[side])
        eligible = [row["track_id"] for row in handoff["cameras"][side]["eligible"]]
        if admission["ids"] is not None:
            require(set(eligible) == set(admission["ids"][side]), "Adapter returned different eligible tracks")
        complete = {r["stable_id"] for r in rows if r["track_id"] in stable and r["stable_id"] in common
                    and all(x["target_id"] == r["stable_id"] for x in r["frame_labels"])
                    and [x["frame"] for x in r["frame_labels"]] == list(FRAMES)}
        per_camera[side] = {"stable_common_ids": sorted(common & {stable.get(tid) for tid in eligible}),
            "common_ids_matched_on_all_17_frames_on_one_track": sorted(complete),
            "complete_bijection": _identity_covered(eligible, stable, common),
            "eligible_tracks": len(eligible), "ambiguous_eligible_tracks": sum(tid not in stable for tid in eligible),
            "eligible_track_identity_switches": sum(row["id_switches"] for row in rows if row["track_id"] in eligible),
            "reference_conflicts": len(conflicts),
            "matched_frames_per_common_id": {str(t): [i for i in FRAMES if any(v[0] == t for v in matches[side][i].values())]
                                             for t in sorted(common)}}
        labeled_tracks[side] = rows
    if original is not None:
        require(detections == original["detections"] and labeled_tracks == original["tracks"]
                and sorted(common) == original["common_ids"] and (admission["ids"] is not None) == original["admitted"],
                "Original F0 detection and identity scores did not replay")
    return {"admitted": admission["ids"] is not None, "admission_reasons": admission["decision"]["reasons"],
            "complete_track_counts": admission["decision"].get("complete_track_counts"), "common_ids": sorted(common),
            "fully_covered": all(row["complete_bijection"] for row in per_camera.values()),
            "det": {k: sum(row[k] for row in detections) for k in ("TP", "FP", "FN")}, "cameras": per_camera}


def _summarize(rows):
    old = {r["opaque_id"] for r in rows if r["baseline"]["admitted"]}
    new = {r["opaque_id"] for r in rows if r["doublefit"]["admitted"]}
    gained = new - old
    good = {r["opaque_id"] for r in rows if r["opaque_id"] in gained and r["doublefit"]["fully_covered"]}
    controls = [r for r in rows if r["control"]]
    require(len(controls) == 4 and len(old) == 4 and all(r["baseline"]["fully_covered"] and r["baseline"]["admitted"] for r in controls),
            "Original admission or exact controls changed")
    control_regressions = [r["opaque_id"] for r in controls if r["doublefit"]["det"]["TP"] < r["baseline"]["det"]["TP"]
                           or r["doublefit"]["det"]["FP"] > r["baseline"]["det"]["FP"] or not r["doublefit"]["fully_covered"]]
    return {"families": len(rows), "baseline_admitted": len(old), "doublefit_admitted": len(new),
            "gained_admissions": sorted(gained), "lost_admissions": sorted(old-new),
            "fully_identity_covered_gains": sorted(good), "invalid_new_admissions": sorted(gained-good),
            "control_regressions": sorted(control_regressions),
            "detections": {arm: {k: sum(r[arm]["det"][k] for r in rows) for k in ("TP", "FP", "FN")} for arm in ("baseline", "doublefit")},
            "fits_attempted": sum(r["fits_attempted"] for r in rows), "splits": sum(r["splits"] for r in rows),
            "max_isolated_worker_and_validation_s": max(r["wall_s"] for r in rows), "rows": rows}


def _analyze(predictions, sources, reg, allowed, contact_dir, gate, prior_contacts):
    batches, contacts = {}, {}
    for batch, specification in reg["batches"].items():
        _, _, original_reg, evaluation, _, _ = sources[batch]
        rows = []
        for sid in specification["roster"]:
            data = ROOT / "data/v4_fresh_dev" / specification["inputs"]["data_id"] / "payload"
            truth, access = _read_truth(batch, sid, data, allowed, gate, contact_dir, prior_contacts)
            contacts.update(access)
            item = predictions[batch][sid]
            stored = evaluation["rows"]["C"][original_reg["roster"].index(sid)]["score"]
            base = _score_arm(item["baseline"], item["admission"]["baseline"], truth, original=stored)
            fit = _score_arm(item["tracking"], item["admission"]["doublefit"], truth)
            require(base["common_ids"] == fit["common_ids"], "Common target set changed")
            attempts = [a for frame in item["refit_attempts"] for a in frame["attempts"]]
            rows.append({"opaque_id": sid, "control": sid in specification["controls"], "baseline": base, "doublefit": fit,
                         "fits_attempted": len(attempts), "splits": sum(a["accepted"] for a in attempts), "wall_s": item["wall_s"]})
        batches[batch] = _summarize(rows)
    require(len(contacts) == 32 and set(contacts) == {p.name for p in contact_dir.glob("*.json")}, "Wrong label contact roster")
    checks = ["lost_admissions", "invalid_new_admissions", "control_regressions"]
    stops = [f"{batch}:{key}" for batch, row in batches.items() for key in checks if row[key]]
    if not any(row["fully_identity_covered_gains"] for row in batches.values()):
        stops.append("no_gained_fully_covered_admission")
    check_hashes(OUT, gate)
    return {"gate_sha256": gate, "batches": batches, "full_window_gate_passed": not stops, "stop_reasons": stops,
            "association_solver_runs": 0, "formal_assets_accessed": False, "new_dev_parents": 0,
            "scope": "full_continuous_frontend_tracking_and_identity_only_not_association_or_scene_accuracy",
            "label_access_after_prediction_lock": True}, contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "score", "verify"))
    mode = parser.parse_args().mode
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == detector.PYTHON,
            "Use the dedicated full-window screen and existing shuangxing environment")
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources, end_reg, end_lock, frozen, reg, allowed, previous_score = _inputs()
        reg_path, prediction_path = OUT / "registration.json", OUT / "predictions_frozen.json"
        if mode == "predict":
            _save_atomic(reg_path, reg)
        else:
            require(load(reg_path) == reg and prediction_path.is_file(), "Full-window registration/prediction lock is missing")
        reg_sha = digest(reg_path)
        predictions, checkpoint_hashes, admissions = {}, {}, {}
        for batch, source in sources.items():
            predictions[batch], admissions[batch] = {}, {}
            for sid in reg["batches"][batch]["roster"]:
                job, files, old_decision = _job(batch, sid, source, end_reg, end_lock, frozen)
                checkpoint_hashes[f"{batch}/{sid}"], result, wall = _run_worker(batch, sid, source, files, job, reg_sha, predict=mode == "predict")
                relative = f"{sid}/algorithm_input/camera.json"
                camera_path = source[1] / relative
                require(digest(camera_path) == files[relative], "Public camera calibration changed")
                camera = _camera(camera_path)
                base, fit = (_admission(t, camera, job["config"]) for t in (job["original"], result["tracking"]))
                require(base["decision"] == old_decision, "Old admission did not replay")
                admissions[batch][sid] = {"baseline": base, "doublefit": fit}
                predictions[batch][sid] = {"baseline": job["original"], "tracking": result["tracking"],
                    "refit_attempts": result["refit_attempts"], "wall_s": wall, "admission": admissions[batch][sid]}
        require(len(checkpoint_hashes) == 16, "Wrong full-window roster")
        lock_doc = {"registration_sha256": reg_sha, "scene_checkpoint_sha256": checkpoint_hashes,
                    "admission": admissions, "frames": len(checkpoint_hashes) * len(FRAMES) * 2,
                    "truth_read_before_lock": False}
        if mode == "predict":
            _save_atomic(prediction_path, lock_doc)
            print(f"DOUBLEFIT_FULL_PREDICTION_LOCK sha256={digest(prediction_path)}", flush=True)
            return
        require(load(prediction_path) == lock_doc, "Full-window predictions or public admissions changed")
        gate = {"registration.json": reg_sha, "predictions_frozen.json": digest(prediction_path)}
        label_dir = OUT / "label_access" / mode
        label_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        analysis = OUT / "analysis.json"
        if mode == "verify":
            prior = load(OUT / "scoring_lock.json")
            require(prior["analysis_sha256"] == digest(analysis) and prior["gate_sha256"] == gate, "Full-window score lock changed")
            check_hashes(OUT / "label_access/score", prior["label_contact_sha256"])
        report, contacts = _analyze(predictions, sources, reg, allowed, label_dir, gate, previous_score["label_contact_sha256"])
        if mode == "score":
            _save_atomic(analysis, report)
        else:
            require(load(analysis) == report, "Full-window label or track identity scores did not replay")
        _save_atomic(OUT / ("scoring_lock.json" if mode == "score" else "verification.json"),
                     {"analysis_sha256": digest(analysis), "gate_sha256": gate, "label_contact_sha256": contacts,
                      "exact_replay": mode == "verify", "worker_predictions_recomputed": False})
        print(f"DOUBLEFIT_FULL_{mode.upper()} sha256={digest(analysis)} gate={report['full_window_gate_passed']} stop={report['stop_reasons']}", flush=True)
        for batch, row in report["batches"].items():
            print(batch, {k: v for k, v in row.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
