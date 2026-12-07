"""Read only registered used-development labels after the F0 detection lock."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import audit_v4_cu_f0_threshold4_attribution_20261124 as detector
from dualstar.evaluation.v4_candidate_metrics import FIELDS, RADIUS, _frames_and_matches, match_frame, truth_camera
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_1_full_dev_worker import TIMESTAMPS
from v4_1_g1_entry_qa import TRUTH_FIELDS
from v4_candidate_artifacts import check_hashes, digest, load, require

ROOT, OUT = detector.ROOT, detector.OUT
BASE, PROBE, SIDES = detector.BASE, detector.PROBE, detector.SIDES
ENDPOINTS = (detector.FRAMES[0], detector.FRAMES[-1])


def _scoring_registration(registration):
    source_files = (Path(__file__).relative_to(ROOT).as_posix(), "scripts/v4_1_g1_entry_qa.py",
                    "scripts/v4_1_full_dev_worker.py", "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
                    "dualstar_assoc/dualstar/search/assignment.py")
    paths = {batch: [f"private_truth/{sid}/{side}_truth.npz" for sid in row["roster"] for side in SIDES]
             for batch, row in registration["batches"].items()}
    return {"role": "post_lock_used_dev_pixel_labels_only", "protocol": registration["scoring_protocol"],
            "detector_registration_sha256": digest(OUT / "registration.json"),
            "prediction_lock_sha256": digest(OUT / "predictions_frozen.json"),
            "source_sha256": {name: digest(ROOT / name) for name in source_files},
            "allowed_truth_paths": paths, "formal_assets_accessed": False, "release_authorized": False}


def _check_gate(scoring, score_sha):
    require(digest(OUT / "registration.json") == scoring["detector_registration_sha256"]
            and digest(OUT / "predictions_frozen.json") == scoring["prediction_lock_sha256"]
            and digest(OUT / "scoring_registration.json") == score_sha,
            "F0 detector or scorer lock changed before reading labels")


def _contact(pass_name, name, payload, scoring, score_sha):
    _check_gate(scoring, score_sha)
    path = OUT / "label_access" / pass_name / f"{name}.json"
    document = {**payload, "pass": pass_name, "scoring_registration_sha256": score_sha,
                "prediction_lock_sha256": scoring["prediction_lock_sha256"]}
    if path.is_file():
        saved = load(path)
        stamp = saved.pop("recorded_at_unix_s", None)
        require(saved == document and type(stamp) in (int, float) and math.isfinite(stamp),
                f"Existing label contact drifted: {name}")
    else:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _save_atomic(path, {**document, "recorded_at_unix_s": time.time()})


def _contact_hashes(pass_name, scoring):
    expected = {f"{batch}_generation_qa.json" for batch in scoring["allowed_truth_paths"]}
    expected.update(f"{batch}_{Path(rel).parent.name}_{Path(rel).stem}.json"
                    for batch, paths in scoring["allowed_truth_paths"].items() for rel in paths)
    root = OUT / "label_access" / pass_name
    require({p.name for p in root.glob("*.json")} == expected, "Incomplete label-contact roster")
    return {name: digest(root / name) for name in sorted(expected)}


def _generation(batch, registration, pass_name, scoring, score_sha):
    row = registration["batches"][batch]
    data = ROOT / "data/v4_fresh_dev" / row["inputs"]["data_id"]
    expected = row["generation"]
    qa_path = data / "private/generation_qa.json"
    _contact(pass_name, f"{batch}_generation_qa", {"batch": batch, "generation_qa_sha256": expected["generation_qa_sha256"]},
             scoring, score_sha)
    qa = detector.rank._locked_json(qa_path, expected["generation_qa_sha256"])
    require(qa["registration_sha256"] == expected["generation_registration_sha256"]
            and qa["anonymous_manifest_sha256"] == expected["anonymous_manifest_sha256"],
            f"Generation QA binding changed: {batch}")
    return data, qa["payload_files"]


def _read_labels(batch, sid, scene, worker, data, files, pass_name, scoring, score_sha):
    cameras = {}
    for side in SIDES:
        relative = f"private_truth/{sid}/{side}_truth.npz"
        require(relative in scoring["allowed_truth_paths"][batch], "Unregistered truth archive")
        expect = files[relative]
        path = data / "payload" / relative
        _contact(pass_name, f"{batch}_{sid}_{side}_truth", {
            "batch": batch, "opaque_id": sid, "camera": side, "truth_sha256": expect}, scoring, score_sha)
        require(digest(path) == expect, f"Development truth hash changed: {batch}/{sid}/{side}")
        with np.load(path, allow_pickle=False) as field_archive:
            require(sorted(field_archive.files) == sorted(TRUTH_FIELDS), "Unexpected development truth fields")
            fields = {k: field_archive[k] for k in FIELDS}
        camera = truth_camera(fields)
        public = worker["arrays"][side]
        visible_pixels = fields["uv_px"][fields["visible_geometry"]]
        require(digest(path) == expect and camera.target_ids == set(range(1, scene["n"] + 1))
                and camera.time_s.tolist() == TIMESTAMPS
                and sha256(np.asarray(camera.time_s, dtype="<f8").tobytes()).hexdigest() == public["timestamps_le_sha256"]
                and np.all((visible_pixels >= -.5) & (visible_pixels < np.array(public["shape"][:0:-1]) - .5)),
                f"Development label frame or pixel convention changed: {batch}/{sid}/{side}")
        cameras[side] = camera
    return cameras


def _within(u, v, point):
    return math.hypot(u - point[0], v - point[1]) <= float(RADIUS)


def _seed_within(peak, point):
    return _within(peak["seed_u"], peak["seed_v"], point)


def _miss_stage(frame, point):
    sites = [peak for peak in frame["pre_nms_ge4"] if _seed_within(peak, point)]
    high_seeds = [peak for peak in sites if peak["score"] >= BASE]
    nearby_kept = [peak for peak in frame["baseline_5"] if _seed_within(peak, point)]
    within = [index for index, peak in enumerate(frame["baseline_5"]) if peak["status"] == "ok"
              and _within(peak["location"]["u"], peak["location"]["v"], point)]
    if within:
        stage = "within_radius_but_unassigned"
    elif not sites:
        stage = "no_local_maximum_at_4"
    elif not high_seeds:
        stage = "threshold_5"
    elif not nearby_kept:
        stage = "nms_at_5"
    elif all(peak["status"] != "ok" for peak in nearby_kept):
        stage = "localization_rejected"
    else:
        stage = "localization_displaced"
    return {"stage": stage, "nearby_pre_nms_scores": [p["score"] for p in sites],
            "nearby_post_nms_5_statuses": [p["status"] for p in nearby_kept],
            "localized_within_radius_at_5": within}


def _frame_map(frames, key):
    return [{"camera": f["camera"], "frame": f["frame"], "timestamp_s": f["timestamp_s"], "peaks": f[key]}
            for f in frames]


def _scene_result(frames, cameras, frozen_score, focus):
    baseline = _frames_and_matches(_frame_map(frames, "baseline_5"), cameras, BASE)[3]
    probe = _frames_and_matches(_frame_map(frames, "probe_4"), cameras, PROBE)[3]
    require(baseline == frozen_score["detections"], "Threshold-5 frame scores did not replay exactly")
    targets = {(r["camera"], r["target_id"]): {**r, "probe_matched_frames": [],
               "probe_unmerged_matched_frames": [], "original_misses": []} for r in focus}
    frame_stats = []
    for frame, b_frame, p_frame in zip(frames, baseline, probe, strict=True):
        side, index = frame["camera"], frame["frame"]
        geometry = cameras[side].geometry[index]
        old = {m["target_id"]: m for m in b_frame["matches"]}
        new = {m["target_id"]: m for m in p_frame["matches"]}
        high_at_4 = [p for p in frame["probe_4"] if p["score"] >= BASE]
        new_merge = sum(not p["flags"]["merged"] and q["flags"]["merged"]
                        for p, q in zip(frame["baseline_5"], high_at_4, strict=True))
        frame_stats.append({"camera": side, "frame": index, "new_high_score_merge_flags": new_merge,
                            "probe_pre_nms": len(frame["pre_nms_ge4"]),
                            "probe_status_counts": dict(Counter(p["status"] for p in frame["probe_4"])),
                            "baseline_5": {k: b_frame[k] for k in ("TP", "FP", "FN")},
                            "probe_4": {k: p_frame[k] for k in ("TP", "FP", "FN")},
                            "originally_matched_lost": sorted(old.keys() - new.keys())})
        for (camera_side, target), row in targets.items():
            if camera_side != side:
                continue
            require((target in old) == (index in row["matched_frames"]), "Endpoint-repeat target replay differs")
            match = new.get(target)
            peak = None if match is None else frame["probe_4"][match["detection"]]
            if peak is not None:
                row["probe_matched_frames"].append(index)
                if not peak["flags"]["merged"]:
                    row["probe_unmerged_matched_frames"].append(index)
            if target in geometry and target not in old:
                row["original_misses"].append({"frame": index, **_miss_stage(frame, geometry[target]),
                    "probe_match": None if peak is None else {"score": peak["score"],
                     "pixel_error": match["pixel_error"], "merged": peak["flags"]["merged"]}})
    return {"frame_stats": frame_stats, "targets": list(targets.values())}


def _totals(cases, *, refused):
    frames = [f for row in cases.values() for f in row["frame_stats"]]
    targets = [t for row in cases.values() for t in row["targets"]]
    misses = [f for t in targets for f in t["original_misses"]]
    return {"families": len(cases), "frames": len(frames),
            **{arm: {k: sum(f[arm][k] for f in frames) for k in ("TP", "FP", "FN")} for arm in ("baseline_5", "probe_4")},
            "previously_matched_lost": sum(len(f["originally_matched_lost"]) for f in frames),
            "new_high_score_merge_flags": sum(f["new_high_score_merge_flags"] for f in frames),
            "focus_target_camera_pairs": len(targets), "focus_matched_frames_5": sum(t["matched_count"] for t in targets),
            "focus_matched_frames_4": sum(len(t["probe_matched_frames"]) for t in targets),
            "focus_missing_endpoint_count": sum(len(t["missing_endpoints"]) for t in targets),
            "focus_missing_endpoints_recovered": sum(f["frame"] in ENDPOINTS and f["probe_match"] is not None for f in misses),
            "focus_missing_endpoints_recovered_unmerged": sum(f["frame"] in ENDPOINTS and f["probe_match"] is not None
                                                              and not f["probe_match"]["merged"] for f in misses),
            "focus_original_miss_stage": dict(Counter(f["stage"] for f in misses)),
            "focus_original_missing_endpoint_stage": dict(Counter(f["stage"] for f in misses if f["frame"] in ENDPOINTS)),
            "refused_families_with_all_focus_endpoints_matched_at_4": (
                [sid for sid, row in cases.items() if row["targets"]
                 and all(set(ENDPOINTS) <= set(t["probe_matched_frames"]) for t in row["targets"])] if refused else [])}


def _analyse(opened, registration, rows, scoring, score_sha, pass_name):
    endpoint = detector.rank._locked_json(detector.ENDPOINT_PATH, detector.ENDPOINT_SHA)
    report = {"scope": "used_synthetic_development_F0_only_no_scene_accuracy_or_independent_validation",
              "scoring_registration_sha256": score_sha, "prediction_lock_sha256": scoring["prediction_lock_sha256"],
              "raw_images_read_by_scorer": False, "truth_read_after_detection_lock": True,
              "formal_assets_accessed": False, "association_solver_runs": 0, "batches": {}}
    for batch, (source, _) in opened.items():
        data, files = _generation(batch, registration, pass_name, scoring, score_sha)
        failed, control = {}, {}
        for sid, worker in rows[batch].items():
            index = source[2]["roster"].index(sid)
            scene = source[2]["scenes"][index]
            frozen_score = source[3]["rows"]["C"][index]["score"]
            cameras = _read_labels(batch, sid, scene, worker, data, files, pass_name, scoring, score_sha)
            focus = endpoint["cases"][batch].get(sid, [])
            current = failed if focus else control
            current[sid] = {"n": scene["n"], "baseline_km": scene["baseline_km"],
                            **_scene_result(worker["frames"], cameras, frozen_score, focus)}
        require(set(failed) == set(registration["batches"][batch]["refused"])
                and set(control) == set(registration["batches"][batch]["controls"].values()), "Scoring roster differs")
        report["batches"][batch] = {"refused": failed, "controls": control,
                                   "refused_totals": _totals(failed, refused=True),
                                   "control_totals": _totals(control, refused=False)}
    _check_gate(scoring, score_sha)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "verify"))
    args = parser.parse_args()
    require(os.environ.get("STY", "").partition(".")[2] == detector.SCREEN and sys.executable == detector.PYTHON,
            "Use the dedicated F0 attribution screen and existing shuangxing environment")
    with (OUT / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        opened, registration, rows = detector.load_frozen()
        path = OUT / "scoring_registration.json"
        scoring = _scoring_registration(registration)
        analysis_path = OUT / "analysis.json"
        if args.mode == "score":
            _save_atomic(path, scoring)
        else:
            require(load(path) == scoring, "Scorer registration differs")
            saved = load(OUT / "scoring_lock.json")
            require(saved["scoring_registration_sha256"] == digest(path)
                    and saved["analysis_sha256"] == digest(analysis_path), "Scored artifacts changed before verification")
            require(saved["score_contact_sha256"] == _contact_hashes("score", scoring), "Scoring label contacts changed")
        score_sha = digest(path)
        report = _analyse(opened, registration, rows, scoring, score_sha, args.mode)
        if args.mode == "score":
            _save_atomic(analysis_path, report)
            _save_atomic(OUT / "scoring_lock.json", {"analysis_sha256": digest(analysis_path),
                         "scoring_registration_sha256": score_sha, "prediction_lock_sha256": scoring["prediction_lock_sha256"],
                         "score_contact_sha256": _contact_hashes("score", scoring)})
        else:
            require(load(analysis_path) == report, "F0 attribution did not replay exactly")
            _save_atomic(OUT / "verification.json", {"analysis_sha256": digest(analysis_path),
                         "scoring_lock_sha256": digest(OUT / "scoring_lock.json"),
                         "scoring_registration_sha256": score_sha, "prediction_lock_sha256": scoring["prediction_lock_sha256"],
                         "verification_contact_sha256": _contact_hashes("verify", scoring), "exact_replay": True})
        print(f"F0_ATTRIBUTION_{args.mode.upper()} sha256={digest(analysis_path)}", flush=True)
        for batch, row in report["batches"].items():
            print(f"{batch} refused={row['refused_totals']} control={row['control_totals']}", flush=True)


if __name__ == "__main__":
    main()
