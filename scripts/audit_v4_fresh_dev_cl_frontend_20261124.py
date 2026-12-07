"""Explain C/L front-end failures from frozen public receipts and scored evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261124_v4_fresh_dev_cl_arms_v1"
REG = ROOT / "reports/20261124_v4_fresh_dev_cl_arms_v1_registration.json"
EVALUATION = RUN / "evaluation.json"
EVALUATION_LOCK = RUN / "evaluation_lock.json"
PREDICTION_LOCK = RUN / "predictions_frozen.json"
ELIGIBILITY = RUN / "three_epoch_eligibility.json"
OUTPUT = ROOT / "reports/20261124_v4_fresh_dev_cl_frontend_diagnostics.json"
FOCUS = ("S1219", "S3017", "S4748", "S5487", "S7063", "S8815", "S4939")
ARMS = ("C", "L")
CAMERAS = ("A", "B")


def _track_summary(track_rows):
    grouped = defaultdict(list)
    for track in track_rows:
        targets = sorted({row["target_id"] for row in track["frame_labels"]})
        for target in targets:
            grouped[target].append({
                "track_id": track["track_id"],
                "target_frames": sum(row["target_id"] == target for row in track["frame_labels"]),
                "valid_frames": track["valid_frames"],
                "label_status": track["label_status"],
                "id_switches": track["id_switches"],
                "selected_unmatched_frames": track["selected_unmatched_frames"],
            })
    return {
        "tracks": len(track_rows),
        "label_status_counts": dict(sorted(Counter(row["label_status"] for row in track_rows).items())),
        "targets": {str(target): sorted(rows, key=lambda row: row["track_id"])
                    for target, rows in sorted(grouped.items())},
    }


def _scene(registration, evaluation_rows, eligibility, prediction_lock, sid):
    design = next(row for row in registration["scenes"] if row["opaque_id"] == sid)
    score_rows = {arm: next(row for row in evaluation_rows[arm] if row["opaque_id"] == sid)
                  for arm in ARMS}
    result_rows = {}
    for arm in ARMS:
        base = RUN / arm / sid
        expected = prediction_lock["scene_artifacts"][arm][sid]
        for name in ("payload/result.json", "terminal.json", "verified_commit.json"):
            require(digest(base / name) == expected[name], f"{arm}/{sid}/{name} differs from prediction lock")
        result = load(base / "payload/result.json")
        terminal = load(base / "terminal.json")
        committed = load(base / "verified_commit.json")
        artifact_hash = expected["payload/result.json"]
        require(committed["result_sha256"] == terminal["payload_sha256"]["result.json"] == artifact_hash
                and terminal["status"] == committed["disposition"] == score_rows[arm]["terminal"]
                and terminal["status"] in ("candidate", "refused"),
                f"{arm}/{sid} worker receipt differs from its committed payload")
        result_rows[arm] = (result, terminal, artifact_hash)

    c, l = result_rows["C"][0], result_rows["L"][0]
    require(c["tracking"] == l["tracking"] and c["admission"] == l["admission"],
            f"C/L front-end artifacts differ for {sid}")
    tracking = c["tracking"]
    pairs = tracking["windows"][0]["pairs"]
    require([(pair["frame_a"], pair["frame_b"], pair["time_a_s"], pair["time_b_s"])
             for pair in pairs] == [(22, 22, 44.0, 44.0), (38, 38, 76.0, 76.0)],
            f"Unexpected frozen endpoints for {sid}")
    frames = {(row["camera"], row["frame"]): row for row in tracking["frames"]}
    score = score_rows["C"]["score"]
    require(all(score[key] == score_rows["L"]["score"][key] for key in ("common_ids", "detections", "tracks")),
            f"C/L scored front-end evidence differs for {sid}")
    common = set(score["common_ids"])
    cameras = {}
    for index, (camera, frame_key) in enumerate(zip(CAMERAS, ("frame_a", "frame_b"))):
        detector_rows = [row for row in score["detections"] if row["camera"] == camera]
        require([row["frame"] for row in detector_rows] == list(range(22, 39)),
                f"{sid}/{camera} scored detection window differs")
        endpoint_detection = []
        for pair in pairs:
            frame = pair[frame_key]
            audit = next(row for row in detector_rows if row["frame"] == frame)
            peaks = frames[(camera, frame)]["peaks"]
            endpoint_detection.append({
                "frame": frame,
                "time_s": audit["timestamp_s"],
                "localized_peaks": len(peaks),
                "scored_tp_fp_fn": [audit["TP"], audit["FP"], audit["FN"]],
                "unmatched_endpoint_common_ids": sorted(common - {match["target_id"] for match in audit["matches"]}),
            })
        frame_counts = Counter((row["TP"], row["FP"], row["FN"]) for row in detector_rows)
        missed_frames = Counter()
        for row in detector_rows:
            for target_id in common - {match["target_id"] for match in row["matches"]}:
                missed_frames[str(target_id)] += 1

        window = tracking["variants"][0]["windows"][0]
        handoff = window["cameras"][camera]
        raw_tracking = tracking["variants"][0]["tracking"][camera]
        track_by_id = {row["track_id"]: row for row in raw_tracking["tracks"]}
        endpoint_frames = {pair[frame_key] for pair in pairs}
        tracker_rows = []
        for track_id, track in sorted(track_by_id.items()):
            observed = {frame for frame, _ in track["observations"]}
            tracker_rows.append({
                "track_id": track_id,
                "stable": track["stable"],
                "end_reason": track["end_reason"],
                "observation_count": len(track["observations"]),
                "selected_frames_present": sorted(observed & endpoint_frames),
                "selected_frames_missing": sorted(endpoint_frames - observed),
                "max_consecutive_hits": track["max_consecutive_hits"],
            })
        events = Counter(row["kind"] + (":" + row["reason"] if row.get("reason") else "")
                         for row in raw_tracking["events"])
        cameras[camera] = {
            "endpoint_detection": endpoint_detection,
            "window_detection_counts": {
                "frames": len(detector_rows),
                "tp_fp_fn_total": [sum(row[name] for row in detector_rows) for name in ("TP", "FP", "FN")],
                "per_frame_tp_fp_fn_distribution": {
                    ",".join(map(str, values)): count for values, count in sorted(frame_counts.items())},
                "unmatched_endpoint_common_id_frame_counts": dict(sorted(missed_frames.items())),
            },
            "tracker_handoff": {
                "eligible_track_ids": sorted(row["track_id"] for row in handoff["eligible"]),
                "rejected_tracks": sorted(handoff["rejected"], key=lambda row: row["track_id"]),
                "admission_actual_complete_counts": [
                    c["admission"]["actual_track_counts"][index], c["admission"]["complete_track_counts"][index]],
                "tracks": tracker_rows,
                "event_counts": dict(sorted(events.items())),
            },
            "scored_track_to_target_replay": _track_summary(score["tracks"][camera]),
        }

    return {
        "design_n": design["n"],
        "baseline_km": design["baseline_km"],
        "three_epoch_eligibility": eligibility["eligibility"][sid],
        "frozen_terminal_status": {arm: result_rows[arm][1]["status"] for arm in ARMS},
        "admission_reasons": c["admission"]["reasons"],
        "admission_actual_track_counts": c["admission"]["actual_track_counts"],
        "admission_complete_track_counts": c["admission"]["complete_track_counts"],
        "endpoint_common_ids": sorted(common),
        "frozen_edge_losses": score["losses"],
        "tracking_identical_between_arms": True,
        "result_sha256": {arm: result_rows[arm][2] for arm in ARMS},
        "cameras": cameras,
    }


def audit():
    registration = load(REG)
    evaluation = load(EVALUATION)
    evaluation_lock = load(EVALUATION_LOCK)
    prediction_lock = load(PREDICTION_LOCK)
    eligibility = load(ELIGIBILITY)
    require(evaluation_lock["evaluation_sha256"] == digest(EVALUATION)
            and evaluation_lock["prediction_lock_sha256"] == digest(PREDICTION_LOCK)
            and evaluation_lock["registration_sha256"] == prediction_lock["registration_sha256"] == digest(REG)
            and evaluation_lock["public_eligibility_sha256"] == digest(ELIGIBILITY)
            and eligibility["prediction_lock_sha256"] == digest(PREDICTION_LOCK)
            and evaluation["predictions_recomputed"] is False
            and len(evaluation["rows"]["C"]) == len(evaluation["rows"]["L"]) == 32,
            "Frozen prediction, eligibility, or evaluation provenance differs")
    scenes = {sid: _scene(registration, evaluation["rows"], eligibility, prediction_lock, sid)
              for sid in FOCUS}
    refused = sorted(sid for sid, row in scenes.items()
                     if row["frozen_terminal_status"]["C"] == "refused")
    require(refused == sorted(sid for sid, value in eligibility["eligibility"].items()
                              if value == "two_epoch_admission_failed"),
            "Focused admission refusal roster differs from the frozen eligibility roster")
    return {
        "scope": "post_lock_frontend_failure_diagnostics_from_frozen_artifacts",
        "role": "used_synthetic_development_only",
        "prediction_or_solver_rerun": False,
        "raw_images_reopened": False,
        "truth_archives_reopened": False,
        "formal_assets_accessed": False,
        "labels_source": "already_locked_evaluation.json frame detections and track replay; no truth archive access",
        "roster": list(FOCUS),
        "provenance_sha256": {
            "audit_source": digest(Path(__file__).resolve()),
            "registration": digest(REG),
            "prediction_lock": digest(PREDICTION_LOCK),
            "evaluation": digest(EVALUATION),
            "evaluation_lock": digest(EVALUATION_LOCK),
            "eligibility": digest(ELIGIBILITY),
        },
        "scenes": scenes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "verify"))
    args = parser.parse_args()
    result = audit()
    if args.mode == "write":
        write(OUTPUT, result)
    else:
        require(load(OUTPUT) == result, "Front-end diagnostic replay differs")
    print(f"CL_FRONTEND_{args.mode.upper()}: {OUTPUT.name}; sha256={digest(OUTPUT)}")


if __name__ == "__main__":
    main()
