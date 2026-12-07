"""Post-hoc tracker-only configuration comparison on the already-scored dev roster."""

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from dualstar.f0_tracking import TrackingConfig, track_camera
from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261124_v4_fresh_dev_cl_arms_v1"
REG = ROOT / "reports/20261124_v4_fresh_dev_cl_arms_v1_registration.json"
EVALUATION = RUN / "evaluation.json"
PREDICTION_LOCK = RUN / "predictions_frozen.json"
OUTPUT = ROOT / "reports/20261124_v4_fresh_dev_cl_tracker_config_exploration_v2.json"
VARIANTS = {
    "baseline": {},
    "speed_003": {"max_speed_rad_s": 0.003},
    "speed_004": {"max_speed_rad_s": 0.004},
    "gate_10_5": {"innovation_gate_d2": 10.5},
    "accel_00006": {"acceleration_sigma_rad_s2": 0.00006},
    "speed_003_gate_10_5": {"max_speed_rad_s": 0.003, "innovation_gate_d2": 10.5},
    "miss_frames_1_negative_control": {"max_missed_frames": 1},
}
CAMERAS = ("A", "B")
SELECTED_FRAMES = (22, 38)
THRESHOLD = 5.0


def _target_replay(score, camera, tracks):
    labels = {}
    for row in score["detections"]:
        if row["camera"] == camera:
            labels.update({(row["frame"], match["detection"]): match["target_id"]
                           for match in row["matches"]})
    tracks_by_target = Counter()
    unknown_tracks = 0
    switches = 0
    endpoint_mismatches = 0
    for track in tracks:
        track_targets = [(frame, labels[(frame, peak)]) for frame, peak in track["observations"]
                         if (frame, peak) in labels]
        switches += sum(left[1] != right[1] for left, right in zip(track_targets, track_targets[1:]))
        if not track_targets:
            unknown_tracks += 1
        else:
            counts = Counter(target for _, target in track_targets)
            majority = max(counts.values())
            target = next((target for target, count in counts.items() if count == majority), None)
            tracks_by_target[target] += 1
            endpoint_targets = [labels.get((frame, peak)) for frame, peak in track["observations"]
                                if frame in SELECTED_FRAMES]
            if (len(endpoint_targets) != len(SELECTED_FRAMES)
                    or any(value is None or value != target for value in endpoint_targets)
                    or len(counts) != 1):
                endpoint_mismatches += 1
    return tracks_by_target, unknown_tracks, switches, endpoint_mismatches


def _scene_config(result, score, cfg):
    selected = {}
    per_camera = {}
    admitted = True
    fully_covers_truth = True
    for camera in CAMERAS:
        frames = [row for row in result["tracking"]["frames"] if row["camera"] == camera]
        output = track_camera(frames, THRESHOLD, cfg)
        eligible = [track for track in output["tracks"]
                    if track["stable"] and all(any(frame == endpoint for frame, _ in track["observations"])
                                                for endpoint in SELECTED_FRAMES)]
        rejected = [track for track in output["tracks"] if track not in eligible]
        target_counts, unknown_tracks, switches, endpoint_mismatches = _target_replay(score, camera, eligible)
        endpoint_count = len(eligible)
        selected[camera] = endpoint_count
        expected = set(score["common_ids"])
        present = set(target_counts)
        complete_side = (present == expected and all(count == 1 for count in target_counts.values())
                         and unknown_tracks == 0 and switches == 0 and endpoint_mismatches == 0)
        fully_covers_truth &= complete_side
        per_camera[camera] = {
            "eligible_track_count": endpoint_count,
            "rejected_track_count": len(rejected),
            "eligible_target_track_counts": {str(target): count for target, count in sorted(target_counts.items())},
            "eligible_unmatched_track_count": unknown_tracks,
            "eligible_identity_switches": switches,
            "eligible_endpoint_label_mismatches": endpoint_mismatches,
            "missing_common_target_ids": sorted(expected - present),
            "duplicate_common_target_ids": sorted(target for target, count in target_counts.items() if count > 1),
            "tracker_events": dict(sorted(Counter(row["kind"] + (":" + row["reason"] if row.get("reason") else "")
                                                    for row in output["events"]).items())),
        }
        if endpoint_count not in (5, 6, 7, 8):
            admitted = False
    admitted &= selected["A"] == selected["B"]
    return {
        "admitted_by_frozen_count_rules": admitted,
        "complete_one_to_one_frontend_handoff": fully_covers_truth,
        "selected_track_counts": selected,
        "cameras": per_camera,
    }


def audit():
    registration = load(REG)
    evaluation = load(EVALUATION)
    prediction_lock = load(PREDICTION_LOCK)
    require(prediction_lock["registration_sha256"] == digest(REG)
            and prediction_lock["public_frozen_sha256"] == digest(PREDICTION_LOCK.parent / "public_frozen.json")
            and evaluation["prediction_lock_sha256"] == digest(PREDICTION_LOCK)
            and evaluation["predictions_recomputed"] is False,
            "Tracker replay is not bound to the frozen 32-family prediction")
    results = {row["opaque_id"]: row["score"] for row in evaluation["rows"]["C"]}
    roster = registration["roster"]
    require(len(roster) == len(set(roster)) == 32 and set(roster) == set(results),
            "Scored roster differs from the registered development roster")
    base_cfg = TrackingConfig(**registration["jobs"]["C"]["tracking"])
    scenes = {name: {} for name in VARIANTS}
    summaries = {}
    for name, overrides in VARIANTS.items():
        cfg = replace(base_cfg, **overrides)
        rows = {}
        for sid in roster:
            result_path = RUN / "C" / sid / "payload/result.json"
            result = load(result_path)
            locked_hash = prediction_lock["scene_artifacts"]["C"][sid]["payload/result.json"]
            require(digest(result_path) == locked_hash, f"C/{sid} changed after prediction freeze")
            rows[sid] = _scene_config(result, results[sid], cfg)
        scenes[name] = rows
        baseline_complete = {sid for sid, row in scenes["baseline"].items()
                             if row["complete_one_to_one_frontend_handoff"]}
        current_complete = {sid for sid, row in rows.items() if row["complete_one_to_one_frontend_handoff"]}
        summaries[name] = {
            "config": asdict(cfg),
            "count_rule_admissions": sum(row["admitted_by_frozen_count_rules"] for row in rows.values()),
            "complete_one_to_one_frontend_handoffs": len(current_complete),
            "handoff_gains_vs_baseline": sorted(current_complete - baseline_complete),
            "handoff_losses_vs_baseline": sorted(baseline_complete - current_complete),
            "per_design_cell_complete_handoffs": {
                f"N{n}_B{baseline:g}km": sum(
                    rows[sid]["complete_one_to_one_frontend_handoff"]
                    for sid in roster
                    if (next(scene for scene in registration["scenes"] if scene["opaque_id"] == sid)["n"],
                        next(scene for scene in registration["scenes"] if scene["opaque_id"] == sid)["baseline_km"])
                    == (n, baseline))
                for n, baseline in ((6, 0.3), (6, 3.0), (8, 0.3), (8, 3.0))
            },
        }
    return {
        "scope": "exploratory_tracker_only_replay_on_used_synthetic_dev_batch",
        "status": "post_hoc_mechanism_comparison_not_independent_validation",
        "detector_rerun": False,
        "association_solver_runs": 0,
        "raw_images_reopened": False,
        "truth_archives_reopened": False,
        "formal_assets_accessed": False,
        "labels_source": "already_locked evaluation.json frame-to-target matches",
        "roster": roster,
        "source_sha256": {
            "audit_source": digest(Path(__file__).resolve()),
            "registration": digest(REG),
            "prediction_lock": digest(PREDICTION_LOCK),
            "evaluation": digest(EVALUATION),
        },
        "threshold_score": THRESHOLD,
        "selected_frames": list(SELECTED_FRAMES),
        "variants": summaries,
        "scenes": scenes,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "verify"))
    args = parser.parse_args()
    result = audit()
    if args.mode == "write":
        write(OUTPUT, result)
    else:
        require(load(OUTPUT) == result, "Tracker exploration replay differs")
    print(f"CL_TRACKER_{args.mode.upper()}: {OUTPUT.name}; sha256={digest(OUTPUT)}")


if __name__ == "__main__":
    main()
