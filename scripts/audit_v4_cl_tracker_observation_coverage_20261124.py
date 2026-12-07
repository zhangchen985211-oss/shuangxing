"""Check every observation behind the frozen tracker handoff exploration."""

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import explore_v4_fresh_dev_cl_tracker_configs_20261124 as tracker
from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/20261124_v4_cl_tracker_observation_coverage.json"


def _unmatched_observations(score, camera, tracks):
    matched = {(row["frame"], match["detection"])
               for row in score["detections"] if row["camera"] == camera
               for match in row["matches"]}
    unmatched = [[frame, peak] for track in tracks for frame, peak in track["observations"]
                 if (frame, peak) not in matched]
    return unmatched


def _camera_audit(result, score, config, camera, saved):
    frames = [row for row in result["tracking"]["frames"] if row["camera"] == camera]
    output = tracker.track_camera(frames, tracker.THRESHOLD, config)
    eligible = [track for track in output["tracks"]
                if track["stable"] and all(any(frame == endpoint for frame, _ in track["observations"])
                                            for endpoint in tracker.SELECTED_FRAMES)]
    targets, unknown, switches, endpoints = tracker._target_replay(score, camera, eligible)
    expected = set(score["common_ids"])
    legacy = {
        "eligible_track_count": len(eligible),
        "rejected_track_count": len(output["tracks"]) - len(eligible),
        "eligible_target_track_counts": {str(target): count for target, count in sorted(targets.items())},
        "eligible_unmatched_track_count": unknown,
        "eligible_identity_switches": switches,
        "eligible_endpoint_label_mismatches": endpoints,
        "missing_common_target_ids": sorted(expected - set(targets)),
        "duplicate_common_target_ids": sorted(target for target, count in targets.items() if count > 1),
        "tracker_events": dict(sorted(Counter(row["kind"] + (":" + row["reason"] if row.get("reason") else "")
                                               for row in output["events"]).items())),
    }
    require(legacy == saved, f"Frozen tracker camera diagnostic differs for {camera}")
    unmatched = _unmatched_observations(score, camera, eligible)
    return {"eligible_unmatched_observation_count": len(unmatched),
            "eligible_unmatched_observations": unmatched}


def audit():
    saved = load(tracker.OUTPUT)
    registration = load(tracker.REG)
    evaluation = load(tracker.EVALUATION)
    prediction_lock = load(tracker.PREDICTION_LOCK)
    require(saved["source_sha256"] == {
        "audit_source": digest(Path(tracker.__file__).resolve()),
        "registration": digest(tracker.REG),
        "prediction_lock": digest(tracker.PREDICTION_LOCK),
        "evaluation": digest(tracker.EVALUATION),
    }, "Frozen tracker exploration input or source changed")
    require(evaluation["prediction_lock_sha256"] == digest(tracker.PREDICTION_LOCK)
            and prediction_lock["registration_sha256"] == digest(tracker.REG)
            and prediction_lock["public_frozen_sha256"] == digest(tracker.RUN / "public_frozen.json"),
            "Frozen tracker inputs do not bind to the original public predictions")
    roster = registration["roster"]
    require(saved["roster"] == roster and len(roster) == len(set(roster)) == 32
            and set(saved["scenes"]) == set(tracker.VARIANTS) == set(saved["variants"]),
            "Tracker exploration roster or variants differ")
    scores = {row["opaque_id"]: row["score"] for row in evaluation["rows"]["C"]}
    require(set(scores) == set(roster), "Locked score roster differs")
    base = tracker.TrackingConfig(**registration["jobs"]["C"]["tracking"])
    scenes, summaries = {}, {}
    for name, overrides in tracker.VARIANTS.items():
        config = replace(base, **overrides)
        require(asdict(config) == saved["variants"][name]["config"], f"Tracker config differs for {name}")
        rows = {}
        for sid in roster:
            path = tracker.RUN / "C" / sid / "payload/result.json"
            require(digest(path) == prediction_lock["scene_artifacts"]["C"][sid]["payload/result.json"],
                    f"Frozen public tracking differs for {sid}")
            result = load(path)
            previous = saved["scenes"][name][sid]
            cameras = {camera: _camera_audit(result, scores[sid], config, camera, previous["cameras"][camera])
                       for camera in tracker.CAMERAS}
            unmatched = sum(row["eligible_unmatched_observation_count"] for row in cameras.values())
            rows[sid] = {
                "legacy_complete_handoff": previous["complete_one_to_one_frontend_handoff"],
                "strict_complete_handoff": previous["complete_one_to_one_frontend_handoff"] and unmatched == 0,
                "eligible_unmatched_observation_count": unmatched,
                "cameras": cameras,
            }
        scenes[name] = rows
        baseline_complete = {sid for sid, row in scenes["baseline"].items() if row["strict_complete_handoff"]}
        current_complete = {sid for sid, row in rows.items() if row["strict_complete_handoff"]}
        summaries[name] = {
            "legacy_complete_handoffs": saved["variants"][name]["complete_one_to_one_frontend_handoffs"],
            "strict_complete_handoffs": len(current_complete),
            "strict_handoff_gains_vs_baseline": sorted(current_complete - baseline_complete),
            "strict_handoff_losses_vs_baseline": sorted(baseline_complete - current_complete),
            "legacy_handoffs_rejected_for_unmatched_observations": sorted(
                sid for sid, row in rows.items() if row["legacy_complete_handoff"] and not row["strict_complete_handoff"]),
            "eligible_unmatched_observations": sum(row["eligible_unmatched_observation_count"] for row in rows.values()),
        }
    return {
        "scope": "post_hoc_tracker_observation_coverage_on_used_synthetic_dev_only",
        "metric": "complete eligible tracks with one target per track, both endpoint identities, no switches and every observation labelled",
        "count_rule_admissions_are_not_full_adapter_admission": True,
        "raw_images_reopened": False, "truth_archives_reopened": False,
        "association_solver_runs": 0, "formal_assets_accessed": False,
        "track_camera_calls_per_pass": len(roster) * len(tracker.VARIANTS) * len(tracker.CAMERAS),
        "input_sha256": {"legacy_tracker_report": digest(tracker.OUTPUT),
                         "legacy_tracker_source": digest(Path(tracker.__file__).resolve()),
                         "prediction_lock": digest(tracker.PREDICTION_LOCK),
                         "evaluation": digest(tracker.EVALUATION),
                         "audit_source": digest(Path(__file__).resolve())},
        "roster": roster, "variants": summaries, "scenes": scenes,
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
        require(load(OUTPUT) == result, "Tracker observation coverage replay differs")
    for name in ("baseline", "accel_00006"):
        row = result["variants"][name]
        print(f"{name} strict_complete_handoffs={row['strict_complete_handoffs']}/32 "
              f"unmatched_observations={row['eligible_unmatched_observations']}")
    print(f"TRACKER_OBSERVATION_COVERAGE_{args.mode.upper()} sha256={digest(OUTPUT)}")


if __name__ == "__main__":
    main()
