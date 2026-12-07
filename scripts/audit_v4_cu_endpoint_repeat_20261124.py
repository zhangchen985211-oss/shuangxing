"""Count repeated endpoint-label misses from immutable, already scored C/U detections."""

import argparse
from collections import Counter
from pathlib import Path

import audit_v4_cu_tracker_admission_20261124 as tracker
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_candidate_artifacts import digest, load, require

OUT = tracker.ROOT / "reports/20261124_v4_cu_endpoint_repeat.json"
VERIFY_SHA = "7474f6025569705f3f3927ba13e86c435c2c7a8701729fa6ebdeede089fb5c89"
FRAMES = tuple(range(22, 39))


def _counts(record, score):
    rows = {(row["camera"], row["frame"]): {match["target_id"] for match in row["matches"]}
            for row in score["detections"]}
    require(len(rows) == len(score["detections"]) == 2 * len(FRAMES)
            and set(rows) == {(side, frame) for side in tracker.SIDES for frame in FRAMES},
            "Frozen detections do not cover both 17-frame windows")
    common = set(score["common_ids"])
    result = []
    for side in tracker.SIDES:
        endpoints = record["endpoint_detection_misses"][side]
        require([row["frame"] for row in endpoints] == [FRAMES[0], FRAMES[-1]], "Unexpected endpoint frames")
        for row in endpoints:
            require(sorted(common - rows[side, row["frame"]]) == row["missing_common_ids"],
                    "Frozen endpoint misses differ from the tracker report")
        missing = {target for row in endpoints for target in row["missing_common_ids"]}
        for target in sorted(missing):
            matched = [f for f in FRAMES if target in rows[side, f]]
            result.append({"camera": side, "target_id": target, "matched_frames": matched,
                           "missing_endpoints": [r["frame"] for r in endpoints if target in r["missing_common_ids"]],
                           "matched_count": len(matched), "window_frame_count": len(FRAMES)})
    require(result, "Selected refusal has no scored endpoint miss")
    return result


def _audit():
    lock = tracker._locked_json(tracker.OUT / "verification.json", VERIFY_SHA)
    study = tracker._locked_json(tracker.OUT / "analysis.json", lock["analysis_sha256"])
    summaries, cases, bindings = {}, {}, {}
    for key in tracker.BATCHES:
        source, binding = tracker._open_batch(key)
        bindings[key] = binding["evaluation_sha256"]
        expected = study["summaries"][key]["baseline_refusals_with_missing_common_target_at_an_endpoint"]
        cases[key] = {}
        for sid in expected:
            i = binding["roster"].index(sid)
            frozen = source[3]["rows"]["C"][i]
            record = study["cases"][key][i]
            require(sid == record["opaque_id"] == frozen["opaque_id"] and frozen["terminal"] == "refused"
                    and not record["variants"]["accel_00006"]["adapter_admitted"], "Frozen refusal differs")
            cases[key][sid] = _counts(record, frozen["score"])
        require(len(cases[key]) == len(expected) == 4, "Unanticipated count of endpoint-miss refusals")
        counts = [row["matched_count"] for group in cases[key].values() for row in group]
        summaries[key] = {"families": len(cases[key]), "target_camera_pairs": len(counts),
                          "matched_frame_histogram": dict(sorted(Counter(map(str, counts)).items())),
                          "families_with_a_never_matched_target_camera_pair": sum(
                              any(row["matched_count"] == 0 for row in group) for group in cases[key].values())}
    return {"scope": "already_used_dev_scored_F0_matches_not_raw_image_detection_diagnosis",
            "tracker_verification_sha256": VERIFY_SHA, "evaluation_sha256": bindings,
            "source_sha256": digest(Path(__file__).resolve()), "raw_images_opened": False,
            "truth_archives_opened": False, "formal_assets_accessed": False, "summaries": summaries, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    mode = parser.parse_args().mode
    result = _audit()
    if mode == "run":
        _save_atomic(OUT, result)
    else:
        require(load(OUT) == result, "Temporal endpoint match analysis did not replay")
    print(f"CU_ENDPOINT_REPEAT_{mode.upper()} sha256={digest(OUT)} {result['summaries']}")
