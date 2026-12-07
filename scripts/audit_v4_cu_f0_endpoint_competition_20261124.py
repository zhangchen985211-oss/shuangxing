"""Audit endpoint peak competition in the same 16 locked development families."""

import argparse
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import audit_v4_cu_f0_threshold4_attribution_20261124 as detector
from dualstar.evaluation.v4_candidate_metrics import FIELDS, RADIUS, _detections, match_frame, truth_camera
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_candidate_artifacts import check_hashes, digest, load, require


ROOT, OUT = detector.ROOT, detector.OUT
SCREEN = "shuangxing_v4_cu_f0_endpoint_competition_20261124"
ENDPOINTS = (detector.FRAMES[0], detector.FRAMES[-1])
SCORING_LOCK_SHA = "88f13d4e71cdf7cd4770dd1099935302cc88efad99e298e044c18966d6035a54"
VERIFICATION_SHA = "509aa9a993e7bc9ff2eb549799014e006186dc81540e19da6c0f225bcf012da9"


def _receipt(root, name, payload):
    path = root / f"{name}.json"
    if path.is_file():
        saved = load(path)
        stamp = saved.pop("recorded_at_unix_s", None)
        require(saved == payload and type(stamp) in (int, float) and math.isfinite(stamp),
                f"Endpoint label contact drifted: {name}")
    else:
        _save_atomic(path, {**payload, "recorded_at_unix_s": time.time()})
    return digest(path)


def _target_row(frame, target, points, detections, matches, signals):
    point = points[target]
    nearest = min((math.dist(point, xy), other) for other, xy in points.items() if other != target)
    seed = min((math.hypot(p["seed_u"] - point[0], p["seed_v"] - point[1]), -p["score"])
               for p in frame["pre_nms_ge4"])
    nearby = []
    for candidate, xy in detections.items():
        d = math.dist(point, xy)
        if d <= float(RADIUS):
            owner, error = matches.get(candidate, (None, None))
            nearby.append({"detection": candidate, "distance_to_focus_px": d, "owner": owner,
                           "distance_to_owner_px": error,
                           "score": frame["baseline_5"][candidate]["score"],
                           "merge_flag": frame["baseline_5"][candidate]["flags"]["merged"]})
    return {"target_id": target, "nearest_other_target": nearest[1], "nearest_other_target_px": nearest[0],
            "expected_e_on_sensor": signals[target], "nearest_other_target_expected_e": signals[nearest[1]],
            "nearest_pre_nms_ge4_px": seed[0], "nearest_pre_nms_ge4_score": -seed[1],
            "eligible_detections_within_1_5_px": nearby,
            "baseline_matched": any(i == target for i, _ in matches.values())}


def _summary(rows):
    def interval(key):
        return [min(r[key] for r in rows), max(r[key] for r in rows)]

    nearby = [r["eligible_detections_within_1_5_px"] for r in rows]
    return {"endpoints": len(rows), "matched": sum(r["baseline_matched"] for r in rows),
            "with_no_eligible_detection": sum(not ds for ds in nearby),
            "with_only_one_eligible_detection_owned_by_other": sum(len(ds) == 1 and ds[0]["owner"] is not None
                and ds[0]["owner"] != r["target_id"] for r, ds in zip(rows, nearby, strict=True)),
            "with_owned_by_other_as_nearest_target": sum(len(ds) == 1 and ds[0]["owner"] == r["nearest_other_target"]
                for r, ds in zip(rows, nearby, strict=True)),
            "neighbor_lt3px": sum(r["nearest_other_target_px"] < 3 for r in rows),
            "neighbor_lt4px": sum(r["nearest_other_target_px"] < 4 for r in rows),
            "expected_e_lt20": sum(r["expected_e_on_sensor"] < 20 for r in rows),
            "nearest_other_target_px_min_max": interval("nearest_other_target_px"),
            "expected_e_min_max": interval("expected_e_on_sensor"),
            "stages": dict(Counter(r["stage"] for r in rows if r["stage"] is not None))}


def _score_batch(batch, source, specification, frozen, earlier, allowed, contacts, out_contacts, gate):
    data = ROOT / "data/v4_fresh_dev" / specification["inputs"]["data_id"] / "payload"
    contact_hashes, missed, controls = {}, [], []
    for sid, worker in frozen.items():
        index = source[2]["roster"].index(sid)
        score = source[3]["rows"]["C"][index]["score"]
        is_control = sid in earlier["controls"]
        require(is_control or sid in earlier["refused"], f"Unregistered endpoint case: {sid}")
        focus = {} if is_control else {(t["camera"], m["frame"], t["target_id"]): m["stage"]
                                        for t in earlier["refused"][sid]["targets"] for m in t["original_misses"]
                                        if m["frame"] in t["missing_endpoints"]}
        old = {(r["camera"], r["frame"]): r["matches"] for r in score["detections"]}
        seen_focus = set()
        for side in detector.SIDES:
            rel = f"private_truth/{sid}/{side}_truth.npz"
            name = f"{batch}_{sid}_{side}_truth"
            require(rel in allowed, f"Unregistered endpoint audit label: {rel}")
            previous = load(contacts / f"{name}.json")
            require((previous["batch"], previous["opaque_id"], previous["camera"]) == (batch, sid, side),
                    "Earlier truth contact identity mismatch")
            path, expected = data / rel, previous["truth_sha256"]
            check_hashes(OUT, gate)
            contact_hashes[f"{name}.json"] = _receipt(out_contacts, name, {"batch": batch, "opaque_id": sid,
                "camera": side, "truth_sha256": expected, "gate_sha256": gate})
            require(digest(path) == expected, f"Endpoint audit truth hash mismatch: {rel}")
            with np.load(path, allow_pickle=False) as archive:
                fields = {k: archive[k] for k in FIELDS}
            require(digest(path) == expected, f"Truth changed during endpoint audit: {rel}")
            truth = truth_camera(fields)
            for frame in worker["frames"]:
                j = frame["frame"]
                if frame["camera"] != side or j not in ENDPOINTS:
                    continue
                require(frame["timestamp_s"] == truth.time_s[j], "Endpoint exposure disagrees with truth")
                points = truth.geometry[j]
                detections = _detections({"peaks": frame["baseline_5"]}, detector.BASE)
                matches = match_frame(detections, points)
                rows = [{"detection": k, "target_id": t, "pixel_error": e} for k, (t, e) in matches.items()]
                require(rows == old[side, j], "Endpoint detection matches changed")
                signals = {int(t): float(fields["expected_e_on_sensor"][j, k])
                           for k, t in enumerate(fields["target_id"]) if int(t) in points}
                for target in score["common_ids"]:
                    key = (side, j, target)
                    if not is_control and key not in focus:
                        continue
                    item = _target_row(frame, target, points, detections, matches, signals)
                    stage = focus.get(key)
                    eligible = item["eligible_detections_within_1_5_px"]
                    require(item["baseline_matched"] == is_control and (is_control or
                            (bool(eligible) == (stage == "within_radius_but_unassigned")
                             and all(d["owner"] is not None and d["owner"] != target for d in eligible))),
                            "Endpoint miss classification/peak ownership did not replay")
                    (controls if is_control else missed).append({"opaque_id": sid, "camera": side, "frame": j,
                                                               "stage": stage, **item})
                    if not is_control:
                        seen_focus.add(key)
        require(seen_focus == set(focus), "Missing a registered endpoint observation")
    require(len(missed) == 9 and len(controls) == 112, "Unexpected endpoint diagnostic denominator")
    return {"missed_endpoints": missed, "exact_control_endpoints": controls,
            "summary": {"missed": _summary(missed), "controls": _summary(controls)}}, contact_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    args = parser.parse_args()
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == detector.PYTHON,
            "Use the dedicated endpoint screen and existing shuangxing environment")
    with (OUT / ".competition.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scoring = detector.rank._locked_json(OUT / "scoring_lock.json", SCORING_LOCK_SHA)
        verified = detector.rank._locked_json(OUT / "verification.json", VERIFICATION_SHA)
        require(verified["exact_replay"] is True and verified["scoring_lock_sha256"] == SCORING_LOCK_SHA,
                "F0 scoring was not independently replayed")
        gate = {"scoring_lock.json": SCORING_LOCK_SHA, "verification.json": VERIFICATION_SHA,
                **{p + ".json": scoring[h] for p, h in (("predictions_frozen", "prediction_lock_sha256"),
                   ("scoring_registration", "scoring_registration_sha256"), ("analysis", "analysis_sha256"))}}
        check_hashes(OUT, gate)
        opened, detector_reg, frozen = detector.load_frozen()
        allowed = load(OUT / "scoring_registration.json")["allowed_truth_paths"]
        original_contacts = OUT / "label_access/score"
        check_hashes(original_contacts, scoring["score_contact_sha256"])
        locked_analysis = load(OUT / "analysis.json")
        reg = {"scope": "same_locked_used_development_families_only", "gate_sha256": gate,
               "script_sha256": digest(Path(__file__).resolve()), "allowed_truth_paths": allowed,
               "endpoints": list(ENDPOINTS), "fit_or_association_runs": 0, "raw_pixels_read": False,
               "formal_assets_accessed": False, "release_authorized": False}
        reg_path, analysis_path = OUT / "competition_registration.json", OUT / "endpoint_competition.json"
        if args.mode == "run":
            _save_atomic(reg_path, reg)
        else:
            require(load(reg_path) == reg, "Endpoint audit registration changed")
        gate[reg_path.name] = digest(reg_path)
        contact_root = OUT / "label_access" / f"competition_{args.mode}"
        contact_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        result = {"registration_sha256": gate[reg_path.name], "batches": {}}
        hashes = {}
        for batch, (source, _) in opened.items():
            result["batches"][batch], receipt = _score_batch(batch, source, detector_reg["batches"][batch],
                frozen[batch], locked_analysis["batches"][batch], allowed[batch], original_contacts, contact_root, gate)
            hashes.update(receipt)
        require(len(hashes) == 32 and set(hashes) == {p.name for p in contact_root.glob("*.json")},
                "Endpoint audit contact roster mismatch")
        check_hashes(OUT, gate)
        if args.mode == "run":
            _save_atomic(analysis_path, result)
        else:
            original = load(OUT / "endpoint_competition_run.json")
            require(original["analysis_sha256"] == digest(analysis_path) and load(analysis_path) == result,
                    "Endpoint competition results did not replay")
            check_hashes(OUT / "label_access/competition_run", original["label_contacts_sha256"])
        _save_atomic(OUT / f"endpoint_competition_{args.mode}.json", {"analysis_sha256": digest(analysis_path),
                     "registration_sha256": gate[reg_path.name], "label_contacts_sha256": hashes,
                     "exact_replay": args.mode == "verify"})
        print(f"ENDPOINT_COMPETITION_{args.mode.upper()} sha256={digest(analysis_path)}", flush=True)
        for batch, row in result["batches"].items():
            print(batch, row["summary"], flush=True)


if __name__ == "__main__":
    main()
