"""Read-only postmortem of the registered v4 G0 train/control candidate run."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import math

import numpy as np
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import essential_from_pose, unit_vector
from dualstar.geometry.objective_v2 import objective_v2, residual_components
from dualstar.geometry.refinement import check_positive_depth, linear_essential_seed
from dualstar.io.v4_candidate import admit_candidate
from evaluate_v4_candidate_train import _preflight
from v4_candidate_artifacts import DATASET, LOCK_NAME, REG, ROOT, RUN, digest, load, require, verify_frozen, write


OUTPUT = ROOT / "reports/20261119_v4_candidate_g0_v1_failure_diagnostic.json"
# The evaluation is issued after the prediction lock and is not covered by it.
EVALUATION_SHA256 = "3c418c24d9c865e1b2708d91365d537b48d45a7487c7eaf17e5f509e762c94c9"
POSE_FIELDS = ("time_s", "R_eci_to_camera", "observer_position_m")


def _missing_track_reason(selected):
    if any(row["detection"] is None for row in selected):
        return "NO_MATCHED_DETECTION_AT_SELECTED_EXPOSURE"
    if any(not row["track_ids"] for row in selected):
        return "MATCHED_DETECTION_NOT_REFERENCED"
    if not set.intersection(*(set(row["track_ids"]) for row in selected)):
        return "SELECTED_MATCHES_SPLIT_ACROSS_TRACKS"
    if not set.intersection(*(set(row["stable_track_ids"]) for row in selected)):
        return "NO_SAME_FRONT_END_STABLE_TRACK"
    return "SAME_STABLE_TRACK_NOT_IDENTITY_LABELED"


def _tracks(case, score, raw, side):
    key = side.lower()
    common = set(score["common_ids"])
    tracks = {r["track_id"]: r for r in case["tracks"][side]}
    labels = {r["track_id"]: r for r in score["tracks"][side]}
    require(tracks.keys() == labels.keys() and all(tracks[i]["stable"] == r["front_end_stable"] for i, r in labels.items()),
            "Tracking and evaluation receipts disagree")
    stable = {i: r["stable_id"] for i, r in labels.items() if r["front_end_stable"] and r["stable_id"] is not None}
    owners = defaultdict(list)
    refs = {}
    for tid, track in tracks.items():
        refs[tid] = {tuple(ref) for ref in track["observations"]}
        for ref in refs[tid]:
            owners[ref].append(tid)
    detection_rows = {r["frame"]: r for r in score["detections"] if r["camera"] == side}
    selected = [detection_rows[p[f"frame_{key}"]] for p in case["pairs"]]
    require([r["timestamp_s"] for r in selected] == [p[f"time_{key}_s"] for p in case["pairs"]], "Exposure time mismatch")
    by_target = [{m["target_id"]: m["detection"] for m in row["matches"]} for row in selected]
    by_detection = [{m["detection"]: m["target_id"] for m in row["matches"]} for row in selected]
    frames = []
    for row, matches in zip(selected, by_target, strict=True):
        frames.append({**{k: row[k] for k in ("frame", "timestamp_s", "TP", "FP", "FN")},
                       "matched_common_ids": sorted(common & matches.keys()),
                       "unmatched_common_ids": sorted(common - matches.keys())})
    missing = []
    for target in sorted(common - set(stable.values())):
        observations = []
        for row, matches in zip(selected, by_target, strict=True):
            frame, peak = row["frame"], matches.get(target)
            tids = sorted(owners.get((frame, peak), []))
            observations.append({"frame": frame, "detection": peak, "track_ids": tids,
                                 "stable_track_ids": [i for i in tids if tracks[i]["stable"]]})
        missing.append({"target_id": target, "reason": _missing_track_reason(observations), "selected": observations})

    ids, mask = raw[f"tracklet_ids_{key}"], raw[f"valid_{key}"]
    originals = raw["quality_flags"][f"original_observations_{key}"]
    require(len(mask) == len(originals) == len(selected)
            and all(len(row) == len(ids) for row in mask + originals), "Unexpected frozen handoff shape")
    incomplete, complete_ids = [], set()
    for j, tid in enumerate(ids):
        track = tracks[tid]
        require(track["stable"], "Unstable track in the raw receipt")
        observations = []
        for k, row in enumerate(selected):
            original, valid = originals[k][j], mask[k][j]
            require(type(valid) is bool and valid == (original is not None), "Invalid selected observation mask")
            peak = original["peak"] if valid else None
            require(not valid or original["frame"] == row["frame"] and (row["frame"], peak) in refs[tid],
                    "Raw observation is not an original track reference")
            observations.append({"frame": row["frame"], "raw_peak": peak, "matched_id": by_detection[k].get(peak)})
        if all(row[j] for row in mask):
            complete_ids.add(tid)
        else:
            incomplete.append({"track_id": tid, "end_reason": track["end_reason"],
                               "max_consecutive_hits": track["max_consecutive_hits"],
                               "matched_ids_over_track": sorted({r["target_id"] for r in labels[tid]["frame_labels"]}),
                               "selected": observations})
    require(set(stable) <= complete_ids, "Stable evaluated identities absent from complete raw tracks")
    return stable, {"raw_track_count": len(ids), "complete_track_count": len(complete_ids), "selected_frames": frames,
                    "incomplete_raw_tracks": incomplete, "missing_stable_common_ids": missing}


def _correct_columns(batch, stable):
    labels_a = [stable["A"].get(i) for i in batch.ids_a]
    labels_b = [stable["B"].get(i) for i in batch.ids_b]
    if None in labels_a or None in labels_b or len(set(labels_a)) != len(labels_a) or set(labels_a) != set(labels_b):
        return None
    return [labels_b.index(target) for target in labels_a]


def _ranking_audit(pred, mapping, selected_edges, beam_width, linear_cost):
    """Interpret only completed ranking receipts, not unrecorded optimizer state."""
    diag = pred["diagnostics"]
    seeds, candidates = diag["mapping_seeds"], diag["candidates"]
    n = len(mapping)

    def order(rows, field):
        return [(r[field], tuple(r["mapping_columns"])) for r in rows]

    seed_order, fit_order = order(seeds, "rank_J"), order(candidates, "J")
    seed_maps = [m for _, m in seed_order]
    fit_maps = [m for _, m in fit_order]
    require(not diag["timed_out"] and diag["last_phase"] == "complete"
            and diag["mappings_possible"] == diag["mappings_ranked"] == math.factorial(n)
            and diag["mappings_started"] == diag["mappings_completed"] == len(seeds) == min(beam_width, math.factorial(n))
            and len(set(seed_maps)) == len(seeds) and seed_order == sorted(seed_order)
            and len(set(fit_maps)) == len(candidates) == diag["feasible_mappings"] and fit_order == sorted(fit_order)
            and set(fit_maps) <= set(seed_maps) and all(r["depth"]["positive_depth"] for r in candidates),
            "Unverifiable or incomplete frozen ranking receipt")
    require(fit_order and list(fit_maps[0]) == selected_edges and fit_order[0][0] == pred["J"], "Candidate order and output differ")
    key = tuple(mapping)
    correct_rank = seed_maps.index(key) + 1 if key in seed_maps else None
    correct_fit_rank = fit_maps.index(key) + 1 if key in fit_maps else None
    fit = candidates[correct_fit_rank - 1] if correct_fit_rank else None
    if correct_rank is None:
        rank_cost = linear_cost()
        require(math.isfinite(rank_cost) and (rank_cost >= seed_order[-1][0]
                or math.isclose(rank_cost, seed_order[-1][0], rel_tol=1e-10, abs_tol=1e-12)),
                "Recomputed correct mapping ranked before the frozen cutoff")
        fate = "EXCLUDED_BY_LINEAR_RANK"
    else:
        rank_cost = seed_order[correct_rank - 1][0]
        fate = ("NO_RETAINED_POSITIVE_DEPTH_WITNESS" if fit is None else
                "EMITTED" if correct_fit_rank == 1 else
                "LOST_TIE_BREAK" if fit["J"] == pred["J"] else "LOST_ON_RETAINED_J")
    return {"fate": fate, "correct_mapping_columns": mapping, "correct_beam_rank_1based": correct_rank,
            "correct_rank_J": rank_cost, "correct_rank_J_source": "frozen" if correct_rank else "single_linear_recompute",
            "cutoff_rank_J": seed_order[-1][0], "beam_size": len(seeds),
            "correct_retained_rank_1based": correct_fit_rank, "correct_retained_J": fit["J"] if fit is not None else None,
            "correct_retained_source": fit["source"] if fit is not None else None,
            "correct_retained_local_stop_success": fit["local_stop_success"] if fit is not None else None,
            "emitted_J": pred["J"], "emitted_mapping_columns": selected_edges, "feasible_mappings": len(candidates)}


def _read_pose_truth(sid, hashes):
    seq = DATASET / sid
    manifest_path = seq / "complete.json"
    paths = {c: f"evaluation_only/{c}_truth.npz" for c in ("A", "B")}
    require(hashes.keys() == {"complete.json", *paths.values()} and digest(manifest_path) == hashes["complete.json"],
            f"Truth manifest differs from frozen evaluation: {sid}")
    manifest = load(manifest_path)
    require(manifest["sequence_id"] == sid, "Wrong truth manifest")
    cameras = {}
    for side, relative in paths.items():
        path = seq / relative
        require(path.resolve() == path and path.is_file(), f"Noncanonical truth path: {path}")
        expected = manifest["files"][relative]
        data = path.read_bytes()
        require(len(data) == expected["bytes"] and sha256(data).hexdigest() == hashes[relative] == expected["sha256"],
                f"Truth artifact differs from frozen evaluation: {sid}/{relative}")
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            t, r, c = (archive[field] for field in POSE_FIELDS)
        require(t.ndim == 1 and len(t) and r.shape == (len(t), 3, 3) and c.shape == (len(t), 3)
                and all(a.dtype.kind == "f" and np.isfinite(a).all() for a in (t, r, c)) and np.all(np.diff(t) > 0)
                and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-10, rtol=0)
                and np.allclose(np.linalg.det(r), 1., atol=1e-10, rtol=0), f"Invalid pose truth: {sid}/{side}")
        cameras[side] = (t, r, c)
    return cameras


def _relative_pose(cameras, ia, ib):
    _, ra, ca = cameras["A"]
    _, rb, cb = cameras["B"]
    return rb[ib] @ ra[ia].T, rb[ib] @ (ca[ia] - cb[ib])


def _pose_delta(first, second):
    r0, t0 = first
    r1, t1 = second
    angle = Rotation.from_matrix(r1 @ r0.T).magnitude()
    direction = math.atan2(np.linalg.norm(np.cross(t0, t1)), np.dot(t0, t1))
    return {"rotation_deg": math.degrees(angle), "baseline_direction_deg": math.degrees(direction)}


def _pose_window(cameras, pairs, center_s, duration_s):
    indices = {s: {float(t): i for i, t in enumerate(cameras[s][0])} for s in ("A", "B")}
    selected = []
    for row in pairs:
        ia, ib = row["frame_a"], row["frame_b"]
        require(row["time_a_s"] == row["time_b_s"] and indices["A"].get(row["time_a_s"]) == ia
                and indices["B"].get(row["time_b_s"]) == ib, "Expected the original synchronous control exposure")
        selected.append(_relative_pose(cameras, ia, ib))
    lo, hi = center_s - duration_s / 2, center_s + duration_s / 2
    times = sorted(t for t in indices["A"].keys() & indices["B"].keys() if lo <= t <= hi)
    window = {t: _relative_pose(cameras, indices["A"][t], indices["B"][t]) for t in times}
    require(all(np.linalg.norm(t) > 0 for _, t in [*selected, *window.values()]), "Zero relative baseline")
    change = [_pose_delta(a, b) for a, b in combinations(window.values(), 2)]
    center = window.get(center_s)
    return selected, center, {"exact_synchronous_window_times_s": times,
                              "max_pairwise_window_drift": {k: max(d[k] for d in change) for k in change[0]} if change else None,
                              "selected_delta_from_center": [_pose_delta(center, p) for p in selected] if center is not None else None,
                              "first_to_last_selected_delta": _pose_delta(selected[0], selected[-1]),
                              "center_pose_status": "exact_original_exposure" if center is not None else "no_exact_center_pair"}


def _pose_residuals(obs, poses):
    n = len(obs.mapping)
    require(len(poses) * n == obs.m, "Wrong diagnostic pose count")
    epochs = []
    for i, (r, t) in enumerate(poses):
        raw, _, white = residual_components(essential_from_pose(r, t), obs)
        epoch = slice(i * n, (i + 1) * n)
        j = float(white[epoch] @ white[epoch])
        epochs.append({"epoch": i, "J": j, "rms_whitened": math.sqrt(j / n),
                       "rms_raw_epipolar": float(np.sqrt(np.mean(raw[epoch] ** 2)))})
    j = sum(row["J"] for row in epochs)
    return {"J": j, "rms_whitened": math.sqrt(j / obs.m), "epochs": epochs}


def diagnose():
    evaluation_path = RUN / "evaluation.json"
    # _preflight invokes verify_frozen before returning any case to the truth side.
    reg, public = _preflight(REG, RUN)
    public_hashes = {name: digest(path) for name, path in
                     (("registration", REG), ("predictions_frozen", RUN / LOCK_NAME), ("evaluation", evaluation_path))}
    require(public_hashes["evaluation"] == EVALUATION_SHA256, "Evaluation receipt changed")
    evaluation = load(evaluation_path)
    require(evaluation["status"] == "scored_train_only_development"
            and evaluation["sequence_denominator"] == len(reg["roster"])
            and evaluation["prediction_lock_sha256"] == public_hashes["predictions_frozen"]
            and evaluation["eval_protocol_sha256"] == reg["eval_protocol_sha256"]
            and [r["opaque_id"] for r in evaluation["sequences"]] == reg["roster"], "Evaluation is not from the frozen roster")
    admission_cfg, solver_cfg = (reg["configuration"][k] for k in ("admission", "solver"))
    rows = []
    for case, score in zip(public, evaluation["sequences"], strict=True):
        sid, pairs = case["sid"], case["pairs"]
        require(score["opaque_id"] == sid and score["admitted"] == case["admitted"] and score["selected_exposures"] == pairs
                and score["terminal"] == case["terminal"] and score["window"] == "defined", "Frozen scene bindings disagree")
        view = load(RUN / "scenes" / sid / "raw_view.json")
        decision = case["admission"]["decision"]
        stable, details = {}, {}
        for side in ("A", "B"):
            stable[side], details[side] = _tracks(case, score, view["batch"], side)
        require([v["raw_track_count"] for v in details.values()] == decision["actual_track_counts"]
                and [v["complete_track_count"] for v in details.values()] == decision["complete_track_counts"], "Track counts differ from gate")
        common = set(score["common_ids"])
        shared = sorted(common & set(stable["A"].values()) & set(stable["B"].values()))
        blocked = [] if case["admitted"] else shared
        require(len(blocked) == score["losses"]["admission"] and len(common) - len(shared) == score["losses"]["front_end"],
                "Frozen loss attribution differs from audited identities")
        selected, center, pose = _pose_window(_read_pose_truth(sid, score["truth_sha256"]), pairs,
                                               admission_cfg["center_s"], admission_cfg["duration_s"])
        rank = None
        pose.update(fixed_center_correct_mapping=None, per_exposure_correct_mapping=None)
        if case["admitted"]:
            batch, checked = admit_candidate(view, scene_id=sid, tracking_sha256=reg["inputs"][sid]["tracking_sha256"])
            require(batch is not None and checked == decision, "Frozen admitted observations could not be reconstructed")
            mapping = _correct_columns(batch, stable)
            require(mapping is not None, "No full identity mapping over the admitted tracks")
            obs = batch.observations(mapping)
            pred = case["pred"]
            edges = dict(pred["predicted_mapping"])
            require(set(edges) == set(batch.ids_a) and set(edges.values()) == set(batch.ids_b), "Output is not a full anonymous mapping")
            rank = _ranking_audit(pred, mapping, [batch.ids_b.index(edges[a]) for a in batch.ids_a], solver_cfg["beam_width"],
                                  lambda: objective_v2(linear_essential_seed(obs)[0], obs).J)
            pose["per_exposure_correct_mapping"] = _pose_residuals(obs, selected)
            if center is not None:
                static = _pose_residuals(obs, [center] * len(pairs))
                positive, _, _, _ = check_positive_depth(center[0], unit_vector(center[1]), obs)
                pose["fixed_center_correct_mapping"] = {**static, "positive_depth": bool(positive),
                                                        "beats_emitted_J_and_positive_depth": bool(positive and static["J"] < pred["J"])}
        rows.append({"opaque_id": sid, "design_n": case["design_n"], "admitted": case["admitted"],
                     "selected_exposures": pairs, "admission_reasons": decision["reasons"], "common_ids": score["common_ids"],
                     "stable_common_ids": shared, "gate_blocked_stable_common_ids": blocked, "tracking": details,
                     "losses": score["losses"], "edges": {k: score["edges"][k] for k in ("TP", "FP", "FN")},
                     "false_edge_reasons": dict(Counter(e["fp_reason"] for e in score["edges"]["details"] if e["fp_reason"])),
                     "correct_mapping_search": rank, "relative_pose_diagnostic": pose, "truth_sha256": score["truth_sha256"]})
    verify_frozen(REG, RUN)
    require([digest(p) for p in (REG, RUN / LOCK_NAME, evaluation_path)] == list(public_hashes.values()), "Frozen artifacts changed during diagnosis")
    return {"status": "train_only_frozen_failure_diagnostic", "parent_sha256": public_hashes,
            "sequence_denominator": len(rows), "admitted": sum(r["admitted"] for r in rows),
            "gate_blocked_stable_common_ids": sum(len(r["gate_blocked_stable_common_ids"]) for r in rows),
            "correct_mapping_fates": dict(Counter(r["correct_mapping_search"]["fate"] for r in rows if r["admitted"])),
            "scope": {"solver_rerun": False, "front_end_rerun": False, "pose_interpolation": False,
                      "per_exposure_pose_is_fixed_pose_bound": False, "validation_or_test_accessed": False},
            "sequences": rows}


if __name__ == "__main__":
    require(not OUTPUT.exists(), "Failure diagnostic already exists")
    result = diagnose()
    write(OUTPUT, result)
    print(result["status"], result["correct_mapping_fates"])
