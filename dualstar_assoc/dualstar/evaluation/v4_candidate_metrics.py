"""Independent truth-side metrics for frozen v4 candidate predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from dualstar.search.assignment import integer_assignment

VERSION = "v4-candidate-eval-v1"
FIELDS = ("time_s", "target_id", "visible_geometry", "uv_px", "expected_e_on_sensor", "nearest_visible_px")
RADIUS = Fraction(3, 2)
MIN_ELECTRONS = 20.
MIN_NEIGHBOR_PX = 4.
PURITY = Fraction(19, 20)


def evaluation_configuration():
    return {"protocol": VERSION, "role": "train_only_development", "scene_denominator": "full_registered_roster",
            "f0_threshold": 5., "k": 2, "confirmation_policy": "candidate_only",
            "common_ids": "visible_geometry_intersection_at_all_selected_original_exposures",
            "historical_view": {"min_expected_e_on_sensor": MIN_ELECTRONS, "min_nearest_visible_px": MIN_NEIGHBOR_PX},
            "detection": {"max_distance_px": float(RADIUS), "eligible": "status_ok_with_score_at_least_f0_threshold",
                          "order": ["maximum_cardinality", "minimum_exact_squared_distance", "lexicographic_detection_and_truth_ids"]},
            "track": {"minimum_matched_purity": float(PURITY), "same_label_required_at_all_selected_frames": True,
                      "conflicting_detection_reference": "ambiguous", "loss_eligible": "truth_labeled_and_front_end_stable"},
            "empty_common_set": "not_exact", "no_pair_window": "NA_and_not_exact",
            "required_before_truth_access": "complete_roster_and_frozen_public_inputs_predictions_and_failures_sha256",
            "invalid_batch": ["integrity_failure", "association_without_admission", "any_confirmation"],
            "stage_order": ["input_or_time", "front_end", "admission", "solver"],
            "stage_reason_order": [["INPUT_INVALID", "NO_COMPLETE_PAIRING", "TIME_OFF_TARGET", "TIME_NOT_ALIGNED"],
                                   ["NO_COMPLETE_TRACKS", "MISSING_OBSERVATION", "TRACK_COUNT_MISMATCH"],
                                   ["N_UNSUPPORTED"], ["WORKER_ERROR", "WORKER_TIMEOUT", "SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"]]}


class EvaluationInvalid(ValueError):
    """A source or frozen prediction integrity error, not a false match."""


def _require(condition, detail):
    if not condition:
        raise EvaluationInvalid(detail)


def _index(value):
    _require(type(value) is int and value >= 0, "Expected a nonnegative original index")
    return value


def _ratio(n, d):
    return n / d if d else None


@dataclass(frozen=True)
class TruthCamera:
    time_s: np.ndarray
    target_ids: frozenset[int]
    geometry: tuple[dict, ...]
    historical: tuple[frozenset, ...]


def truth_camera(source):
    """Validate fields before intersection; never treat malformed data as invisible."""
    time, ids, visible, uv, signal, neighbor = (np.asarray(source[k]) for k in FIELDS)
    _require(time.ndim == 1 and time.size > 0 and ids.ndim == 1 and ids.size > 0, "Invalid truth time/ID dimensions")
    _require(time.dtype.kind == "f" and np.isfinite(time).all() and np.all(time[1:] > time[:-1]), "Invalid truth times")
    _require(ids.dtype.kind in "iu" and np.all(ids > 0) and len(np.unique(ids)) == len(ids), "Invalid truth IDs")
    shape = (len(time), len(ids))
    _require(visible.shape == shape and visible.dtype.kind == "b" and uv.shape == (*shape, 2)
             and signal.shape == shape and neighbor.shape == shape
             and all(a.dtype.kind in "fiu" for a in (uv, signal, neighbor)), "Invalid truth field shapes or types")
    _require(np.isfinite(uv[visible]).all(), "Non-finite pixel for a geometrically visible target")
    _require(np.all(np.isfinite(signal[visible]) & (signal[visible] >= 0)), "Invalid historical signal field")
    _require(np.all(neighbor[visible] >= 0), "Invalid historical neighbor field")  # +Inf is valid.
    hist = visible & (signal >= MIN_ELECTRONS) & (neighbor >= MIN_NEIGHBOR_PX)
    labels = [int(i) for i in ids]
    return TruthCamera(time.copy(), frozenset(labels),
                       tuple({i: tuple(map(float, xy)) for i, xy, flag in zip(labels, coords, mask) if flag}
                             for coords, mask in zip(uv, visible)),
                       tuple(frozenset(i for i, flag in zip(labels, mask) if flag) for mask in hist))


def match_frame(detections, truth):
    """Maximize count, minimize exact binary64 squared distance, then lexicographic IDs."""
    if not detections or not truth:
        return {}
    det_ids, true_ids = sorted(detections), sorted(truth)
    xy_det = [tuple(Fraction(float(x)) for x in detections[i]) for i in det_ids]
    xy_true = [tuple(Fraction(float(x)) for x in truth[i]) for i in true_ids]
    distances = [[sum((p - q)**2 for p, q in zip(a, b)) for b in xy_true] for a in xy_det]
    allowed = [d for row in distances for d in row if d <= RADIUS**2]
    if not allowed:
        return {}
    scale = max(d.denominator for d in allowed)  # All denominators are powers of two.
    n, m = len(det_ids), len(true_ids)
    penalty = int(max(allowed) * scale) * min(n, m) + 1
    costs = [[int(d * scale) if d <= RADIUS**2 else None for d in row]
             + [penalty if j == i else None for j in range(n)] for i, row in enumerate(distances)]
    costs.extend([[0 if j == i else None for j in range(m)] + [0] * n for i in range(m)])
    solution = integer_assignment(costs)
    return {det_ids[i]: (true_ids[j], math.sqrt(float(distances[i][j])))
            for i, j in enumerate(solution.mapping[:n]) if j < m}


def _detections(frame, threshold):
    result = {}
    for i, peak in enumerate(frame["peaks"]):
        if peak["status"] != "ok":
            continue
        score = peak["score"]
        _require(type(score) in (int, float) and math.isfinite(score), "Invalid frozen detection score")
        if score < threshold:
            continue
        loc = peak["location"]
        point = (loc["u"], loc["v"])
        _require(all(type(x) in (int, float) and math.isfinite(x) for x in point), "Invalid frozen detection pixel")
        result[i] = point
    return result


def _frames_and_matches(frames, cameras, threshold):
    source_frames = {"A": {}, "B": {}}
    matches = {"A": {}, "B": {}}
    valid = {"A": {}, "B": {}}
    rows = []
    for frame in frames:
        side, index = frame["camera"], _index(frame["frame"])
        camera = cameras[side]
        _require(index not in source_frames[side] and index < len(camera.time_s)
                 and frame["timestamp_s"] == camera.time_s[index], "Truth time does not match a frozen original frame")
        source_frames[side][index] = frame["timestamp_s"]
        truth = camera.geometry[index]
        historical = camera.historical[index]
        det = _detections(frame, threshold)
        matched = match_frame(det, truth)
        matches[side][index] = matched
        valid[side][index] = set(det)
        hits = sum(target in historical for target, _ in matched.values())
        rows.append({"camera": side, "frame": index, "timestamp_s": frame["timestamp_s"],
                     "TP": len(matched), "FP": len(det) - len(matched), "FN": len(truth) - len(matched),
                     "historical_count": len(historical), "historical_hits": hits, "historical_misses": len(historical) - hits,
                     "matches": [{"detection": i, "target_id": target, "pixel_error": error}
                                 for i, (target, error) in matched.items()]})
    return source_frames, matches, valid, rows


def _selected(source_frames, pairs):
    selected = {"A": [], "B": []}
    for side, frames in source_frames.items():
        for pair in pairs:
            i = _index(pair[f"frame_{side.lower()}"])
            _require(i in frames and frames[i] == pair[f"time_{side.lower()}_s"], "Frozen pair refers to the wrong exposure")
            _require(not selected[side] or i > selected[side][-1], "Duplicate or nonmonotonic frozen paired frames")
            selected[side].append(i)
    return selected


def _label_tracks(tracks, matched, valid, selected):
    refs = {}
    owners = defaultdict(set)
    rows = []
    for track in tracks:
        tid = _index(track["track_id"])
        _require(tid not in refs and type(track["stable"]) is bool, "Invalid frozen track ID or stability flag")
        refs[tid] = [_reference(ref) for ref in track["observations"]]
        for ref in refs[tid]:
            owners[ref].add(tid)
    conflict = {ref: sorted(tids) for ref, tids in owners.items() if len(tids) > 1}
    stable = {}
    for track in tracks:
        tid = track["track_id"]
        observations = sorted(refs[tid])
        labels, unknown, seen_frames = {}, [], set()
        duplicate = False
        valid_count = 0
        for frame, det in observations:
            duplicate |= frame in seen_frames
            seen_frames.add(frame)
            if det not in valid.get(frame, ()):
                unknown.append([frame, det])
                continue
            valid_count += 1
            if det in matched[frame]:
                labels[frame] = matched[frame][det][0]
        counts = Counter(labels.values()).most_common()
        modes = [label for label, count in counts if count == counts[0][1]]
        majority = modes[0] if len(modes) == 1 else None
        n_match = len(labels)
        purity = Fraction(counts[0][1], n_match) if n_match else None
        conflicts = sorted(set(observations) & conflict.keys())
        selected_missing = [i for i in selected if i not in labels]
        identity = (majority if majority is not None and purity >= PURITY and selected and not unknown and not duplicate
                    and not conflicts and all(labels.get(i) == majority for i in selected) else None)
        if identity is not None and track["stable"]:
            stable[tid] = identity
        consecutive = list(labels.values())
        rows.append({"track_id": tid, "front_end_stable": track["stable"], "stable_id": identity,
                     "label_status": "stable" if identity is not None else "ambiguous",
                     "valid_frames": valid_count, "matched_frames": n_match, "matched_fraction": _ratio(n_match, valid_count),
                     "purity": float(purity) if purity is not None else None,
                     "id_switches": sum(a != b for a, b in zip(consecutive, consecutive[1:])),
                     "frame_labels": [{"frame": i, "target_id": j} for i, j in labels.items()],
                     "selected_unmatched_frames": selected_missing, "duplicate_frame_reference": duplicate,
                     "unknown_references": unknown, "conflicting_references": [list(r) for r in conflicts]})
    return stable, rows, [{"frame": i, "detection": j, "track_ids": tids} for (i, j), tids in sorted(conflict.items())]


def _reference(ref):
    _require(isinstance(ref, (list, tuple)) and len(ref) == 2, "Invalid frozen observation reference")
    return tuple(map(_index, ref))


def _evaluable_prediction(prediction, admitted):
    if prediction is None:
        return [], False
    _require(admitted, "Association executed without admission")
    _require(prediction["confirmation_policy"] == "candidate_only"
             and prediction["state"] in ("candidate_only", "undetermined"), "Invalid candidate state")
    edges = prediction["predicted_mapping"]
    _require(isinstance(edges, list) and (prediction["state"] == "candidate_only" or not edges), "Invalid edge payload")
    return edges, prediction["state"] == "candidate_only"


def _edges(edges, stable, common, frozen_ids):
    used_a, used_b, used_targets = set(), set(), set()
    invalid = False
    rows = []
    for edge in edges:
        target = None
        if not isinstance(edge, list) or len(edge) != 2 or any(type(i) is not int or i < 0 for i in edge):
            invalid = True
            reason = "MALFORMED_EDGE"
        else:
            a, b = edge
            if a in used_a or b in used_b:
                invalid = True
            used_a.add(a)
            used_b.add(b)
            left, right = stable["A"].get(a), stable["B"].get(b)
            if a not in frozen_ids["A"] or b not in frozen_ids["B"]:
                invalid = True
                reason = "UNKNOWN_TRACK"
            elif left is None or right is None:
                reason = "AMBIGUOUS_TRACK"
            elif left != right:
                reason = "WRONG_IDENTITY"
            elif left not in common:
                reason = "NOT_COMMON"
            elif left in used_targets:
                reason = "DUPLICATE_IDENTITY"
            else:
                target, reason = left, None
                used_targets.add(target)
        rows.append({"edge": edge, "target_id": target, "fp_reason": reason})
    return used_targets, invalid, rows


def score_scene(*, frames, tracks, selected_exposures, truth, threshold, admitted, prediction, frozen_ids):
    """Score one frozen roster row, including a refused or interrupted prediction."""
    _require(set(truth) == {"A", "B"} and truth["A"].target_ids == truth["B"].target_ids, "Truth rosters differ")
    edges, present = _evaluable_prediction(prediction, admitted)
    _require(not admitted or selected_exposures, "Admission without an evaluable original pair window")
    _require(not selected_exposures or len(selected_exposures) == 2, "Expected exactly two paired exposures")
    source_frames, matched, valid, det_rows = _frames_and_matches(frames, truth, threshold)
    selected = _selected(source_frames, selected_exposures or [])
    stable, track_rows, conflicts = {}, {}, {}
    for side in ("A", "B"):
        stable[side], track_rows[side], conflicts[side] = _label_tracks(tracks[side], matched[side], valid[side], selected[side])
    out = {"scene_exact": False, "prediction_present": present, "admitted": admitted, "declared_edges": len(edges),
           "detections": det_rows, "tracks": track_rows, "detection_reference_conflicts": conflicts}
    if not selected_exposures:
        return {**out, "window": "NA", "common_ids": None, "historical_common_ids": None, "edges": None, "losses": None}
    common = set.intersection(*(set(truth[c].geometry[i]) for c in ("A", "B") for i in selected[c]))
    historical = set.intersection(*(set(truth[c].historical[i]) for c in ("A", "B") for i in selected[c]))
    tp_ids, invalid, edge_rows = _edges(edges, stable, common, frozen_ids)
    tp, fp, fn = len(tp_ids), len(edges) - len(tp_ids), len(common) - len(tp_ids)
    shared_tracks = common & set(stable["A"].values()) & set(stable["B"].values())
    shared_tracks_passed = shared_tracks if admitted else set()
    tp_hist = len(historical & tp_ids)
    return {**out, "window": "defined", "common_ids": sorted(common), "historical_common_ids": sorted(historical),
            "empty_common_set": not common, "scene_exact": bool(common and present and not invalid and fn == fp == 0),
            "edges": {"TP": tp, "FP": fp, "FN": fn, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
                      "TP_hist": tp_hist, "recall_hist": _ratio(tp_hist, len(historical)),
                      "mapping_invalid": invalid, "details": edge_rows},
            "losses": {"front_end": len(common) - len(shared_tracks), "admission": len(shared_tracks - shared_tracks_passed),
                       "association_misses": len(shared_tracks_passed) - tp, "extra_edges": fp}}
