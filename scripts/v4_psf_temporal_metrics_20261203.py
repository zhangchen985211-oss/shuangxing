"""Score artificial 2D sequences without loading project data or project labels.

``score_case(public_case, labels, prediction)`` returns a JSON-compatible dict
with exactly six top-level keys:

* ``point_counts``: ``TP``, ``FP``, ``FN``, ``precision``, ``recall``. Every peak
  in the selected source is scored, even if no returned track uses it. Per-frame
  one-to-one geometric matches first maximize cardinality within radius 0.35
  (inclusive), then minimize total Euclidean distance.
* ``eligible_tracks``, ``pure_complete_identity_ids``,
  ``impure_eligible_tracks``, ``identity_switches_eligible``. An eligible track
  is stable and contains both selected endpoint frames; intermediate frames
  need not all be present. Purity requires every observation to have the same
  non-null source-specific origin. Only required identities receive complete
  identity credit, deduplicated and sorted. Switches compare successive
  non-null origins in an eligible track, including across intervening clutter.
* ``association_counts``: the same count/ratio keys as ``point_counts``, for all unordered
  observation pairs within every returned track, including unstable and
  endpoint-incomplete tracks. A true pair has equal, non-null origins. The
  recall denominator contains all equal-origin pairs visible in the selected
  source, including peaks omitted from tracks and non-required identities.

Association measures identity consistency, independently of point geometry:
an accurately located peak can be assigned the wrong identity, and a poorly
located peak can retain its correct origin. Origins from baseline and refined
are independent; neither geometric matching nor the other stream relabels them.
All zero-denominator ratios are ``None`` (JSON null). Malformed shapes and
missing, repeated, out-of-range, or non-increasing references raise ValueError.
References use explicit frame IDs and zero-based peak slots, not list positions
as frame IDs. A peak may occur at most once across all returned tracks.
"""

from __future__ import annotations

from collections import Counter
from math import hypot, isfinite
from numbers import Real
from typing import Any

from scipy.optimize import linear_sum_assignment


POINT_MATCHING_RADIUS = 0.35


def _object(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    return value


def _array(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{where} must be an array")
    return value


def _field(obj: dict, key: str, where: str) -> Any:
    if key not in obj:
        raise ValueError(f"{where}.{key} is required")
    return obj[key]


def _integer(value: Any, where: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be an integer")
    if nonnegative and value < 0:
        raise ValueError(f"{where} must be nonnegative")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{where} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{where} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"{where} must be a finite number")
    return result


def _read_stream(value: Any, where: str) -> dict[int, list[tuple[float, float]]]:
    frames = _array(value, where)
    result = {}
    previous = -1
    for index, raw in enumerate(frames):
        path = f"{where}[{index}]"
        frame = _object(raw, path)
        frame_id = _integer(_field(frame, "frame", path), f"{path}.frame", nonnegative=True)
        if frame_id <= previous:
            raise ValueError(f"{where} frame IDs must be unique and strictly increasing")
        previous = frame_id
        _number(_field(frame, "timestamp_s", path), f"{path}.timestamp_s")
        points = []
        for slot, raw_peak in enumerate(_array(_field(frame, "peaks", path), f"{path}.peaks")):
            peak_path = f"{path}.peaks[{slot}]"
            peak = _object(raw_peak, peak_path)
            location = _object(_field(peak, "location", peak_path), f"{peak_path}.location")
            points.append(tuple(
                _number(_field(location, axis, f"{peak_path}.location"), f"{peak_path}.location.{axis}")
                for axis in ("u", "v")
            ))
        result[frame_id] = points
    return result


def _read_truth(value: Any, frame_ids: list[int]) -> dict[int, list[tuple[float, float]]]:
    result = {}
    for index, raw in enumerate(_array(value, "labels.truth_frames")):
        path = f"labels.truth_frames[{index}]"
        frame = _object(raw, path)
        frame_id = _integer(_field(frame, "frame", path), f"{path}.frame", nonnegative=True)
        if frame_id in result:
            raise ValueError("labels.truth_frames contains duplicate frame IDs")
        identities = set()
        points = []
        for slot, raw_point in enumerate(_array(_field(frame, "points", path), f"{path}.points")):
            point_path = f"{path}.points[{slot}]"
            point = _object(raw_point, point_path)
            identity = _integer(_field(point, "identity", point_path), f"{point_path}.identity")
            if identity in identities:
                raise ValueError(f"{path} contains duplicate truth identities")
            identities.add(identity)
            xy = _array(_field(point, "xy", point_path), f"{point_path}.xy")
            if len(xy) != 2:
                raise ValueError(f"{point_path}.xy must contain two coordinates")
            points.append(tuple(_number(c, f"{point_path}.xy[{i}]") for i, c in enumerate(xy)))
        result[frame_id] = points
    if set(result) != set(frame_ids):
        raise ValueError("labels.truth_frames must cover exactly the public frame IDs")
    return result


def _read_origins(value: Any, streams: dict) -> dict[str, dict[tuple[int, int], int | None]]:
    origins = _object(value, "labels.origins")
    result = {}
    for source, frames in streams.items():
        path = f"labels.origins.{source}"
        rows = _array(_field(origins, source, "labels.origins"), path)
        if len(rows) != len(frames):
            raise ValueError(f"{path} must have one row per source frame")
        by_reference = {}
        for row_index, (frame_id, peaks) in enumerate(frames.items()):
            row = _array(rows[row_index], f"{path}[{row_index}]")
            if len(row) != len(peaks):
                raise ValueError(f"{path}[{row_index}] must have one origin per peak")
            for slot, identity in enumerate(row):
                if identity is not None:
                    _integer(identity, f"{path}[{row_index}][{slot}]")
                by_reference[frame_id, slot] = identity
        result[source] = by_reference
    return result


def _point_matches(predicted: list, truth: list) -> list[tuple[int, int]]:
    """Return (peak slot, truth slot) matches, with cardinality before distance."""
    if not predicted or not truth:
        return []
    # Every row has its own available dummy. A lost real match costs more than
    # all possible normalized real distances combined, enforcing lexicography.
    unmatched_cost = min(len(predicted), len(truth)) + 1
    distances = [[hypot(p[0] - t[0], p[1] - t[1]) for t in truth] for p in predicted]
    costs = [
        [d / POINT_MATCHING_RADIUS if d <= POINT_MATCHING_RADIUS else 2 * unmatched_cost for d in row]
        + [unmatched_cost] * len(predicted)
        for row in distances
    ]
    rows, columns = linear_sum_assignment(costs)
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if column < len(truth) and distances[row][column] <= POINT_MATCHING_RADIUS
    ]


def _counts(tp: int, fp: int, fn: int) -> dict:
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def _pairs(count: int) -> int:
    return count * (count - 1) // 2


def score_case(public_case: dict, labels: dict, prediction: dict) -> dict:
    """Validate and score an in-memory artificial sequence; see module contract."""
    public_case = _object(public_case, "public_case")
    labels = _object(labels, "labels")
    prediction = _object(prediction, "prediction")
    for key in ("id", "group"):
        value = _field(public_case, key, "public_case")
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError(f"public_case.{key} must be a string or integer")
    streams = {
        source: _read_stream(_field(public_case, f"{source}_frames", "public_case"), f"public_case.{source}_frames")
        for source in ("baseline", "refined")
    }
    frame_ids = list(streams["baseline"])
    if frame_ids != list(streams["refined"]):
        raise ValueError("baseline and refined must have the same ordered frame IDs")
    for frame_id in frame_ids:
        if len(streams["baseline"][frame_id]) != len(streams["refined"][frame_id]):
            raise ValueError("baseline and refined must have the same peak slot counts per frame")
    endpoints = _array(_field(public_case, "selected_frames", "public_case"), "public_case.selected_frames")
    if len(endpoints) != 2:
        raise ValueError("public_case.selected_frames must contain two endpoints")
    for endpoint in endpoints:
        _integer(endpoint, "public_case.selected_frames endpoint", nonnegative=True)
        if endpoint not in streams["baseline"]:
            raise ValueError("public_case.selected_frames endpoint references a missing frame")
    if endpoints[0] > endpoints[1]:
        raise ValueError("public_case.selected_frames endpoints must be increasing")
    truth = _read_truth(_field(labels, "truth_frames", "labels"), frame_ids)
    all_origins = _read_origins(_field(labels, "origins", "labels"), streams)
    required = _array(_field(labels, "required_identities", "labels"), "labels.required_identities")
    for identity in required:
        _integer(identity, "labels.required_identities entry")
    if len(required) != len(set(required)):
        raise ValueError("labels.required_identities must be unique")
    required = set(required)
    source = _field(prediction, "source", "prediction")
    if not isinstance(source, str) or source not in streams:
        raise ValueError("prediction.source must be baseline or refined")
    frames, origins = streams[source], all_origins[source]
    tracking = _object(_field(prediction, "tracking", "prediction"), "prediction.tracking")
    tracks = _array(_field(tracking, "tracks", "prediction.tracking"), "prediction.tracking.tracks")
    _array(_field(tracking, "events", "prediction.tracking"), "prediction.tracking.events")

    eligible = impure = switches = pair_tp = pair_fp = 0
    pure_ids, used_references, track_ids = set(), set(), set()
    for index, raw in enumerate(tracks):
        path = f"prediction.tracking.tracks[{index}]"
        track = _object(raw, path)
        track_id = _field(track, "track_id", path)
        if isinstance(track_id, bool) or not isinstance(track_id, (str, int)):
            raise ValueError(f"{path}.track_id must be a string or integer")
        if track_id in track_ids:
            raise ValueError("track_id values must be unique")
        track_ids.add(track_id)
        stable = _field(track, "stable", path)
        if not isinstance(stable, bool):
            raise ValueError(f"{path}.stable must be a boolean")
        observations = _array(_field(track, "observations", path), f"{path}.observations")
        track_frames, identities = set(), []
        previous = -1
        for obs_index, raw_ref in enumerate(observations):
            ref_path = f"{path}.observations[{obs_index}]"
            ref = _array(raw_ref, ref_path)
            if len(ref) != 2:
                raise ValueError(f"{ref_path} must contain a frame ID and peak slot")
            frame_id = _integer(ref[0], f"{ref_path}.frame", nonnegative=True)
            slot = _integer(ref[1], f"{ref_path}.peak", nonnegative=True)
            reference = (frame_id, slot)
            if reference not in origins:
                raise ValueError(f"{ref_path} references a missing frame or peak slot")
            if reference in used_references:
                raise ValueError(f"{ref_path} is a duplicate observation reference across tracks or within a track")
            if frame_id <= previous:
                raise ValueError(f"{path} observation frame IDs must be strictly increasing")
            previous = frame_id
            used_references.add(reference)
            track_frames.add(frame_id)
            identities.append(origins[reference])
        frequencies = Counter(identity for identity in identities if identity is not None)
        true_pairs = sum(_pairs(count) for count in frequencies.values())
        pair_tp += true_pairs
        pair_fp += _pairs(len(identities)) - true_pairs
        if stable and all(endpoint in track_frames for endpoint in endpoints):
            eligible += 1
            pure = bool(identities) and identities[0] is not None and all(identity == identities[0] for identity in identities)
            if pure:
                if identities[0] in required:
                    pure_ids.add(identities[0])
            else:
                impure += 1
            known = [identity for identity in identities if identity is not None]
            switches += sum(left != right for left, right in zip(known, known[1:]))

    point_tp = sum(len(_point_matches(peaks, truth[frame_id])) for frame_id, peaks in frames.items())
    point_fp = sum(len(peaks) for peaks in frames.values()) - point_tp
    point_fn = sum(len(points) for points in truth.values()) - point_tp
    visible_counts = Counter(identity for identity in origins.values() if identity is not None)
    pair_fn = sum(_pairs(count) for count in visible_counts.values()) - pair_tp
    return {
        "point_counts": _counts(point_tp, point_fp, point_fn),
        "association_counts": _counts(pair_tp, pair_fp, pair_fn),
        "eligible_tracks": eligible,
        "pure_complete_identity_ids": sorted(pure_ids),
        "impure_eligible_tracks": impure,
        "identity_switches_eligible": switches,
    }
