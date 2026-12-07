"""Strict v3 public JSONL reader: no truth, index, or design-label access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from dualstar.schema import InputError, TrackletBatch

SCENE_KEYS = frozenset({"epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s"})


def _finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise InputError("INPUT_INVALID", f"{label} must be a finite number")
    return float(value)


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def read_scene(
    public_path: Path,
    policy=None,
    *,
    scene_id: str | None = None,
    normalization_tolerance: float = 1e-8,
) -> TrackletBatch:
    """Read exactly one public file. Missing observations remain explicit masks."""
    path = Path(public_path)
    if policy is not None:
        normalization_tolerance = float(getattr(policy, "normalization_tolerance", normalization_tolerance))
    raw = path.read_bytes()
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError as exc:
        raise InputError("INPUT_INVALID", "Not UTF-8") from exc
    rows = []
    seen = set()
    norm_errors = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            raise InputError("INPUT_INVALID", f"Empty JSONL line {number}")
        try:
            row = json.loads(line, parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
        except (ValueError, TypeError) as exc:
            raise InputError("INPUT_INVALID", f"Invalid JSON line {number}") from exc
        if not isinstance(row, dict) or set(row) != SCENE_KEYS:
            raise InputError("INPUT_INVALID", f"Unexpected observation keys at line {number}")
        if type(row["epoch"]) is not int or row["epoch"] < 0:
            raise InputError("INPUT_INVALID", "epoch must be a nonnegative integer")
        if row["camera"] not in ("A", "B"):
            raise InputError("INPUT_INVALID", "camera must be A or B")
        if type(row["tracklet"]) is not int or row["tracklet"] < 0:
            raise InputError("INPUT_INVALID", "tracklet must be a nonnegative opaque integer")
        key = (row["camera"], row["epoch"], row["tracklet"])
        if key in seen:
            raise InputError("INPUT_INVALID", f"Duplicate observation {key}")
        seen.add(key)
        if not isinstance(row["bearing"], list) or len(row["bearing"]) != 3:
            raise InputError("INPUT_INVALID", "bearing must be a length-three vector")
        bearing = np.array([_finite_number(v, "bearing") for v in row["bearing"]])
        norm = float(np.linalg.norm(bearing))
        error = abs(norm - 1.0)
        if norm == 0 or error > normalization_tolerance:
            raise InputError("INPUT_INVALID", f"bearing norm {norm} is outside tolerance")
        norm_errors.append(error)
        sigma = _finite_number(row["sigma_rad"], "sigma_rad")
        if sigma <= 0:
            raise InputError("INPUT_INVALID", "sigma_rad must be positive")
        row["bearing"] = bearing / norm
        row["sigma_rad"] = sigma
        row["frame_time_s"] = _finite_number(row["frame_time_s"], "frame_time_s")
        rows.append(row)
    if not rows:
        raise InputError("INPUT_INVALID", "Scene has no observations")
    epochs = sorted({row["epoch"] for row in rows})
    if epochs != list(range(len(epochs))):
        raise InputError("INPUT_INVALID", "epoch IDs must be contiguous from zero")
    by_camera = {}
    for camera in ("A", "B"):
        ids = sorted({row["tracklet"] for row in rows if row["camera"] == camera})
        if not ids:
            raise InputError("INPUT_INVALID", f"No {camera} observations")
        n, k = len(ids), len(epochs)
        index = {value: i for i, value in enumerate(ids)}
        bearing = np.zeros((k, n, 3), dtype=np.float64)
        sigma = np.zeros((k, n), dtype=np.float64)
        times = np.zeros((k, n), dtype=np.float64)
        valid = np.zeros((k, n), dtype=bool)
        for row in rows:
            if row["camera"] != camera:
                continue
            ep, i = row["epoch"], index[row["tracklet"]]
            bearing[ep, i] = row["bearing"]
            sigma[ep, i] = row["sigma_rad"]
            times[ep, i] = row["frame_time_s"]
            valid[ep, i] = True
        for i in range(n):
            observed_times = times[valid[:, i], i]
            if np.any(np.diff(observed_times) <= 0):
                raise InputError("INPUT_INVALID", "Observation times are not strictly increasing")
        by_camera[camera] = (np.array(ids, dtype=np.int64), bearing, sigma, times, valid)
    a, b = by_camera["A"], by_camera["B"]
    return TrackletBatch(
        scene_id=scene_id or path.stem,
        epochs=np.array(epochs, dtype=np.int64),
        tracklet_ids_a=a[0], tracklet_ids_b=b[0],
        bearing_a=a[1], bearing_b=b[1],
        sigma_a_rad=a[2], sigma_b_rad=b[2],
        times_a_s=a[3], times_b_s=b[3], valid_a=a[4], valid_b=b[4],
        input_hash=hashlib.sha256(raw).hexdigest(),
        normalization_adjustments=sum(error != 0 for error in norm_errors),
        max_norm_error=max(norm_errors),
    )


def read_public_meta(path: Path) -> dict:
    meta = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
    if set(meta) != {"schema_version", "fov_half_deg", "window_s", "note"}:
        raise InputError("INPUT_INVALID", "Unexpected public meta keys")
    if meta["schema_version"] != "v3.2":
        raise InputError("INPUT_INVALID", "Unsupported v3 schema version")
    if _finite_number(meta["window_s"], "window_s") <= 0:
        raise InputError("INPUT_INVALID", "window_s must be positive")
    if not 0 < _finite_number(meta["fov_half_deg"], "fov_half_deg") < 180:
        raise InputError("INPUT_INVALID", "Invalid fov_half_deg")
    return {key: value for key, value in meta.items() if key != "note"}
