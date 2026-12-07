"""Adapt frozen public F0 observations, without a solver noise policy."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import re

import numpy as np

from dualstar.geometry.essential import tangent_basis
from dualstar.io.v4_reader import PublicCamera, sequence_id
from dualstar.schema import TrackletBatch


PROTOCOL = "v4-f0-raw-tracklets-v1"
POLICY_UNSET = "V4_QUALITY_POLICY_UNSET"
TIME_TOLERANCE_S = 1e-8
SUPPORTED_N = (5, 6, 7, 8)
SUPPORTED_K = (2, 3)
_TOL = 1e-8
INPUT_ERRORS = (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, np.linalg.LinAlgError)


class RawTrackletBatch(TrackletBatch):
    """Staged observations that deliberately fail the schema's core gate."""

    def core_reasons(self, *args, **kwargs):
        return [*super().core_reasons(*args, **kwargs), POLICY_UNSET]


@dataclass(frozen=True)
class _CameraBatch:
    ids: np.ndarray
    times: np.ndarray
    bearing: np.ndarray
    valid: np.ndarray
    sigma: np.ndarray
    cov: np.ndarray
    originals: list
    norm_errors: list[float]
    complete_tracks: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(x):
    _require(type(x) in (int, float) and math.isfinite(x), "Expected finite numeric measurement")
    return float(x)


def _index(x):
    _require(type(x) is int and 0 <= x <= np.iinfo(np.int64).max, "Invalid frame, peak or track index")
    return x


def _array(value, shape):
    a = np.asarray(value, dtype=object)
    _require(a.shape == shape, f"Expected a measurement array of shape {shape}")
    return np.array([_number(x) for x in a.flat]).reshape(shape)


def _eigenvalues(cov):
    _require(np.isfinite(cov).all() and np.array_equal(cov, cov.T), "Covariance is not finite and symmetric")
    values = np.linalg.eigvalsh(cov)
    _require(np.isfinite(values).all() and values[0] > 0, "Covariance is not positive definite")
    return values


def _symmetric(matrix):
    return 0.5 * matrix + 0.5 * matrix.T


def _measurement(peak, camera, inverse_k):
    loc = peak["location"]
    u, v = _number(loc["u"]), _number(loc["v"])
    _require(0 <= u < camera.width and 0 <= v < camera.height, "Localization is outside the camera frame")
    raw_bearing = _array(loc["bearing"], (3,))
    norm = np.linalg.norm(raw_bearing)
    error = abs(float(norm) - 1.)
    _require(error <= _TOL and raw_bearing[2] > 0, "Bearing is not a forward unit ray")
    b = raw_bearing / norm
    r = inverse_k @ [u, v, 1.]
    length = np.linalg.norm(r)
    _require(np.allclose(b, r / length, atol=1e-10, rtol=0), "Bearing does not match the original pixels")
    basis = _array(loc["tangent_basis"], (3, 2))
    _require(np.allclose(basis.T @ basis, np.eye(2), atol=_TOL, rtol=0)
             and np.allclose(np.cross(*basis.T), b, atol=_TOL, rtol=0), "Invalid localization tangent basis")
    px = _array(loc["covariance_px2"], (2, 2))
    raw_cov = _array(loc["covariance_tangent_rad2"], (2, 2))
    _eigenvalues(px)
    raw_scale = _eigenvalues(raw_cov)[-1]
    jac = (np.eye(3) - np.outer(b, b)) @ inverse_k[:, :2] / length
    j_local = basis.T @ jac
    propagated = j_local @ px @ j_local.T
    _require(np.allclose(propagated / raw_scale, raw_cov / raw_scale, atol=_TOL, rtol=0),
             "Tangent covariance does not match pixel propagation")
    # Geometry uses the least-parallel-axis basis, not necessarily the F0 basis.
    rotate = tangent_basis(b).T @ basis
    cov = _symmetric(rotate @ raw_cov @ rotate.T)
    eigen = _eigenvalues(cov)
    provenance = deepcopy({key: loc[key] for key in ("u", "v", "bearing", "tangent_basis", "covariance_px2",
                                                     "covariance_tangent_rad2", "residual_rms_adu")})
    _require(_number(provenance["residual_rms_adu"]) >= 0, "Negative localization residual")
    provenance.update(score=peak["score"], flags=dict(peak["flags"]))
    return b, cov, float(np.sqrt(eigen[-1])), error, provenance


def _reference(frames, ref, threshold):
    _require(isinstance(ref, list) and len(ref) == 2, "Invalid frame/peak reference")
    i, j = map(_index, ref)
    frame = frames[i]
    peak = frame["peaks"][j]
    flags = peak["flags"]
    _require(peak["status"] == "ok" and _number(peak["score"]) >= threshold
             and flags.keys() == {"edge", "saturated", "merged"} and all(x is False for x in flags.values()),
             "Tracked source is not an eligible original localization")
    return i, j, frame, peak


def _camera_batch(camera, inverse_k, pairs, frames, tracks, handoff, threshold, side):
    ids = [j for j, tr in enumerate(tracks) if tr["stable"] is True]
    size = len(pairs), len(ids)
    bearing = np.zeros((*size, 3))
    cov = np.zeros((*size, 2, 2))
    sigma = np.zeros(size)
    valid = np.zeros(size, dtype=bool)
    times = np.array([p[f"time_{side}_s"] for p in pairs])
    selected = {p[f"frame_{side}"]: k for k, p in enumerate(pairs)}
    pixels = [[None] * size[1] for _ in pairs]
    columns = {tid: col for col, tid in enumerate(ids)}
    errors, eligible, rejected, seen = [], [], [], set()
    for tid, track in enumerate(tracks):
        _require(_index(track["track_id"]) == tid and type(track["stable"]) is bool
                 and track["observations"], "Invalid anonymous track ID, status or observation list")
        previous = -1
        observations = {}
        for ref in track["observations"]:
            i, j, frame, peak = _reference(frames, ref, threshold)
            _require(i > previous and (i, j) not in seen, "Duplicate or nonmonotonic track observation")
            previous = i
            seen.add((i, j))
            if i not in selected:
                continue
            epoch = selected[i]
            _require(_number(frame["timestamp_s"]) == times[epoch], "Tracked time differs from original exposure")
            observations[i] = {"frame": i, "timestamp_s": float(times[epoch]), "peak": j,
                               "location": peak["location"]}
            if tid in columns:
                col = columns[tid]
                b, c, s, err, provenance = _measurement(peak, camera, inverse_k)
                bearing[epoch, col], cov[epoch, col], sigma[epoch, col] = b, c, s
                valid[epoch, col] = True
                errors.append(err)
                pixels[epoch][col] = {"frame": i, "peak": j, "timestamp_s": float(times[epoch]), **provenance}
        missing = [i for i in selected if i not in observations]
        if track["stable"] and not missing:
            eligible.append({"track_id": tid, "observations": [observations[i] for i in selected]})
        else:
            rejected.append({"track_id": tid, "stable": track["stable"], "missing_selected_frames": missing})
    _require(handoff == {"eligible": eligible, "rejected": rejected}, "Frozen handoff differs from raw observations")
    arrays = (np.asarray(ids, dtype=np.int64), np.broadcast_to(times[:, None], size), bearing, valid, sigma, cov)
    for a in arrays:
        a.flags.writeable = False
    return _CameraBatch(*arrays, pixels, errors, len(eligible))


def serialize_batch(batch: RawTrackletBatch) -> dict:
    """JSON layout of the actual batch; non-observations have no numeric data."""
    out = {key: getattr(batch, key) for key in ("scene_id", "protocol_version", "input_hash",
                                               "normalization_adjustments", "max_norm_error", "quality_flags")}
    out["epochs"] = batch.epochs.tolist()
    for side in ("a", "b"):
        valid = getattr(batch, f"valid_{side}")
        for attr in (f"tracklet_ids_{side}", f"times_{side}_s", f"valid_{side}"):
            out[attr] = getattr(batch, attr).tolist()
        for key in (f"bearing_{side}", f"sigma_{side}_rad", f"covariance_{side}_tangent"):
            out[key] = [[value.tolist() if ok else None for value, ok in zip(row, mask)]
                        for row, mask in zip(getattr(batch, key), valid)]
    return out


def _pairs(window, frames_by_camera):
    pairs = window["pairs"]
    _require(type(window["k"]) is int and window["k"] in SUPPORTED_K, "Unsupported v4 epoch count")
    if not pairs:
        _require(window["status"] == "no_complete_pairing", "Missing frozen exposures")
        return []
    _require(window["status"] == "paired" and len(pairs) == window["k"], "Invalid frozen exposure pair count")
    _require(all(p.keys() == {"target_s", "frame_a", "frame_b", "time_a_s", "time_b_s"} for p in pairs),
             "Unexpected exposure pair fields")
    targets = [_number(p["target_s"]) for p in pairs]
    for side in ("a", "b"):
        ids = [_index(p[f"frame_{side}"]) for p in pairs]
        ts = [_number(p[f"time_{side}_s"]) for p in pairs]
        _require(all(x < y for seq in (ids, ts, targets) for x, y in zip(seq, seq[1:])),
                 "Repeated or nonmonotonic selected exposures")
        frames = frames_by_camera[side.upper()]
        _require(all(_number(frames[i]["timestamp_s"]) == t for i, t in zip(ids, ts)),
                 "Selected exposure differs from original frame time")
    return pairs


def adapt_window(scene_id, camera: PublicCamera, frames_by_camera, window, variant, handoff, source_sha256):
    """Return a raw TrackletBatch and a disposition; never supply a common sigma."""
    sequence_id(scene_id)
    _require(re.fullmatch(r"[0-9a-f]{64}", source_sha256), "Invalid source receipt digest")
    threshold = _number(variant["threshold"])
    _require(threshold > 0 and handoff["k"] == window["k"], "Wrong threshold or window")
    pairs = _pairs(window, frames_by_camera)
    if not pairs:
        _require(handoff["status"] == "no_complete_pairing" and handoff["reasons"] == ["NO_COMPLETE_PAIRING"]
                 and not handoff["cameras"], "Frozen handoff differs from missing pair status")
        return None, _disposition("structural_reject", ["NO_COMPLETE_PAIRING"])

    inverse_k = np.linalg.inv(camera.intrinsics)
    a, b = (_camera_batch(camera, inverse_k, pairs, frames_by_camera[side.upper()],
                          variant["tracking"][side.upper()]["tracks"], handoff["cameras"][side.upper()],
                          threshold, side) for side in ("a", "b"))
    counts = [a.complete_tracks, b.complete_tracks]
    reasons = []
    if not all(counts):
        reasons.append("NO_COMPLETE_TRACKS")
    if not np.all(a.valid) or not np.all(b.valid):
        reasons.append("MISSING_OBSERVATION")
    if counts[0] != counts[1]:
        reasons.append("TRACK_COUNT_MISMATCH")
    if any(n not in SUPPORTED_N for n in counts):
        reasons.append("N_UNSUPPORTED")
    if any(abs(p["time_a_s"] - p["time_b_s"]) > TIME_TOLERANCE_S for p in pairs):
        reasons.append("TIME_NOT_ALIGNED")
    _require(handoff["reasons"] == reasons
             and handoff["status"] == ("inapplicable" if reasons else "complete_public_tracks"),
             "Frozen handoff disposition differs from reconstructed observations")
    errors = a.norm_errors + b.norm_errors
    epochs = np.arange(window["k"], dtype=np.int64)
    epochs.flags.writeable = False
    batch = RawTrackletBatch(
        scene_id=scene_id, epochs=epochs, times_a_s=a.times, times_b_s=b.times,
        tracklet_ids_a=a.ids, tracklet_ids_b=b.ids, bearing_a=a.bearing, bearing_b=b.bearing,
        valid_a=a.valid, valid_b=b.valid, sigma_a_rad=a.sigma, sigma_b_rad=b.sigma,
        input_hash="", protocol_version=PROTOCOL, normalization_adjustments=sum(err != 0 for err in errors),
        max_norm_error=max(errors, default=0.), covariance_a_tangent=a.cov, covariance_b_tangent=b.cov,
        quality_flags={"tracking_result_sha256": source_sha256, "f0_threshold": threshold,
                       "duration_s": window["duration_s"], "selected_exposures": deepcopy(pairs),
                       "original_observations_a": a.originals, "original_observations_b": b.originals,
                       "covariance_basis": "dualstar.geometry.essential.tangent_basis",
                       "sigma_policy": "per_observation_principal_sigma_uninflated_not_for_objective_v1"},
    )
    semantic = serialize_batch(batch)
    del semantic["input_hash"]
    digest = sha256(json.dumps(semantic, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    batch = replace(batch, input_hash=digest)
    core_reasons = batch.core_reasons()
    quality_reasons = [reason for reason in core_reasons if reason in ("SIGMA_POLICY_MISMATCH", POLICY_UNSET)]
    reasons.extend(reason for reason in core_reasons if reason not in reasons and reason not in quality_reasons)
    scale = np.concatenate((a.sigma[a.valid], b.sigma[b.valid]))
    largest_sigma = float(np.max(scale)) if scale.size else None
    diagnostics = {"valid_observations": int(scale.size), "stable_tracks": [batch.n_a, batch.n_b],
                   "complete_selected_tracks": counts,
                   "max_principal_sigma_rad": largest_sigma,
                   "median_max_track_angle_rad": None, "motion_over_raw_max_sigma": None}
    if not reasons:
        angles = []
        for bearings in (batch.bearing_a, batch.bearing_b):
            angular_shift = np.arctan2(np.linalg.norm(np.cross(bearings[0], bearings[1:]), axis=-1),
                                       np.sum(bearings[0] * bearings[1:], axis=-1))
            angles.extend(np.max(angular_shift, axis=0))
        angle = float(np.median(angles))
        diagnostics.update(median_max_track_angle_rad=angle, motion_over_raw_max_sigma=angle / largest_sigma)
    return batch, {**_disposition("structural_reject" if reasons else "blocked_by_quality_policy", reasons, quality_reasons),
                   "diagnostics": diagnostics}


def _disposition(status, reasons, quality=()):
    return {"status": status, "structural_reasons": reasons, "quality_reasons": list(quality),
            "primary_reason": (list(reasons) + list(quality))[0], "solver_ready": False}


def _frame_lookup(entries):
    frames = {"A": {}, "B": {}}
    for entry in entries:
        i, t = _index(entry["frame"]), _number(entry["timestamp_s"])
        side = frames[entry["camera"]]
        if side:
            previous = next(reversed(side))
            _require(i == previous + 1 and t > side[previous]["timestamp_s"],
                     "Duplicate or nonmonotonic source frame or time")
        side[i] = entry
    return frames


def _invalid(exc):
    return {**_disposition("input_invalid", ["INPUT_INVALID"]), "detail": str(exc)}


def invalid_windows(configuration, exc):
    return [{"threshold": t, "k": k, **_invalid(exc), "batch": None}
            for t in configuration["thresholds"] for k in configuration["epochs"]]


def adapt_result(payload, camera, configuration, source_sha256):
    """Build all registered views; data-invalid windows remain in the output grid."""
    sid = sequence_id(payload["opaque_id"])
    duration, epochs, thresholds = (configuration[key] for key in ("primary_duration_s", "epochs", "thresholds"))
    try:
        primary = [w for w in payload["windows"] if w["duration_s"] == duration]
        _require([w["k"] for w in primary] == epochs, "Frozen primary windows differ from the adaptation grid")
        _require([v["threshold"] for v in payload["variants"]] == thresholds, "Frozen thresholds differ from the grid")
        _require(all([w["k"] for w in v["windows"]] == epochs for v in payload["variants"]),
                 "Frozen handoffs differ from the epoch grid")
        frames = _frame_lookup(payload["frames"])
    except INPUT_ERRORS as exc:
        return invalid_windows(configuration, exc)
    results = []
    for variant in payload["variants"]:
        for window, handoff in zip(primary, variant["windows"]):
            try:
                batch, disposition = adapt_window(sid, camera, frames, window, variant, handoff, source_sha256)
                serialized = serialize_batch(batch) if batch is not None else None
            except INPUT_ERRORS as exc:
                serialized = None
                disposition = _invalid(exc)
            results.append({"threshold": variant["threshold"], "k": window["k"], **disposition, "batch": serialized})
    return results
