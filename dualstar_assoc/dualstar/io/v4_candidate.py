"""Candidate admission for the frozen v4 raw receipt, separate from v3 core."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import re

import numpy as np

from dualstar.geometry.essential import tangent_basis
from dualstar.geometry.objective_v2 import (
    BASIS_ATOL, COVARIANCE_SYMMETRY_RTOL, CovariantPairs, CovariantRays, validated_covariance,
)
from dualstar.io.v4_reader import ExposurePair, sequence_id
from dualstar.io.v4_tracklets import INPUT_ERRORS, PROTOCOL

CENTER_S = 60.
DURATION_S = 32.
K = 2
THRESHOLD = 5.
TARGET_TOLERANCE_S = 1.
SYNC_TOLERANCE_S = .05
SUPPORTED_N = (5, 6, 7, 8)
GEOMETRY_BASIS = "dualstar.geometry.essential.tangent_basis"
PROVENANCE_RTOL = 1e-8
VERSION = "v4-candidate-admission-v1"


def admission_configuration():
    return {"version": VERSION, "f0_threshold": THRESHOLD, "center_s": CENTER_S, "duration_s": DURATION_S,
            "k": K, "target_tolerance_s": TARGET_TOLERANCE_S, "sync_tolerance_s": SYNC_TOLERANCE_S,
            "supported_actual_n": list(SUPPORTED_N), "motion_policy": "diagnostic_only",
            "basis_atol": BASIS_ATOL, "covariance_symmetry_rtol": float(COVARIANCE_SYMMETRY_RTOL),
            "covariance_provenance_rtol": PROVENANCE_RTOL}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value), "Expected finite numerical data")
    return float(value)


def _array(value, shape):
    array = np.asarray(value, dtype=object)
    _require(array.shape == shape, f"Expected numerical data with shape {shape}")
    return np.array([_number(x) for x in array.flat]).reshape(shape)


def _index(value):
    _require(type(value) is int and 0 <= value < 2**63, "Invalid frame, track or detection index")
    return value


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), "Invalid SHA-256")
    return value


def _exposures(raw_pairs):
    _require(isinstance(raw_pairs, list) and len(raw_pairs) == K, "Wrong selected exposure count")
    target_times = (CENTER_S - DURATION_S / 2, CENTER_S + DURATION_S / 2)
    pairs = tuple(ExposurePair(_number(p["target_s"]), _index(p["frame_a"]), _index(p["frame_b"]),
                               _number(p["time_a_s"]), _number(p["time_b_s"])) for p in raw_pairs)
    for pair, target, raw in zip(pairs, target_times, raw_pairs):
        _require(raw.keys() == asdict(pair).keys() and pair.target_s == target, "Wrong target exposure slots")
    for side in ("a", "b"):
        _require(all(getattr(p, attr) < getattr(q, attr) for p, q in zip(pairs, pairs[1:])
                     for attr in (f"frame_{side}", f"time_{side}_s")), "Duplicate or nonmonotonic exposures")
    reasons = []
    if any(max(abs(p.time_a_s - p.target_s), abs(p.time_b_s - p.target_s)) > TARGET_TOLERANCE_S for p in pairs):
        reasons.append("TIME_OFF_TARGET")
    if any(abs(p.time_a_s - p.time_b_s) > SYNC_TOLERANCE_S for p in pairs):
        reasons.append("TIME_NOT_ALIGNED")
    return pairs, reasons


@dataclass(frozen=True, eq=False)
class CandidateBatch:
    """Public, fully observed epoch-major rays plus original measurement provenance."""

    scene_id: str
    input_hash: str
    exposures: tuple[ExposurePair, ...]
    ids_a: tuple[int, ...]
    ids_b: tuple[int, ...]
    rays_a: CovariantRays
    rays_b: CovariantRays
    raw_receipt_json: bytes

    def observations(self, mapping):
        return CovariantPairs(self.rays_a, self.rays_b, tuple(mapping))


def _provenance(original, pair, side, bearing, cov, basis, seen, symmetries, track):
    ref = (_index(original["frame"]), _index(original["peak"]))
    _require(ref not in seen, "Conflicting detection references")
    seen.add(ref)
    _require(ref[0] == getattr(pair, f"frame_{side}")
             and _number(original["timestamp_s"]) == getattr(pair, f"time_{side}_s"), "Exposure provenance mismatch")
    u, v = _number(original["u"]), _number(original["v"])
    _require(min(u, v) >= 0 and _number(original["residual_rms_adu"]) >= 0, "Invalid original pixel localization")
    flags = original["flags"]
    _require(flags.keys() == {"edge", "saturated", "merged"} and all(x is False for x in flags.values())
             and _number(original["score"]) >= THRESHOLD, "Ineligible original localization")
    raw_b = _array(original["bearing"], (3,))
    raw_basis = _array(original["tangent_basis"], (3, 2))
    length = np.linalg.norm(raw_b)
    _require(abs(length - 1.) <= PROVENANCE_RTOL and np.allclose(raw_b / length, bearing, rtol=0, atol=BASIS_ATOL)
             and np.allclose(raw_basis.T @ raw_basis, np.eye(2), rtol=0, atol=PROVENANCE_RTOL)
             and np.allclose(np.cross(*raw_basis.T), bearing, rtol=0, atol=PROVENANCE_RTOL),
             "Bearing/basis does not match the original localization")
    for key in ("covariance_px2", "covariance_tangent_rad2"):
        original_cov, _, adjusted = validated_covariance(_array(original[key], (2, 2)), (2, 2))
        if adjusted:
            symmetries.append({"camera": side.upper(), "track_id": track, "frame": ref[0], "matrix": key})
    change = basis.T @ raw_basis
    projected = change @ original_cov @ change.T
    scale = np.max(np.abs(projected))
    _require(scale > 0 and np.allclose(projected / scale, cov / scale, rtol=0, atol=PROVENANCE_RTOL),
             "Tangent covariance differs from original measurement in the declared basis")


def _side(raw, flags, exposures, side, symmetries):
    ids = tuple(map(_index, raw[f"tracklet_ids_{side}"]))
    _require(len(set(ids)) == len(ids), "Duplicate anonymous track IDs")
    times = _array(raw[f"times_{side}_s"], (K, len(ids)))
    mask = np.asarray(raw[f"valid_{side}"], dtype=object)
    _require(mask.shape == times.shape and all(type(x) is bool for x in mask.flat), "Invalid observation mask")
    pair_times = np.array([getattr(p, f"time_{side}_s") for p in exposures])
    _require(np.all(times == pair_times[:, None]), "Batch times differ from exposure midpoints")
    cells = [raw[f"bearing_{side}"], raw[f"covariance_{side}_tangent"], raw[f"sigma_{side}_rad"],
             flags[f"original_observations_{side}"]]
    _require(all(len(x) == K and all(len(row) == len(ids) for row in x) for x in cells), "Invalid observation grid")
    bearings, basis, covariances, coords, seen = [], [], [], [], set()
    for epoch, column in np.ndindex(mask.shape):
        b, cov, sigma, original = (x[epoch][column] for x in cells)
        if not mask[epoch, column]:
            _require(all(x is None for x in (b, cov, sigma, original)), "Masked cell contains a measurement")
            continue
        bearing = _array(b, (3,))
        _require(bearing[2] > 0 and abs(np.linalg.norm(bearing) - 1.) <= BASIS_ATOL, "Invalid forward unit bearing")
        t = tangent_basis(bearing)
        cov = _array(cov, (2, 2))
        _require(_number(sigma) > 0, "Invalid legacy principal sigma diagnostic")
        _provenance(original, exposures[epoch], side, bearing, cov, t, seen, symmetries, ids[column])
        bearings.append(bearing)
        basis.append(t)
        covariances.append(cov)
        coords.append((epoch, column))
    rays = CovariantRays(bearings, basis, covariances) if bearings else None
    if rays is not None:
        for (epoch, column), adjusted in zip(coords, rays.symmetrized):
            if adjusted:
                symmetries.append({"camera": side.upper(), "track_id": ids[column],
                                   "frame": getattr(exposures[epoch], f"frame_{side}"), "matrix": "geometry_covariance"})
    return ids, rays, mask.astype(bool)


def _motion(ids_a, rays_a, ids_b, rays_b):
    angles, max_sigma = {}, 0.
    for side, ids, rays in (("A", ids_a, rays_a), ("B", ids_b, rays_b)):
        b = rays.bearing.reshape(K, len(ids), 3)
        delta = np.arctan2(np.linalg.norm(np.cross(b[0], b[1:]), axis=-1), np.sum(b[0] * b[1:], axis=-1))
        angles[side] = [{"track_id": j, "max_angle_rad": float(a)} for j, a in zip(ids, np.max(delta, axis=0))]
        max_sigma = max(max_sigma, float(np.sqrt(np.linalg.eigvalsh(rays.covariance).max())))
    median = float(np.median([x["max_angle_rad"] for row in angles.values() for x in row]))
    return {"per_track": angles, "max_principal_sigma_rad": max_sigma, "median_max_track_angle_rad": median,
            "motion_over_raw_max_sigma": median / max_sigma, "motion_policy": "diagnostic_only"}


def _disposition(reasons, **fields):
    return {"admitted": not reasons, "version": VERSION, "reasons": reasons,
            "primary_reason": reasons[0] if reasons else None, **fields}


def admit_candidate(raw_view, *, scene_id, tracking_sha256):
    """Validate a single registered view. The old v3 core gate is never called or changed."""
    try:
        _require(sequence_id(scene_id) == scene_id and _digest(tracking_sha256), "Invalid public source binding")
        _require(type(raw_view["k"]) is int and raw_view["k"] == K and _number(raw_view["threshold"]) == THRESHOLD,
                 "Wrong registered candidate view")
        raw = raw_view["batch"]
        if raw is None:
            if raw_view["status"] == "structural_reject" and raw_view["structural_reasons"] == ["NO_COMPLETE_PAIRING"]:
                return None, _disposition(["NO_COMPLETE_PAIRING"])
            _require(False, "No usable raw batch")
        _require(raw["scene_id"] == scene_id and raw["protocol_version"] == PROTOCOL, "Wrong raw receipt binding")
        digest = _digest(raw["input_hash"])
        _require(sha256(canonical_json({k: v for k, v in raw.items() if k != "input_hash"})).hexdigest() == digest,
                 "Raw batch semantic hash mismatch")
        _require(raw["epochs"] == list(range(K)) and all(type(i) is int for i in raw["epochs"]), "Wrong epoch labels")
        flags = raw["quality_flags"]
        _require(flags["tracking_result_sha256"] == tracking_sha256 and _number(flags["f0_threshold"]) == THRESHOLD
                 and _number(flags["duration_s"]) == DURATION_S and flags["covariance_basis"] == GEOMETRY_BASIS,
                 "Wrong tracking receipt, window or covariance convention")
        exposures, time_reasons = _exposures(flags["selected_exposures"])
        symmetries = []
        ids_a, rays_a, valid_a = _side(raw, flags, exposures, "a", symmetries)
        ids_b, rays_b, valid_b = _side(raw, flags, exposures, "b", symmetries)
        counts = [int(x.all(axis=0).sum()) for x in (valid_a, valid_b)]
        reasons = list(time_reasons)
        if not all(counts):
            reasons.append("NO_COMPLETE_TRACKS")
        if not valid_a.all() or not valid_b.all():
            reasons.append("MISSING_OBSERVATION")
        if counts[0] != counts[1]:
            reasons.append("TRACK_COUNT_MISMATCH")
        if any(n not in SUPPORTED_N for n in counts):
            reasons.append("N_UNSUPPORTED")
        fields = {"selected_exposures": [asdict(p) for p in exposures], "raw_batch_sha256": digest,
                  "actual_track_counts": [len(ids_a), len(ids_b)], "complete_track_counts": counts,
                  "symmetrized_covariances": symmetries}
        if reasons:
            return None, _disposition(reasons, **fields)
        fields["motion"] = _motion(ids_a, rays_a, ids_b, rays_b)
        batch = CandidateBatch(scene_id, digest, exposures, ids_a, ids_b, rays_a, rays_b, canonical_json(raw))
        return batch, _disposition([], **fields)
    except INPUT_ERRORS as exc:
        return None, _disposition(["INPUT_INVALID"], detail=str(exc))
