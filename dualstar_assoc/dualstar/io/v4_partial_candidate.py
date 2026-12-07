"""Public admission for v4 partial matching, before any pose or seed search."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product

from dualstar.baselines.v4_partial_fixed import OriginalRay
from dualstar.baselines.v4_partial_unknown import MAX_TRACKS, SEED_EDGES
from dualstar.io.v4_candidate import (
    GEOMETRY_BASIS, K, THRESHOLD, DURATION_S, PROTOCOL, INPUT_ERRORS,
    _digest, _exposures, _number, _require, _side, admission_configuration, canonical_json, sequence_id,
)
from dualstar.io.v4_reader import ExposurePair

VERSION = "v4-partial-public-admission-v1"
GRAPH_POLICY = "cartesian_complete_original_two_epoch_tracks_if_scene_admitted"
VIEW_KEYS = set("batch diagnostics k primary_reason quality_reasons solver_ready status structural_reasons threshold".split())
BATCH_KEYS = set("epochs input_hash max_norm_error normalization_adjustments protocol_version quality_flags scene_id".split()) | {
    field.format(side=side) for side in ("a", "b") for field in (
        "bearing_{side}", "covariance_{side}_tangent", "times_{side}_s", "valid_{side}", "sigma_{side}_rad", "tracklet_ids_{side}")}
FLAG_KEYS = set(("covariance_basis duration_s f0_threshold original_observations_a original_observations_b "
                 "selected_exposures sigma_policy tracking_result_sha256").split())
OBS_KEYS = set(("bearing covariance_px2 covariance_tangent_rad2 flags frame peak residual_rms_adu score "
                "tangent_basis timestamp_s u v").split())


@dataclass(frozen=True)
class PartialBatch:
    exposures: tuple[ExposurePair, ...]
    tracks_a: dict[int, tuple[OriginalRay, ...]]
    tracks_b: dict[int, tuple[OriginalRay, ...]]


def configuration():
    settings = admission_configuration()  # Same time, bearing and provenance checks, not G0's admission decision.
    del settings["supported_actual_n"], settings["motion_policy"]
    return {**settings, "version": VERSION, "minimum_complete_tracks_per_side": SEED_EDGES,
            "maximum_complete_tracks_per_side": MAX_TRACKS, "public_graph_policy": GRAPH_POLICY,
            "missing_observation_policy": "exclude_incomplete_tracks_without_imputation"}


def semantic_hash(doc):
    return sha256(canonical_json(doc)).hexdigest()


def _decision(reasons, **fields):
    return {"version": VERSION, "admitted": not reasons, "reasons": reasons,
            "primary_reason": reasons[0] if reasons else None,
            "public_graph_policy": GRAPH_POLICY, "public_edges": [], **fields}


def admit_partial(raw_view, *, scene_id, tracking_sha256):
    """Use original v4 provenance as is; do not admit on the old equal-count gate.

    Unselected blanks are not filled. The published graph ignores all poses,
    search coverage, objective costs, and identities. Shape/provenance errors
    (as opposed to a correctly masked missing observation) fail closed.
    """
    try:
        _require(sequence_id(scene_id) == scene_id and _digest(tracking_sha256), "Invalid public source binding")
        _require(raw_view.keys() == VIEW_KEYS and type(raw_view["k"]) is int and raw_view["k"] == K
                 and _number(raw_view["threshold"]) == THRESHOLD, "Wrong registered public view")
        raw = raw_view["batch"]
        if raw is None and raw_view["status"] == "structural_reject" and raw_view["structural_reasons"] == ["NO_COMPLETE_PAIRING"]:
            return None, _decision(["NO_COMPLETE_PAIRING"])
        _require(raw is not None and raw.keys() == BATCH_KEYS and raw["scene_id"] == scene_id
                 and raw["protocol_version"] == PROTOCOL, "Wrong raw receipt binding or schema")
        checksum = _digest(raw["input_hash"])
        _require(semantic_hash({k: v for k, v in raw.items() if k != "input_hash"}) == checksum, "Raw batch semantic hash mismatch")
        _require(raw["epochs"] == list(range(K)) and all(type(i) is int for i in raw["epochs"]), "Wrong epoch labels")
        flags = raw["quality_flags"]
        _require(flags.keys() == FLAG_KEYS and flags["tracking_result_sha256"] == tracking_sha256
                 and _number(flags["f0_threshold"]) == THRESHOLD and _number(flags["duration_s"]) == DURATION_S
                 and flags["covariance_basis"] == GEOMETRY_BASIS, "Wrong tracking, window or covariance convention")
        exposures, reasons = _exposures(flags["selected_exposures"])
        complete, actual, rejected, symmetries = {}, [], {}, []
        for side in ("a", "b"):
            for row in flags[f"original_observations_{side}"]:
                _require(all(o is None or o.keys() == OBS_KEYS for o in row), "Unexpected original observation fields")
            ids, rays, mask = _side(raw, flags, exposures, side, symmetries)
            per_track = {i: [] for i in ids}
            idx = 0
            for epoch, pair in enumerate(exposures):
                for j, i in enumerate(ids):
                    if mask[epoch, j]:
                        per_track[i].append(OriginalRay(getattr(pair, f"frame_{side}"), getattr(pair, f"time_{side}_s"),
                                                        rays.bearing[idx], rays.covariance[idx]))
                        idx += 1
            actual.append(len(ids))
            complete[side] = {i: tuple(per_track[i]) for i in sorted(ids) if len(per_track[i]) == K}
            rejected[side] = [{"track_id": i, "reason": "MISSING_OBSERVATION",
                               "missing_frames": sorted({getattr(p, f"frame_{side}") for p in exposures}
                                                        - {r.frame for r in per_track[i]})}
                              for i in sorted(set(ids) - complete[side].keys())]
        a, b = complete["a"], complete["b"]
        counts = [len(a), len(b)]
        if min(counts) < SEED_EDGES:
            reasons.append("STRUCTURAL_SUPPORT_INSUFFICIENT")
        if max(counts) > MAX_TRACKS:
            reasons.append("TRACK_COUNT_UNSUPPORTED")
        decision = _decision(reasons, selected_exposures=[asdict(p) for p in exposures], raw_batch_sha256=checksum,
                             actual_track_counts=actual, complete_track_counts=counts, complete_ids_a=list(a), complete_ids_b=list(b),
                             structural_m_max=K * min(counts), excluded_tracks=rejected, symmetrized_covariances=symmetries,
                             public_edges=[] if reasons else [list(edge) for edge in product(a, b)])
        return (None if reasons else PartialBatch(exposures, a, b)), decision
    except INPUT_ERRORS as exc:
        return None, _decision(["INPUT_INVALID"], detail=str(exc))
