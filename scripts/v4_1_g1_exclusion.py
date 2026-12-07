"""Fixture-only G1 exclusion gate. No I/O, renderer, or formal entry point."""

from dataclasses import dataclass
from hashlib import sha256
import json
import re

import numpy as np

import v4_1_g1_sampling as sampling


POLICY_KIND = "fixture-g1-exclusion-requirements-v1"
PROPOSAL_KIND = "fixture-g1-exclusion-proposals-v1"
COORDINATES = {"frame": "ECI", "epoch_id": "fixture-t0", "epoch_s": 0, "position_unit": "m", "velocity_unit": "m/s"}
SOURCE_CLASSES = {"legacy_control", "consumed_dev"}
SOURCE_IDENTITY = {"source_id", "source_class", "version", "origin_sha256", "review_sha256"}
ARCHIVE_DOMAINS = {"base", "noise_a", "noise_b", "local_id_a", "local_id_b"}
PROPOSAL_DOMAINS = ARCHIVE_DOMAINS | {"baseline", "shot_a", "read_a", "shot_b", "read_b"}
BATCH_DOMAINS = {"split_n6", "split_n8", "opaque_ids"}
ROW_FIELDS = {"family_key", "base_ancestor", "opaque_id", "n", "reference", "observers", "targets", "streams"}
POSITION_M, VELOCITY_M_S = 10., .01
AUTHORIZATION_FLAGS = dict.fromkeys(("generation_authorized", "release_authorized", "scoring_authorized"), False)


class _Stop(Exception):
    def __init__(self, stage, reason):
        self.stage, self.reason = stage, reason
        super().__init__(reason)


def _require(valid, stage, reason):
    if not valid:
        raise _Stop(stage, reason)


def canonical_sha256(value):
    """Hash local canonical JSON: sorted object keys, ordered lists, finite values."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def _digest(value, stage, reason):
    try:
        return canonical_sha256(value)
    except (TypeError, ValueError, RecursionError):
        raise _Stop(stage, reason) from None


def _shape(value, keys):
    return type(value) is dict and value.keys() == keys


def _fixture_id(value):
    return type(value) is str and re.fullmatch(r"fixture-[a-z0-9][a-z0-9-]{0,63}", value) is not None


def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _coordinates(value, stage):
    _require(type(value) is dict and value == COORDINATES and type(value["epoch_s"]) is int, stage, "COORDINATES_UNVERIFIED")


def _index(items, key, stage, invalid, repeated):
    _require(type(items) is list, stage, invalid)
    result = {}
    for row in items:
        _require(type(row) is dict and _fixture_id(row.get(key)), stage, invalid)
        name = row[key]
        _require(name not in result, stage, repeated)
        result[name] = row
    return result


def _seeds(values, stage):
    values = tuple(values)
    _require(all(type(seed) is int and 0 <= seed < 2**256 for seed in values), stage, "INVALID_SEED")
    return values


def _streams(value, domains, stage):
    _require(_shape(value, domains), stage, "STREAM_DOMAINS_INCOMPLETE")
    return _seeds(value.values(), stage)


@dataclass(frozen=True, slots=True, repr=False)
class _Family:
    key: str
    ancestor: str
    opaque_id: str
    seeds: tuple[int, ...]
    states: np.ndarray


def _family(row, *, proposal):
    stage = "proposals" if proposal else "catalog"
    _require(_shape(row, ROW_FIELDS | ({"role"} if proposal else set())) and _fixture_id(row["base_ancestor"]),
             stage, "FAMILY_SCHEMA_INVALID")
    sid = row["opaque_id"]
    _require(type(sid) is str and re.fullmatch(r"S[0-9]{4}", sid) is not None, stage, "OPAQUE_ID_INVALID")
    n = row["n"]
    _require(type(n) is int and (n in sampling.STRATA if proposal else 1 <= n <= 16), stage, "TARGET_COUNT_INVALID")
    if proposal:
        _require(row["role"] in sampling.ROLES, stage, "ROLE_INVALID")
    _require(_shape(row["observers"], {"A", "B"}) and type(row["targets"]) is list and len(row["targets"]) == n,
             stage, "TRACK_SET_INCOMPLETE")
    rows = [row["reference"], row["observers"]["A"], row["observers"]["B"], *row["targets"]]
    _require(all(type(state) is list and len(state) == 6 and all(type(v) in (int, float) for v in state) for state in rows),
             stage, "STATE_INVALID")
    try:
        states = np.asarray(rows, dtype=np.float64)
    except (ValueError, OverflowError):
        raise _Stop(stage, "STATE_INVALID") from None
    _require(np.isfinite(states).all(), stage, "STATE_INVALID")
    return _Family(row["family_key"], row["base_ancestor"], sid,
                   _streams(row["streams"], PROPOSAL_DOMAINS if proposal else ARCHIVE_DOMAINS, stage), states)


def _catalog(policy, sources, expected_policy_sha256):
    stage = "requirements"
    _require(_shape(policy, {"kind", "coordinates", "required_sources"}) and policy["kind"] == POLICY_KIND, stage, "REQUIREMENTS_INVALID")
    _require(_sha(expected_policy_sha256) and _digest(policy, stage, "REQUIREMENTS_INVALID") == expected_policy_sha256,
             stage, "REQUIREMENTS_DIGEST_MISMATCH")
    _coordinates(policy["coordinates"], stage)
    required = _index(policy["required_sources"], "source_id", stage, "REQUIREMENTS_INVALID", "DUPLICATE_REQUIRED_SOURCE")
    for req in required.values():
        _require(_shape(req, SOURCE_IDENTITY | {"family_keys", "catalog_sha256"}) and _fixture_id(req["version"])
                 and type(req["source_class"]) is str and req["source_class"] in SOURCE_CLASSES
                 and all(_sha(req[k]) for k in ("origin_sha256", "review_sha256", "catalog_sha256")), stage, "REQUIREMENTS_INVALID")
        keys = req["family_keys"]
        _require(type(keys) is list and keys and all(map(_fixture_id, keys)) and len(set(keys)) == len(keys),
                 stage, "REQUIRED_FAMILY_KEYS_INVALID")
    _require({x["source_class"] for x in required.values()} == SOURCE_CLASSES, stage, "REQUIRED_SOURCE_CLASSES_INCOMPLETE")

    stage = "catalog"
    provided = _index(sources, "source_id", stage, "SOURCE_SCHEMA_INVALID", "DUPLICATE_SOURCE")
    _require(required.keys() <= provided.keys(), stage, "MISSING_SOURCE")
    _require(provided.keys() <= required.keys(), stage, "UNDECLARED_SOURCE")
    families, reserved = [], []
    for key, req in required.items():
        source = provided[key]
        _require(_shape(source, SOURCE_IDENTITY | {"coordinates", "bit_generator", "reserved_seeds", "families"}),
                 stage, "SOURCE_SCHEMA_INVALID")
        _require(source["version"] == req["version"], stage, "SOURCE_VERSION_MISMATCH")
        _require(all(source[k] == req[k] for k in SOURCE_IDENTITY - {"version"}), stage, "SOURCE_PROVENANCE_MISMATCH")
        _coordinates(source["coordinates"], stage)
        _require(source["bit_generator"] == "PCG64", stage, "BIT_GENERATOR_UNVERIFIED")
        rows = _index(source["families"], "family_key", stage, "FAMILY_SCHEMA_INVALID", "DUPLICATE_FAMILY_ROW")
        _require(rows.keys() == set(req["family_keys"]), stage, "FAMILY_COVERAGE_MISMATCH")
        _require(_digest(source, stage, "CATALOG_PAYLOAD_INVALID") == req["catalog_sha256"], stage, "CATALOG_DIGEST_MISMATCH")
        _require(type(source["reserved_seeds"]) is list, stage, "INVALID_SEED_RESERVATIONS")
        reserved.extend(_seeds(source["reserved_seeds"], stage))
        families.extend(_family(row, proposal=False) for row in rows.values())
    return families, reserved, len(provided)


def _proposals(batch, expected_batch_sha256):
    stage = "proposals"
    _require(_shape(batch, {"kind", "coordinates", "bit_generator", "batch_streams", "families"}) and batch["kind"] == PROPOSAL_KIND,
             stage, "PROPOSALS_INVALID")
    _require(_sha(expected_batch_sha256) and _digest(batch, stage, "PROPOSALS_INVALID") == expected_batch_sha256,
             stage, "PROPOSALS_DIGEST_MISMATCH")
    _coordinates(batch["coordinates"], stage)
    _require(batch["bit_generator"] == "PCG64", stage, "BIT_GENERATOR_UNVERIFIED")
    rows = _index(batch["families"], "family_key", stage, "FAMILY_SCHEMA_INVALID", "DUPLICATE_FAMILY_ROW")
    _require(bool(rows), stage, "NO_PROPOSALS")
    return [_family(row, proposal=True) for row in rows.values()], _streams(batch["batch_streams"], BATCH_DOMAINS, stage)


def _check_orbits(a, b, reason):
    # Deliberately compare all reference/observer/target pairs, not just aligned
    # targets, or roles/strata of equal size. Both tolerances must hold.
    with np.errstate(over="ignore"):
        delta = a.states[:, None, :] - b.states[None, :, :]
        close = (np.linalg.norm(delta[..., :3], axis=-1) <= POSITION_M) & (np.linalg.norm(delta[..., 3:], axis=-1) <= VELOCITY_M_S)
    _require(not np.any(close), "orbits", reason)
    return close.size


def check_before_render(requirements, sources, proposals, *, expected_requirements_sha256, expected_proposals_sha256):
    """Return a redacted, fail-closed decision for a *fixture stub* only.

    The caller must independently pin the required inventory and fixed
    proposal bundle. This gate checks the declared inventory, not its actual
    history coverage, reviewer identity, or coordinate conversion.
    """
    try:
        archive, reserved, source_count = _catalog(requirements, sources, expected_requirements_sha256)
        planned, batch_seeds = _proposals(proposals, expected_proposals_sha256)
        keys, ancestors = {row.key for row in archive}, {row.ancestor for row in archive}
        opaque_ids = {row.opaque_id for row in archive}
        for row in planned:
            _require(row.key not in keys and row.ancestor not in ancestors, "lineage", "FAMILY_OR_ANCESTOR_REUSED")
            _require(row.opaque_id not in opaque_ids, "lineage", "OPAQUE_ID_REUSED")
            keys.add(row.key)
            ancestors.add(row.ancestor)
            opaque_ids.add(row.opaque_id)
        try:
            sampling.verify_separate_streams((*batch_seeds, *(v for row in planned for v in row.seeds)),
                                             (*reserved, *(v for row in archive for v in row.seeds)))
        except sampling.SamplingConflict:
            raise _Stop("streams", "EFFECTIVE_STREAM_CONFLICT") from None
        history_pairs, new_pairs, track_pairs = 0, 0, 0
        for i, row in enumerate(planned):
            for older in archive:
                track_pairs += _check_orbits(row, older, "ARCHIVE_ORBIT_CONFLICT")
                history_pairs += 1
            for earlier in planned[:i]:
                track_pairs += _check_orbits(row, earlier, "WITHIN_BATCH_ORBIT_CONFLICT")
                new_pairs += 1
    except _Stop as exc:
        return {"status": "STOP_BEFORE_RENDER", "stage": exc.stage, "reason": exc.reason, "invoke_fixture_stub": False,
                **AUTHORIZATION_FLAGS}
    return {"status": "FIXTURE_EXCLUSION_CHECK_PASSED", "invoke_fixture_stub": True, "sources": source_count,
            "archived_families": len(archive), "proposed_families": len(planned), "history_family_pairs": history_pairs,
            "within_batch_family_pairs": new_pairs, "single_track_pairs": track_pairs, **AUTHORIZATION_FLAGS}
