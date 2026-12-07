"""Numerical lineage and production-only planning for the sealed v4.1 batch."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import hmac
import json
import re

import numpy as np

from v4_1_full_dev_lineage import audit as dev_audit, record as dev_record
from v4_1_g1_rendering import CameraStreams
from v4_1_g1_sampling import STRATA, ROLES, PER_ROLE, BASELINES_KM, draw_elements, verify_separate_streams
from v4_candidate_artifacts import require


BATCH_ID = "20261120_v4_1_sealed_v1"
NAMESPACE = "shuangxing/v4.1/sealed-batch/v1"
SLOTS = tuple((n, i) for n in STRATA for i in range(PER_ROLE * len(ROLES)))
SEED_DOMAINS = ("base", "baseline", "shot_a", "read_a", "local_id_a", "shot_b", "read_b", "local_id_b")
COORDINATES = {"frame": "synthetic_two_body_ECI", "epoch_s": 0, "frame_units": ["m", "m/s"]}
FLAGS = {"release_authorized": False, "scoring_authorized": False}


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def commitment(value):
    return sha256(json_bytes(value)).hexdigest()


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def state(design, elements):
    return np.concatenate(design.c.kepler(elements, 0.)).tolist()


def states(row):
    a = np.array([row["reference_state"], row["observer_states"]["A"], row["observer_states"]["B"], *row["target_states"]],
                 dtype=np.float64)
    require(a.shape == (3 + len(row["target_states"]), 6) and np.isfinite(a).all(), "Invalid ECI/SI state")
    return a


@dataclass(frozen=True, repr=False)
class Catalog:
    rows: tuple = field(repr=False)
    reserved_ids: frozenset = field(repr=False)
    seeds: tuple = field(repr=False)
    forbidden_root_values: tuple = field(repr=False)
    evidence: dict


def reconstruct_catalog(design, manifest, legacy, dev, full_receipt):
    """Rebuild known archive geometry from frozen source, not historical payloads."""
    require(design.VERSION == manifest["version"] == legacy["version"] == "4.0.0-research"
            and manifest["master_seed"] == legacy["master_seed"] == design.MASTER_SEED
            and legacy["family_ids"] == list(range(50)) and legacy["metadata_only"] is True,
            "Wrong legacy catalog provenance")
    require(type(np.random.default_rng(0).bit_generator) is np.random.PCG64, "Legacy RNG backend differs on replay")
    split_seed, id_seed = (design.seed(999, 0, domain) for domain in (1, 2))
    split = {int(f): ("train" if i < 35 else "validation" if i < 40 else "test")
             for i, f in enumerate(np.random.default_rng(split_seed).permutation(50))}
    ids = np.random.default_rng(id_seed).permutation(400) + 1
    rows = manifest["sequences"]
    require(len(rows) == len({r["sequence_id"] for r in rows}) == len({(r["family_id"], r["profile_index"]) for r in rows}) == 400,
            "Legacy manifest key coverage differs")
    control = {}
    for row in rows:
        f, p = row["family_id"], row["profile_index"]
        require(type(f) is type(p) is int and 0 <= f < 50 and 0 <= p < 8, "Invalid legacy catalog row")
        require(row["profile"] == design.PROFILES[p] and row["split"] == split[f] and row["sequence_id"] == f"S{ids[8 * f + p]:04d}"
                and all(row[f"noise_seed_{s}"] == design.seed(f, p, stream) for s, stream in (("A", 11), ("B", 12))),
                "Legacy manifest split, opaque ID or noise RNG replay differs")
        if p == 0:
            control[f] = row
    require(set(control) == set(range(50)), "Missing a historical control family")

    def make(f, namespace, master, n):
        scene, cfg, _, times = design.make(f, 0)
        require(len(scene["targets"]) == n and cfg["profile"] == "control" and cfg["sensor_stress"] == "none"
                and "artifact_seed" not in cfg and all(np.array_equal(times[s], np.arange(0., 121., 2.)) for s in ("A", "B")),
                "Catalog row is not the frozen control lineage")
        return dev_record(f, namespace, master, scene, lambda el: state(design, el))

    master = design.MASTER_SEED
    old = [make(f, "legacy_v4_reconstructed", master, control[f]["metrics"]["target_count"]) for f in range(50)]
    require(dev["role"] == "dev_only" and dev["release_authorized"] is False and dev["master_seed"] != master
            and len(dev["scenes"]) == 2 and all(row["profile_index"] == 0 for row in dev["scenes"]), "Wrong known development source")
    try:
        design.MASTER_SEED = dev["master_seed"]
        consumed = [make(row["family_id"], dev["seed_namespace"], dev["master_seed"], row["target_count"]) for row in dev["scenes"]]
    finally:
        design.MASTER_SEED = master
    comparison = dev_audit(old, consumed)
    require(not comparison["conflicts"] and comparison == full_receipt["comparison"], "Archive geometry disagrees with known development audit")
    existing = {"legacy_reconstructed": old, "development": consumed, "comparison": comparison}
    require(commitment(existing) == full_receipt["private_sha256"]["family_provenance.json"], "Archive geometry replay digest differs")
    reserved = frozenset([*(r["sequence_id"] for r in rows), *(r["opaque_id"] for r in dev["scenes"])])
    require(len(reserved) == 402, "Historical opaque ID reservation differs")
    # Legacy 'control' initializes artifact streams 0/1 but does not apply
    # them to the pixels. Conservatively reserve them once, with batch streams.
    seeds = (split_seed, id_seed, 0, 1, *(x for r in [*old, *consumed] for x in r["seeds"].values()))
    details = {"legacy_control_families": 50, "consumed_dev_families": 2, "legacy_manifest_rows_replayed": len(rows),
               "legacy_active_batch_streams": 2, "legacy_unused_artifact_streams_reserved": 2,
               "archive_stream_reservations": len(seeds), "legacy_rng_replay_bit_generator": "PCG64",
               "geometry_replay_sha256": commitment(existing), "coordinates": COORDINATES,
               "coverage": "frozen_v4_control_and_all_locally_registered_v41_dev_only",
               "unrecorded_history": "unknown_not_a_clean_bill_for_old_versions",
               "original_render_platform_recreated": False, "legacy_payloads_opened": False}
    return Catalog(tuple(old + consumed), reserved, seeds, (master, dev["master_seed"]), details)


def _seed(key, domain, *values):
    require(type(key) is bytes and len(key) == 32, "Expected 32 bytes of production entropy")
    return int.from_bytes(hmac.digest(key, json_bytes([NAMESPACE, BATCH_ID, domain, *values]), "sha256"), "big")


def plan_split(key):
    assignments = []
    for n in STRATA:
        order = rng(_seed(key, "split", n)).permutation(PER_ROLE * len(ROLES))
        roles = {int(idx): ROLES[pos // PER_ROLE] for pos, idx in enumerate(order)}
        assignments.extend({"n": n, "index": i, "role": roles[i]} for i in range(len(roles)))
    return assignments


def proposals(design, catalog, key, assignments, split_sha256):
    require(int.from_bytes(key, "big") not in catalog.forbidden_root_values and len(key) == 32, "Production root is not allowed")
    require(commitment(assignments) == split_sha256 and assignments == plan_split(key), "Locked split differs; no geometry draws")
    id_seed = _seed(key, "opaque-id")
    pool = [f"S{i:04d}" for i in range(10000) if f"S{i:04d}" not in catalog.reserved_ids]
    require(len(pool) >= len(SLOTS), "Not enough independent opaque IDs")
    ids = rng(id_seed).choice(len(pool), len(SLOTS), replace=False, shuffle=True)
    plans = []
    for a, i in zip(assignments, ids, strict=True):
        slot = (a["n"], a["index"])
        seeds = {k: _seed(key, k, *slot) for k in SEED_DOMAINS}
        n = a["n"]
        ref, targets = draw_elements(n, seeds["base"], design.c.RE)
        geometry = {"reference": ref, "targets": targets}
        baseline = BASELINES_KM[rng(seeds["baseline"]).bit_generator.random_raw() & 1]
        design.set_observers(geometry, baseline, "transverse")
        c = design.c
        geometry.update(sun=c.AU * c.unit(c.rtn(ref, 0) @ np.array([.5, -1., .2])), radius_m=np.full(n, .5),
                        geometric_albedo=np.full(n, .2), irradiance=400., background_rate=20.)
        row = {**a, "opaque_id": pool[i], "seeds": seeds, "baseline_km": baseline,
               "reference_state": state(design, ref), "target_states": [state(design, el) for el in targets],
               "observer_states": {s: state(design, geometry["cameras"][s]) for s in ("A", "B")}}
        plans.append((row, geometry))
    return plans, (_seed(key, "split", 6), _seed(key, "split", 8), id_seed)


def streams_for(row, side):
    require(side in ("A", "B"), "Unknown camera")
    return CameraStreams(*(row["seeds"][f"{k}_{side.lower()}"] for k in ("shot", "read", "local_id")))


def check_batch(catalog, rows, batch_streams):
    require(tuple((a["n"], a["index"]) for a in rows) == SLOTS, "Wrong proposed slot coverage or order")
    require(Counter((a["n"], a["role"]) for a in rows) == {(n, role): PER_ROLE for n in STRATA for role in ROLES},
            "Role or stratum quota differs")
    ids = {r["opaque_id"] for r in rows}
    require(all(re.fullmatch(r"S[0-9]{4}", s) for s in ids) and len(ids) == len(SLOTS) and ids.isdisjoint(catalog.reserved_ids),
            "Proposed opaque ID collision")
    require(len(batch_streams) == 3 and all(r["seeds"].keys() == set(SEED_DOMAINS) for r in rows),
            "Missing or unknown effective stream domain")
    all_seeds = (*batch_streams, *(row["seeds"][domain] for row in rows for domain in SEED_DOMAINS))
    verify_separate_streams(all_seeds, catalog.seeds)
    old, planned = [states(r) for r in catalog.rows], [states(r) for r in rows]
    require(all(len(s) == row["n"] + 3 for row, s in zip(rows, planned, strict=True)), "Incomplete proposed track roster")
    n_tracks = 0
    for i, a in enumerate(planned):
        for b in [*old, *planned[:i]]:
            delta = a[:, None, :] - b[None, :, :]
            pos, vel = np.linalg.norm(delta[..., :3], axis=-1), np.linalg.norm(delta[..., 3:], axis=-1)
            require(not np.any((pos <= 10.) & (vel <= .01)), "Orbit conflict against known archive or a prior slot")
            n_tracks += pos.size
    return {"new_families": len(rows), "archive_family_comparisons": len(old) * len(rows),
            "within_batch_family_comparisons": len(rows) * (len(rows) - 1) // 2, "single_track_comparisons": n_tracks,
            "new_effective_streams": len(all_seeds), "position_m": 10., "velocity_m_s": .01,
            "stream_conflict_count": 0, "orbit_conflict_count": 0, "no_replacement": True}
