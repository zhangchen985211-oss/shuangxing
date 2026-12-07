"""Cross-family shared-orbit audit for the registered full-frame dev exercise."""

import numpy as np

from v4_1_dev_family import POLICY, duplicate_reason, signature
from v4_candidate_artifacts import require

STREAMS = {"base": 0, "noise_A": 11, "noise_B": 12, "local_id_A": 21, "local_id_B": 22}
NEAR_POLICY = {**POLICY, "rule": "seed_overlap_or_whole_base_or_any_shared_track_same_epoch", "profiles": "control"}


def seeds_for(master, fid):
    return {name: int(np.random.SeedSequence([master, fid, 0, stream]).generate_state(1)[0])
            for name, stream in STREAMS.items()}


def record(fid, namespace, master, scene, state):
    base = signature(state(scene["reference"]), [state(x) for x in scene["targets"]])
    seeds = seeds_for(master, fid)
    return {"family_id": fid, "namespace": namespace, "base_seed": seeds["base"], "seeds": seeds, **base,
            "observer_states": {side: list(state(scene["cameras"][side])) for side in ("A", "B")}}


def _named_states(row):
    require(row["observer_states"].keys() == {"A", "B"}, "Missing observer orbit")
    base = signature(row["reference_state"], row["target_states"])
    require(base["state_sha256"] == row["state_sha256"] and base["target_states"] == row["target_states"], "Noncanonical base state")
    states = np.array([row["reference_state"], row["observer_states"]["A"], row["observer_states"]["B"], *row["target_states"]])
    require(states.shape == (3 + len(row["target_states"]), 6) and np.isfinite(states).all(), "Invalid track geometry")
    require(row["seeds"].keys() == STREAMS.keys() and row["base_seed"] == row["seeds"]["base"]
            and all(type(i) is int and 0 <= i < 2**32 for i in row["seeds"].values()), "Invalid seed lineage")
    return ("reference", "observer_A", "observer_B", *(f"target_{i}" for i in range(len(row["target_states"])))), states


def audit(legacy, development):
    """Compare every dev family with all legacy and earlier dev families, at t=0 ECI/SI.

    Report matching individual states even across target counts and orbit roles.
    Does not compare legacy pressure-profile derivatives or certify independence.
    """
    seen, conflicts = [], []
    comparisons = track_comparisons = 0
    keys = [(r["namespace"], r["family_id"]) for r in (*legacy, *development)]
    require(len(set(keys)) == len(keys), "Duplicate family lineage key")
    for i, row in enumerate((*legacy, *development)):
        names, states = _named_states(row)
        is_dev = i >= len(legacy)
        if is_dev:
            if len(set(row["seeds"].values())) != len(STREAMS):
                conflicts.append({"family": row["family_id"], "reason": "WITHIN_FAMILY_STREAM_COLLISION"})
            for older, old_names, old_states in seen:
                comparisons += 1
                track_comparisons += len(states) * len(old_states)
                delta = states[:, None, :] - old_states[None, :, :]
                near = (np.linalg.norm(delta[..., :3], axis=-1) <= POLICY["position_m"]) & (
                    np.linalg.norm(delta[..., 3:], axis=-1) <= POLICY["velocity_m_s"])
                matching = [[names[a], old_names[b], "exact" if not delta[a, b].any() else "near"]
                            for a, b in zip(*np.where(near), strict=True)]
                overlap = [[a, b] for a in STREAMS for b in STREAMS if row["seeds"][a] == older["seeds"][b]]
                whole = duplicate_reason(row, older)
                if whole or matching or overlap:
                    conflicts.append({"family": row["family_id"], "against": older["family_id"],
                                      "against_namespace": older["namespace"], "whole_base_reason": whole,
                                      "matching_tracks": matching, "matching_streams": overlap})
        seen.append((row, names, states))
    return {"legacy_families": len(legacy), "development_families": len(development), "family_pairs": comparisons,
            "track_pairs": track_comparisons, "conflicts": conflicts}
