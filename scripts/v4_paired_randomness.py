"""Common-random-number adapter for isolated paired v4 development arms.

This adapter changes only the deterministic random-stream key consumed by a
solver's pose-seed routine. It does not substitute candidate observations,
input provenance, fit centers, or predictions between arms.
"""

from __future__ import annotations

from hashlib import sha256
import json
import re
from typing import Callable


PROTOCOL = "scene_locked_common_random_numbers_v1"


def _nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be non-empty canonical text")
    return value


def seed_anchor(experiment_id: str, scene_id: str) -> str:
    """Return a stable, arm-independent RNG key for one registered scene pair."""
    experiment_id = _nonempty_text(experiment_id, "experiment_id")
    scene_id = _nonempty_text(scene_id, "scene_id")
    payload = json.dumps(
        {"protocol": PROTOCOL, "experiment_id": experiment_id, "scene_id": scene_id},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def bind_pose_seeds(
    original: Callable,
    *,
    actual_input_hash: str,
    experiment_id: str,
    scene_id: str,
    seed_family: str,
    global_seed: int,
) -> tuple[Callable, dict]:
    """Bind a pose-seed function to a pair key while auditing true provenance.

    The wrapped function requires callers to provide their own batch's actual
    hash and the preregistered seed configuration. Only the ``input_hash``
    passed downstream to the RNG implementation is replaced with the shared
    experiment/scene anchor. The caller's CandidateBatch and returned
    prediction remain bound to the actual input hash.
    """
    actual_input_hash = _nonempty_text(actual_input_hash, "actual_input_hash")
    if re.fullmatch(r"[0-9a-f]{64}", actual_input_hash) is None:
        raise ValueError("actual_input_hash must be a lowercase SHA-256 digest")
    experiment_id = _nonempty_text(experiment_id, "experiment_id")
    scene_id = _nonempty_text(scene_id, "scene_id")
    seed_family = _nonempty_text(seed_family, "seed_family")
    if type(global_seed) is not int:
        raise ValueError("global_seed must be an integer")

    anchor = seed_anchor(experiment_id, scene_id)
    receipt = {
        "protocol": PROTOCOL,
        "experiment_id": experiment_id,
        "scene_id": scene_id,
        "actual_input_sha256": actual_input_hash,
        "seed_anchor_sha256": anchor,
        "seed_family": seed_family,
        "global_seed": global_seed,
    }

    def paired_pose_seeds(observations, *, input_hash="", global_seed=20261117,
                          seed_family="shared_mapping_fit_v1", **kwargs):
        if input_hash != actual_input_hash:
            raise ValueError("Solver did not provide this arm's actual batch input hash")
        if seed_family != receipt["seed_family"] or global_seed != receipt["global_seed"]:
            raise ValueError("Paired solver seed family or global seed differs from registration")
        seeds, diagnostics = original(
            observations,
            input_hash=anchor,
            global_seed=global_seed,
            seed_family=seed_family,
            **kwargs,
        )
        if not isinstance(diagnostics, dict):
            raise ValueError("Pose-seed diagnostics must be a dictionary")
        if "paired_randomness" in diagnostics:
            raise ValueError("Pose-seed diagnostics already contain paired-randomness metadata")
        diagnostics = dict(diagnostics)
        diagnostics["paired_randomness"] = dict(receipt)
        return seeds, diagnostics

    paired_pose_seeds.paired_randomness_receipt = dict(receipt)
    return paired_pose_seeds, receipt


def solve_with_paired_randomness(
    rank_module,
    batch,
    solver: Callable,
    *,
    experiment_id: str,
    seed_family: str,
    global_seed: int,
):
    """Run one arm's solver under the shared RNG key and verify provenance.

    ``rank_module`` is the isolated solver module whose ``pose_seeds`` symbol
    is resolved by its mapping fitter. The patch is always restored, including
    when solving raises. The solver may return either a prediction dict or a
    ``(prediction, sidecar)`` pair.
    """
    actual_input_hash = getattr(batch, "input_hash", None)
    if not isinstance(actual_input_hash, str):
        raise ValueError("Candidate batch has no actual input hash")
    original = getattr(rank_module, "pose_seeds", None)
    if not callable(original):
        raise ValueError("Rank module has no callable pose_seeds")
    if getattr(original, "paired_randomness_receipt", None) is not None:
        raise ValueError("Paired randomness scopes may not be nested")

    wrapped, receipt = bind_pose_seeds(
        original,
        actual_input_hash=actual_input_hash,
        experiment_id=experiment_id,
        scene_id=batch.scene_id,
        seed_family=seed_family,
        global_seed=global_seed,
    )
    rank_module.pose_seeds = wrapped
    try:
        output = solver()
    finally:
        # Restore even if the solver raises, and fail closed if code under test
        # unexpectedly replaces the patched symbol while the scope is active.
        was_unchanged = rank_module.pose_seeds is wrapped
        rank_module.pose_seeds = original
    if not was_unchanged:
        raise ValueError("Solver replaced the paired pose-seed function")

    prediction = output[0] if isinstance(output, tuple) and output else output
    if not isinstance(prediction, dict) or prediction.get("input_hash") != actual_input_hash:
        raise ValueError("Solver prediction did not preserve the actual batch input hash")
    return output, receipt
