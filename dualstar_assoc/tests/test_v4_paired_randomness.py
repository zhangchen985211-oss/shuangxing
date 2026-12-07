from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from v4_paired_randomness import (PROTOCOL, bind_pose_seeds, seed_anchor,
                                  solve_with_paired_randomness)


EXPERIMENT = "v4_adjacent_bridge_fresh_pair_v1"
SCENE = "S0123"
FAMILY = "shared_mapping_fit_v1"
GLOBAL_SEED = 20261117


def fake_pose_seeds(calls):
    def run(observations, *, input_hash, global_seed, seed_family, **kwargs):
        calls.append({"input_hash": input_hash, "global_seed": global_seed,
                      "seed_family": seed_family, "observations": observations,
                      "kwargs": kwargs})
        return [("candidate", observations)], {"status": "ok"}
    return run


def test_seed_anchor_is_stable_and_shared_without_an_arm_argument():
    key_a = seed_anchor(EXPERIMENT, SCENE)
    key_b = seed_anchor(EXPERIMENT, SCENE)

    assert key_a == key_b
    assert len(key_a) == 64
    assert seed_anchor(EXPERIMENT, "S0124") != key_a
    assert seed_anchor("v4_other_experiment_v1", SCENE) != key_a


def test_paired_arms_share_rng_key_but_keep_each_true_input_hash():
    calls = []
    original = fake_pose_seeds(calls)
    left_hash, right_hash = "a" * 64, "b" * 64
    left, left_receipt = bind_pose_seeds(
        original, actual_input_hash=left_hash, experiment_id=EXPERIMENT,
        scene_id=SCENE, seed_family=FAMILY, global_seed=GLOBAL_SEED,
    )
    right, right_receipt = bind_pose_seeds(
        original, actual_input_hash=right_hash, experiment_id=EXPERIMENT,
        scene_id=SCENE, seed_family=FAMILY, global_seed=GLOBAL_SEED,
    )

    left_result = left("left observations", input_hash=left_hash, seed_family=FAMILY,
                       global_seed=GLOBAL_SEED, five_point_subsets=1)
    right_result = right("right observations", input_hash=right_hash, seed_family=FAMILY,
                         global_seed=GLOBAL_SEED, five_point_subsets=1)

    assert calls[0]["input_hash"] == calls[1]["input_hash"] == left_receipt["seed_anchor_sha256"]
    assert calls[0]["observations"] == "left observations"
    assert calls[1]["observations"] == "right observations"
    assert left_receipt["actual_input_sha256"] == left_hash
    assert right_receipt["actual_input_sha256"] == right_hash
    assert left_receipt["seed_anchor_sha256"] == right_receipt["seed_anchor_sha256"]
    assert left_result[1]["paired_randomness"]["actual_input_sha256"] == left_hash
    assert right_result[1]["paired_randomness"]["actual_input_sha256"] == right_hash
    assert left_result[0][0][1] == "left observations"
    assert right_result[0][0][1] == "right observations"
    assert calls[0]["kwargs"] == calls[1]["kwargs"] == {"five_point_subsets": 1}


def test_rejects_wrong_batch_hash_or_unregistered_seed_configuration():
    calls = []
    bound, _ = bind_pose_seeds(
        fake_pose_seeds(calls), actual_input_hash="c" * 64,
        experiment_id=EXPERIMENT, scene_id=SCENE,
        seed_family=FAMILY, global_seed=GLOBAL_SEED,
    )

    with pytest.raises(ValueError, match="actual batch input hash"):
        bound(None, input_hash="d" * 64, seed_family=FAMILY, global_seed=GLOBAL_SEED)
    with pytest.raises(ValueError, match="seed family or global seed"):
        bound(None, input_hash="c" * 64, seed_family="other", global_seed=GLOBAL_SEED)
    with pytest.raises(ValueError, match="seed family or global seed"):
        bound(None, input_hash="c" * 64, seed_family=FAMILY, global_seed=GLOBAL_SEED + 1)
    assert calls == []


def test_seed_receipt_names_protocol_and_does_not_accept_noncanonical_ids():
    assert PROTOCOL == "scene_locked_common_random_numbers_v1"
    with pytest.raises(ValueError, match="experiment_id"):
        seed_anchor(" padded ", SCENE)
    with pytest.raises(ValueError, match="scene_id"):
        seed_anchor(EXPERIMENT, "")


def test_integrated_scope_preserves_prediction_hash_and_restores_rank_module():
    calls = []
    rank_module = SimpleNamespace(pose_seeds=fake_pose_seeds(calls))
    original = rank_module.pose_seeds
    batch = SimpleNamespace(scene_id=SCENE, input_hash="e" * 64)

    def solver():
        seeds, _ = rank_module.pose_seeds(
            "arm-local observations", input_hash=batch.input_hash,
            seed_family=FAMILY, global_seed=GLOBAL_SEED, five_point_subsets=1,
        )
        return ({"scene_id": batch.scene_id, "input_hash": batch.input_hash,
                 "seed_result": seeds}, {"arm_local_sidecar": True})

    output, receipt = solve_with_paired_randomness(
        rank_module, batch, solver, experiment_id=EXPERIMENT,
        seed_family=FAMILY, global_seed=GLOBAL_SEED,
    )

    prediction, sidecar = output
    assert prediction["input_hash"] == batch.input_hash
    assert prediction["seed_result"][0][1] == "arm-local observations"
    assert sidecar == {"arm_local_sidecar": True}
    assert calls[0]["input_hash"] == receipt["seed_anchor_sha256"]
    assert rank_module.pose_seeds is original


def test_integrated_scope_restores_symbol_when_solver_raises():
    rank_module = SimpleNamespace(pose_seeds=fake_pose_seeds([]))
    original = rank_module.pose_seeds
    batch = SimpleNamespace(scene_id=SCENE, input_hash="f" * 64)

    def failing_solver():
        raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic failure"):
        solve_with_paired_randomness(
            rank_module, batch, failing_solver, experiment_id=EXPERIMENT,
            seed_family=FAMILY, global_seed=GLOBAL_SEED,
        )
    assert rank_module.pose_seeds is original
