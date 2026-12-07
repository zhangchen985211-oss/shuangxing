from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("run_v3_rebuild_v1_competition_diag_20261125.py")
SPEC = importlib.util.spec_from_file_location("competition_diag", MODULE_PATH)
diag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diag)


def test_multistart_pose_pool_is_deterministic_and_shared_by_mappings():
    lock, batches, _ = diag.validate_locked_inputs()
    first = diag.pose_starts(2, batches[2], lock)
    second = diag.pose_starts(2, batches[2], lock)
    assert first == second
    assert len(first) > 20
    assert {row["source"].split(":", 1)[0] for row in first} >= {"locked", "perturb", "global"}


def test_k2_and_k3_share_the_registered_endpoint_observations():
    _, batches, _ = diag.validate_locked_inputs()
    for epoch_k2, epoch_k3 in ((0, 0), (1, 2)):
        assert np.array_equal(batches[2].bearing_a[epoch_k2], batches[3].bearing_a[epoch_k3])
        assert np.array_equal(batches[2].bearing_b[epoch_k2], batches[3].bearing_b[epoch_k3])


def test_fixed_pose_replay_reports_per_epoch_costs():
    lock, batches, _ = diag.validate_locked_inputs()
    solver = diag.load(diag.DEV / f"anonymous/{diag.CASES[2]}/wide64.json")["payload"]["solver"]
    mapping = diag.MAPPINGS["completion_winner_mapping"]
    candidate = next(row for row in solver["diagnostics"]["top_candidates"]
                     if tuple(row["mapping_columns"]) == mapping)
    replay = diag.replay(candidate["pose"], batches[3], mapping)
    assert len(replay["epochs"]) == 3
    assert sum(row["J"] for row in replay["epochs"]) == pytest.approx(replay["J"], rel=1e-12)
    assert replay["positive_depth"]


import pytest
