from __future__ import annotations

import json
import itertools
from dataclasses import replace

import numpy as np
import pytest

from dualstar.baselines.epoch_vote import _max_vote, solve_epoch_vote
from dualstar.baselines.f16 import METHOD_ID as F16_METHOD_ID, _matching, score_fixed_pose
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective import observations_for_mapping, evaluate_objective
from dualstar.geometry.refinement import PoseCandidate, design_matrix, linear_essential_seed
from test_geometry import make_synthetic_batch


def test_epoch_vote_returns_explicit_ids_and_candidate_only_on_artificial_input():
    batch, rotation, translation, mapping = make_synthetic_batch(view="negative_z", permutation=(2, 4, 1, 0, 3))
    result = solve_epoch_vote(batch, seed=20261117, budget_s=5., five_point_subsets=1, max_nfev=30, delta_vote=1.)
    json.dumps(result, allow_nan=False)
    assert result["method"] == "epoch-vote-v1"
    assert result["confirmation_policy"] == "candidate_only"
    assert result["state"] in {"candidate_match", "undetermined"}
    if result["state"] == "candidate_match":
        assert len(result["predicted_mapping"]) == batch.n_a
        assert {pair[0] for pair in result["predicted_mapping"]} == set(batch.tracklet_ids_a.tolist())
        assert {pair[1] for pair in result["predicted_mapping"]} == set(batch.tracklet_ids_b.tolist())
        assert result["J"] is not None
    assert "tied_vote_mappings" in result


def test_epoch_vote_rejects_nonnegative_budget_and_handles_invalid_core():
    batch, _, _, _ = make_synthetic_batch()
    with pytest.raises(ValueError):
        solve_epoch_vote(batch, budget_s=-1.)
    invalid = batch.__class__(**{**batch.__dict__, "valid_b": np.zeros_like(batch.valid_b)})
    result = solve_epoch_vote(invalid, budget_s=1.)
    assert result["state"] == "undetermined"
    assert "MISSING_OBSERVATION" in result["reason_codes"]


def test_f16_fixed_pose_native_and_tracklet_modes_use_angular_edges():
    batch, rotation, translation, mapping = make_synthetic_batch(view="forward", permutation=(2, 4, 1, 0, 3))
    native = score_fixed_pose(batch, rotation, translation, lambda_ang=3., mode="first_epoch_witness")
    adapted = score_fixed_pose(batch, rotation, translation, lambda_ang=3., mode="all_epoch_witness")
    assert native.method == adapted.method == F16_METHOD_ID
    assert native.scope == "first_epoch_witness" and adapted.scope == "all_epoch_witness"
    assert native.cardinality == adapted.cardinality == batch.n_a
    expected = [[int(a), int(batch.tracklet_ids_b[j])] for a, j in zip(batch.tracklet_ids_a, mapping)]
    assert adapted.predicted_mapping == expected
    assert "POSE_SEARCH_UNIMPLEMENTED" in adapted.reason_codes
    assert "UPPER_BOUND_UNAVAILABLE" in adapted.reason_codes


def test_f16_does_not_silently_confirm_or_use_algebraic_j():
    batch, rotation, translation, _ = make_synthetic_batch()
    result = score_fixed_pose(batch, rotation, translation, lambda_ang=1.)
    assert result.state == "candidate_match"
    assert result.reason_codes
    assert result.cardinality <= batch.n_a


def test_vote_assignment_and_forbidden_edge_gap_match_independent_enumeration():
    rng = np.random.default_rng(17)
    for n in range(2, 6):
        votes = rng.integers(0, 4, size=(n, n)).astype(float)
        candidates = [(float(sum(votes[i, j] for i, j in enumerate(p))), p)
                      for p in itertools.permutations(range(n))]
        best, mapping = _max_vote(votes)
        assert best == max(score for score, _ in candidates)
        alternative = max(_max_vote(votes, banned=(i, mapping[i]))[0] for i in range(n))
        assert alternative == max(score for score, p in candidates if p != mapping)
        # Every edge's exclusion really removes that edge, even with all ties.
        for i in range(n):
            _, other = _max_vote(votes, banned=(i, mapping[i]))
            assert other[i] != mapping[i]


def test_epoch_vote_retains_all_near_minimal_mappings_and_ties(monkeypatch):
    import dualstar.baselines.epoch_vote as module

    batch, rotation, translation, mapping = make_synthetic_batch(permutation=(2, 4, 1, 0, 3))
    alternative = tuple(mapping[i] for i in [1, 0, 2, 3, 4])
    seen_epochs = []

    def epoch_candidates(epoch_batch, **kwargs):
        seen_epochs.append((epoch_batch.k, epoch_batch.input_hash, kwargs["budget_s"]))
        return {"reason_codes": [], "candidates": [
            {"J": 0., "mapping_columns": list(mapping)},
            {"J": .5, "mapping_columns": list(alternative)},
            {"J": 2., "mapping_columns": list(range(5))},
        ], "diagnostics": {"mappings_started": 3}}

    def fit(observations, **kwargs):
        candidate = PoseCandidate(rotation, translation, essential_from_pose(rotation, translation),
                                  evaluate_objective(essential_from_pose(rotation, translation), observations), True)
        return candidate, candidate, {"completed": True}

    monkeypatch.setattr(module, "_epoch_candidates", epoch_candidates)
    monkeypatch.setattr(module, "fit_mapping", fit)
    result = module.solve_epoch_vote(batch, budget_s=5., delta_vote=1.)
    assert len(seen_epochs) == batch.k
    assert all(k == 1 and allocation <= 2. for k, _, allocation in seen_epochs)
    assert seen_epochs[0][1] != seen_epochs[1][1]
    assert all(len(epoch["mapping_columns"]) == 2 for epoch in result["retained"])
    assert result["vote_gap"] == 0
    assert "VOTE_TIE" in result["reason_codes"]
    assert result["state"] == "candidate_match"
    assert sorted(result["tied_vote_mappings"]) == sorted([list(mapping), list(alternative)])
    assert tuple(result["mapping_columns"]) == min(mapping, alternative)
    assert [pair[0] for pair in result["predicted_mapping"]] == batch.tracklet_ids_a.tolist()
    json.dumps(result, allow_nan=False)


def test_epoch_vote_empty_and_failed_shared_pose_do_not_confirm(monkeypatch):
    import dualstar.baselines.epoch_vote as module

    batch, _, _, mapping = make_synthetic_batch()
    monkeypatch.setattr(module, "_epoch_candidates", lambda *a, **kw: {
        "reason_codes": ["TIMEOUT"], "candidates": [], "diagnostics": {"mappings_started": 0}})
    result = module.solve_epoch_vote(batch, budget_s=0.)
    assert result["state"] == "undetermined" and result["predicted_mapping"] == []
    monkeypatch.setattr(module, "_epoch_candidates", lambda *a, **kw: {
        "reason_codes": [], "candidates": [{"J": 0., "mapping_columns": mapping}],
        "diagnostics": {"mappings_started": 1}})
    monkeypatch.setattr(module, "fit_mapping", lambda *a, **kw: (None, object(), {"completed": True}))
    result = module.solve_epoch_vote(batch, budget_s=1.)
    assert result["state"] == "undetermined" and result["predicted_mapping"] == []
    assert "NO_SHARED_FEASIBLE_POSE" in result["reason_codes"]


def test_epoch_vote_single_epoch_method_contract(monkeypatch):
    import dualstar.baselines.epoch_vote as module

    batch, rotation, translation, mapping = make_synthetic_batch(k=1)
    monkeypatch.setattr(module, "_epoch_candidates", lambda epoch, **kwargs: {
        "reason_codes": [], "candidates": [{"J": 0., "mapping_columns": list(mapping)}],
        "diagnostics": {"mappings_started": 1}})

    def fit(observations, **kwargs):
        objective = evaluate_objective(essential_from_pose(rotation, translation), observations)
        candidate = PoseCandidate(rotation, translation, essential_from_pose(rotation, translation), objective, True)
        return candidate, candidate, {"completed": True}

    monkeypatch.setattr(module, "fit_mapping", fit)
    result = module.solve_epoch_vote(batch, budget_s=2.)
    assert result["state"] == "candidate_match"
    assert batch.k == 1
    assert result["method"] == "epoch-vote-v1"
    assert result["confirmation_policy"] == "candidate_only"


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_single_epoch_linear_seed_uses_right_nullspace(n, monkeypatch):
    import dualstar.geometry.refinement as module

    batch, _, _, mapping = make_synthetic_batch(n=n, k=1)
    observations = observations_for_mapping(batch, mapping)
    seen = []
    original = module.project_essential

    def capture(matrix):
        seen.append(matrix)
        return original(matrix)

    monkeypatch.setattr(module, "project_essential", capture)
    linear_essential_seed(observations)
    np.testing.assert_allclose(design_matrix(observations) @ seen[0].ravel(order="F"), 0., atol=1e-13)


def test_f16_all_epoch_witnesses_replay_original_oriented_rays():
    batch, rotation, translation, mapping = make_synthetic_batch(view="negative_z", k=3)
    result = score_fixed_pose(batch, rotation, translation, lambda_ang=3.)
    assert result.cardinality_is_lower_bound and result.cardinality_upper_bound is None
    for edge in result.edge_witnesses:
        i, j = edge["A_column"], edge["B_column"]
        assert len(edge["epochs"]) == batch.k
        for witness in edge["epochs"]:
            epoch = witness["epoch"]
            x = np.asarray(witness["X_A"])
            y = rotation @ x + translation
            for ray, point in [(batch.bearing_a[epoch, i], x), (batch.bearing_b[epoch, j], y)]:
                angle = np.arctan2(np.linalg.norm(np.cross(ray, point)), ray @ point)
                assert angle <= result.epsilon_rad


def test_f16_cardinality_matching_and_all_epoch_intersection():
    rng = np.random.default_rng(1)
    for n in range(2, 6):
        edges = rng.random((n, n)) < .4
        cardinality, mapping = _matching(edges)
        expected = max(sum(edges[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(n)))
        assert cardinality == expected
        assert all(j < 0 or edges[i, j] for i, j in enumerate(mapping))
    batch, rotation, translation, _ = make_synthetic_batch()
    changed = batch.bearing_b.copy()
    changed[1] = -changed[1]
    batch = replace(batch, bearing_b=changed)
    first = score_fixed_pose(batch, rotation, translation, mode="first_epoch_witness")
    all_epochs = score_fixed_pose(batch, rotation, translation, mode="all_epoch_witness")
    assert all_epochs.cardinality <= first.cardinality
    assert set(map(tuple, all_epochs.witnessed_edges_columns)) <= set(map(tuple, first.witnessed_edges_columns))
