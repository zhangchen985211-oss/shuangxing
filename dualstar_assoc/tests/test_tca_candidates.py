from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import essential_from_pose, unit_vector
from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
from dualstar.search.candidates import (
    center_cost_matrix,
    fit_center_mapping,
    propose_center_mapping,
    propose_center_mappings,
)
from dualstar.search.pose_charts import PoseCell, decode_pose, root_cells
from dualstar.schema import TrackletBatch


def _batch(seed=121, *, k=2, n=5):
    rng = np.random.default_rng(seed)
    rotations = Rotation.random(k, random_state=rng).as_matrix()
    translations = unit_vector(rng.normal(size=(k, 3)))
    points = rng.normal(size=(k, n, 3))
    points[..., 2] += np.linspace(2., 8., n)
    bearing_a = unit_vector(points)
    bearing_b = np.stack([
        unit_vector(points[epoch] @ rotations[epoch].T + translations[epoch])
        for epoch in range(k)
    ])
    times = np.broadcast_to(np.arange(k, dtype=float)[:, None], (k, n)).copy()
    return TrackletBatch(
        "candidate-test", np.arange(k), times, times.copy(), np.arange(n), np.arange(n)+100,
        bearing_a, bearing_b, np.ones((k, n), bool), np.ones((k, n), bool),
        np.full((k, n), 1e-3), np.full((k, n), 1e-3), "candidate-input-hash",
    )


@pytest.mark.parametrize("seed", range(5))
def test_center_matrix_matches_mapping_objective_for_every_permutation(seed):
    batch = _batch(seed)
    rng = np.random.default_rng(300+seed)
    rotation = Rotation.random(random_state=rng).as_matrix()
    translation = unit_vector(rng.normal(size=3))
    costs = center_cost_matrix(batch, rotation, translation)
    for mapping in itertools.permutations(range(batch.n_b)):
        objective = evaluate_objective(
            essential_from_pose(rotation, translation),
            observations_for_mapping(batch, mapping),
        )
        matrix_cost = sum(costs[i, j] for i, j in enumerate(mapping))
        assert matrix_cost == pytest.approx(objective.J, rel=2e-12, abs=1e-8)


def test_center_proposal_is_a_deterministic_bijection_at_the_cell_pose():
    batch = _batch()
    cell = root_cells()[7]
    first = propose_center_mapping(batch, cell)
    second = propose_center_mapping(batch, cell)
    assert first.mapping == second.mapping
    assert sorted(first.mapping) == list(range(batch.n_b))
    assert first.cost == pytest.approx(sum(first.costs[i, j] for i, j in enumerate(first.mapping)))
    all_costs = [sum(first.costs[i, j] for i, j in enumerate(mapping))
                 for mapping in itertools.permutations(range(batch.n_b))]
    assert first.cost == pytest.approx(min(all_costs))


def test_center_competitors_include_the_best_mapping_distinct_from_incumbent():
    batch = _batch(seed=122)
    cell = root_cells()[3]
    incumbent = propose_center_mapping(batch, cell)
    proposals = propose_center_mappings(batch, cell, incumbent=incumbent.mapping)
    alternatives = [proposal for proposal in proposals if proposal.mapping != incumbent.mapping]
    exhaustive = [
        sum(incumbent.costs[i, j] for i, j in enumerate(mapping))
        for mapping in itertools.permutations(range(batch.n_b))
        if mapping != incumbent.mapping
    ]
    assert alternatives
    assert min(proposal.cost for proposal in alternatives) == pytest.approx(min(exhaustive))
    assert all(sorted(proposal.mapping) == list(range(batch.n_b)) for proposal in proposals)


def test_center_pose_is_added_to_the_shared_mapping_seed_family():
    batch = _batch(seed=123, k=3, n=5)
    cell = PoseCell(0, 0, 1, np.zeros(5), np.zeros(5), cell_id="unit-cell")
    proposal = propose_center_mapping(batch, cell)
    _, _, diagnostics = fit_center_mapping(
        batch, cell, proposal.mapping, five_point_subsets=0, max_nfev=2,
    )
    assert diagnostics["seed"]["extra_seeds_supplied"] == 1
    assert any(attempt["source"] == "tca_center:unit-cell"
               for attempt in diagnostics["fit_attempts"])


@pytest.mark.parametrize("bad_pose", ["shape", "rotation", "translation"])
def test_center_cost_matrix_rejects_invalid_poses(bad_pose):
    batch = _batch()
    rotation, translation = decode_pose(root_cells()[0], np.zeros(5))
    if bad_pose == "shape":
        rotation = np.eye(2)
    elif bad_pose == "rotation":
        rotation = np.eye(3) * 2.
    else:
        translation = np.zeros(3)
    with pytest.raises(ValueError, match="Expected|Pose"):
        center_cost_matrix(batch, rotation, translation)
