"""Artificial checks for the retrospective uniform candidate competition."""

from copy import deepcopy

import numpy as np
import pytest

from dualstar.baselines import g0_v4_k3_joint as joint
from v4_k3_joint_artificial import make_fixture
import audit_v4_k3_incumbent_replay_20261123 as replay


def test_saved_pose_is_rescored_under_the_three_epoch_objective():
    batch, middle, mapping, r, t = make_fixture()
    k3 = joint.attach_middle(batch, middle)
    row = {'pose': {'R': r.tolist(), 't': t.tolist()}}
    old_value, old_positive = replay.rescore_pose(row, batch.observations(mapping))
    new_value, new_positive = replay.rescore_pose(row, k3.observations(mapping))
    assert old_positive and new_positive
    assert old_value < 1e-20 and new_value > .5
    with pytest.raises(ValueError, match='did not replay'):
        replay.rescore_pose(row, batch.observations(mapping), expected_j=1.)


def test_old_pose_is_rejected_when_only_the_middle_epoch_has_negative_depth():
    batch, middle, mapping, r, t = make_fixture(reversed_middle=True)
    row = {'pose': {'R': r.tolist(), 't': t.tolist()}}
    assert replay.rescore_pose(row, batch.observations(mapping))[1]
    assert not replay.rescore_pose(row, joint.attach_middle(batch, middle).observations(mapping))[1]


def test_competition_allows_an_incumbent_to_improve_a_mapping():
    joint_rows = [{'mapping_columns': [0, 1, 2], 'J': 50.},
                  {'mapping_columns': [1, 0, 2], 'J': 20.}]
    old_rows = [{'mapping_columns': [0, 1, 2], 'J': 5.},
                {'mapping_columns': [1, 0, 2], 'J': 60.}]
    actual = replay.merge_candidates(joint_rows, old_rows)
    assert actual == [{'mapping_columns': [0, 1, 2], 'J': 5., 'source': 'incumbent'},
                      {'mapping_columns': [1, 0, 2], 'J': 20., 'source': 'joint'}]
    assert replay.merge_candidates(list(reversed(joint_rows)), list(reversed(old_rows))) == actual


def test_competition_does_not_favor_the_synthetically_correct_mapping():
    correct, incorrect = [0, 1, 2], [1, 0, 2]
    joint_rows = [{'mapping_columns': correct, 'J': 80.}, {'mapping_columns': incorrect, 'J': 90.}]
    old_rows = [{'mapping_columns': correct, 'J': 30.}, {'mapping_columns': incorrect, 'J': 10.}]
    assert replay.merge_candidates(joint_rows, old_rows)[0] == {
        'mapping_columns': incorrect, 'J': 10., 'source': 'incumbent'}
    # No identifier or synthetic label is passed to the competition function.


def test_ties_and_nonfinite_values_are_handled_deterministically():
    same = {'mapping_columns': [1, 0, 2], 'J': 3.}
    result = replay.merge_candidates([same, {'mapping_columns': [0, 1, 2], 'J': 3.}], [deepcopy(same)])
    assert result == [{'mapping_columns': [0, 1, 2], 'J': 3., 'source': 'joint'},
                      {'mapping_columns': [1, 0, 2], 'J': 3., 'source': 'joint'}]
    with pytest.raises(ValueError, match='Non-finite'):
        replay.merge_candidates([], [{'mapping_columns': [0, 1, 2], 'J': np.inf}])


def test_replay_with_artificial_observations_exercises_uniform_saved_candidates():
    from itertools import permutations
    from scipy.spatial.transform import Rotation

    batch, middle, truth, r, t = make_fixture()
    k3 = joint.attach_middle(batch, middle)
    perturbed = Rotation.from_rotvec([0., 0., .003]).as_matrix() @ r
    beam = [truth] + [p for p in permutations(range(len(truth))) if p != truth][:31]

    def fit(rotation, observations):
        value, positive, _ = joint.v1._evaluate(rotation, t, observations)
        assert positive
        return {'mapping_columns': list(truth), 'J': float(value.J),
                'pose': {'R': rotation.tolist(), 't': t.tolist()}}

    old = fit(r, batch.observations(truth))
    new = fit(perturbed, k3.observations(truth))
    diag = {'timed_out': False, 'last_phase': 'complete',
            'ranked_beam': [{'mapping_columns': list(p)} for p in beam]}
    control = {'prediction': {'input_hash': batch.input_hash,
                              'diagnostics': {**diag, 'candidates': [old]}}}
    variant = {'prediction': {'input_hash': k3.input_hash, 'J': new['J'],
                              'diagnostics': {**diag, 'candidates': [new]}}}
    result = replay.replay(batch, k3, control, variant)
    assert result['k2_incumbents_evaluated'] == result['k2_incumbents_positive_on_k3'] == 1
    assert result['replay_winner']['source'] == 'incumbent'
    assert result['replay_winner']['J'] < result['original_winner']['J']
    bad = deepcopy(control)
    bad['prediction']['diagnostics']['candidates'][0]['J'] += 1.
    with pytest.raises(ValueError, match='did not replay'):
        replay.replay(batch, k3, bad, variant)
    bad = deepcopy(variant)
    bad['prediction']['diagnostics']['ranked_beam'].reverse()
    with pytest.raises(ValueError, match='beams differ'):
        replay.replay(batch, k3, control, bad)
