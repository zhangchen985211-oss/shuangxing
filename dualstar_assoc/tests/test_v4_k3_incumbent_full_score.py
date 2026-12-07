"""Check that full-roster edge totals include all non-admitted scenes."""

from copy import deepcopy

import pytest

from audit_v4_k3_incumbent_full_score_20261123 import aggregate


def fixture():
    exact = {'scene_exact': True, 'edges': {'TP': 6, 'FP': 0, 'FN': 0}}
    refused = {'scene_exact': False, 'edges': {'TP': 0, 'FP': 0, 'FN': 8}}
    references = [
        {'cohort': 'dev', 'opaque_id': 'a', 'admitted': True,
         'arms': {'norm_r2': exact, 'k3_joint': exact}},
        {'cohort': 'dev', 'opaque_id': 'b', 'admitted': False,
         'arms': {'norm_r2': refused, 'k3_joint': refused}},
    ]
    results = [
        {'cohort': 'dev', 'opaque_id': 'a', 'admitted': True,
         'joint_exact': True, 'replay_exact': True, 'replay_edges': {'TP': 6, 'FP': 0, 'FN': 0}},
        {'cohort': 'dev', 'opaque_id': 'b', 'admitted': False,
         'joint_exact': False, 'replay_exact': False},
    ]
    return references, results


def test_non_admitted_false_negatives_are_included_in_every_arm():
    references, results = fixture()
    scores = aggregate(references, results)['dev']
    assert (scores['scenes'], scores['admitted'], scores['replay_exact']) == (2, 1, 1)
    for name in ('k2_edges', 'joint_edges', 'replay_edges'):
        assert scores[name] == {'TP': 6, 'FP': 0, 'FN': 8}


def test_incomplete_or_changed_roster_fails_closed():
    references, results = fixture()
    with pytest.raises(ValueError, match='incomplete'):
        aggregate(references, results[:1])
    changed = deepcopy(results)
    changed[1]['admitted'] = True
    with pytest.raises(ValueError, match='Admission changed'):
        aggregate(references, changed)


def test_unknown_admitted_edge_counts_do_not_create_totals():
    references, results = fixture()
    results[0]['replay_edges'] = None
    with pytest.raises(ValueError, match='not identifiable'):
        aggregate(references, results)
