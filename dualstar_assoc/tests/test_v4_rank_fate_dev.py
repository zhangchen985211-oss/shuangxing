"""Synthetic cases for read-only ranking and failure-attribution diagnostics."""

from dataclasses import replace
from itertools import permutations
import math
from types import SimpleNamespace

import pytest

import run_v4_rank_fate_dev as run
from v4_candidate_artifacts import digest, load, write


def test_exact_rank_keeps_lexicographic_ties_and_full_search():
    lex = list(permutations(range(3)))
    costs = [3., 2., 1., 2., 2., 0.]
    assert run.exact_rank(lex[1], costs) == (3, 2.)
    assert run.exact_rank(lex[3], costs) == (4, 2.)
    assert run.exact_rank(lex[4], costs) == (5, 2.)
    assert run.exact_rank(lex[0], costs) == (6, 3.)
    assert [r['mapping_columns'] for r in run.ranked_beam(3, costs, 4)] == [list(lex[i]) for i in (5, 2, 1, 3)]


@pytest.mark.parametrize('costs', ([1.], [0., float('nan')], [0., -1.], [0., float('inf')], [False, 0.]))
def test_invalid_full_table_cannot_be_sealed(costs):
    with pytest.raises(ValueError, match='exhaustive cost table'):
        run.ranked_beam(2, costs)


def test_unique_observed_subset_is_not_the_full_geometric_set():
    got = run.complete_mapping((3, 2), (9, 10), {'A': {3: 10, 2: 12}, 'B': {9: 12, 10: 10}}, {10, 11, 12})
    assert got == (1, 0)


@pytest.mark.parametrize('b', ({4: 1}, {4: 1, 5: 1}, {4: 1, 5: 3}))
def test_ambiguous_wrong_or_missing_identity_does_not_become_rank_error(b):
    assert run.complete_mapping((2, 3), (4, 5), {'A': {2: 1, 3: 2}, 'B': b}, {1, 2, 3}) is None


@pytest.mark.parametrize('rank,fit,winner,expected', [(None, None, False, 'correct_bijection_not_identifiable'),
    (33, None, False, 'outside_beam'), (32, None, False, 'no_positive_depth_candidate'),
    (1, 1., False, 'positive_depth_not_selected'), (1, 2., True, 'selected')])
def test_fate_distinguishes_outside_beam_no_fit_and_lower_cost_choice(rank, fit, winner, expected):
    assert run.classify(rank, fit, winner) == expected


def test_impossible_fit_cannot_explain_a_rank_miss():
    with pytest.raises(ValueError, match='unrefined'):
        run.classify(33, 0., False)
    with pytest.raises(ValueError, match='viable fit'):
        run.classify(1, None, True)


def test_counterfactual_j_is_not_an_accuracy_inference():
    assert run.tie_comment(1., 2.) == 'lower_cost_feasible_witness'
    assert run.tie_comment(2., 1.) == 'higher_cost_feasible_witness'
    assert run.tie_comment(1. + 1e-13, 1.) == 'numerically_indistinguishable'
    assert run.tie_comment(0., None) == 'no_original_candidate'


def fake_ranking(tmp_path, monkeypatch):
    reg = tmp_path / 'reg.json'
    write(reg, {'synthetic': True})
    folder = tmp_path / 'v4_train_control'
    folder.mkdir()
    b = SimpleNamespace(ids_a=tuple(range(5)), input_hash='a' * 64)
    costs = [float(i) for i in range(math.factorial(5))]
    pred = {'diagnostics': {'ranked_beam': run.ranked_beam(5, costs)}}
    c = run.Case('v4_train_control', 'S1001', 6, b, pred, {}, {})
    table = folder / 'S1001.json'
    write(table, run.record(c, costs))
    lock = tmp_path / run.LOCK
    write(lock, {'roster': [c.key], 'files_sha256': {c.key + '.json': digest(table)}, 'registration_sha256': digest(reg)})
    monkeypatch.setattr(run, 'REG', reg)
    monkeypatch.setattr(run, 'RUN', tmp_path)
    return c, table, lock


@pytest.mark.parametrize('mutation', ('no_lock', 'changed_after_lock', 'missing_refusal', 'replacement_table'))
def test_bad_or_incomplete_rank_lock_does_not_open_consumed_scores(tmp_path, monkeypatch, mutation):
    c, table, lock = fake_ranking(tmp_path, monkeypatch)
    rows = [c]
    if mutation == 'no_lock':
        lock.unlink()
    elif mutation == 'changed_after_lock':
        with table.open('a') as out:
            out.write('\n')
    elif mutation == 'missing_refusal':
        rows.append(replace(c, sid='S1002', batch=None, pred=None))
    else:
        doc = load(table)
        doc['rank_j_by_lexicographic_permutation'][3] = 9999.
        table.unlink()
        write(table, doc)
        pinned = load(lock)
        lock.unlink()
        pinned['files_sha256'][c.key + '.json'] = digest(table)
        write(lock, pinned)
    monkeypatch.setattr(run, 'comparison_receipts', lambda *_a, **_k: pytest.fail('labels reached with an invalid rank lock'))
    with pytest.raises((FileNotFoundError, ValueError)):
        run.inspect_diagnosis(rows, calculate_oracle=True)


def test_valid_lock_replays_shape_binding_and_original_beam(tmp_path, monkeypatch):
    c, _, lock = fake_ranking(tmp_path, monkeypatch)
    sha, out = run.verify_rank_lock([c])
    assert sha == digest(lock) and list(out) == [c.key] and len(out[c.key]) == math.factorial(5)
