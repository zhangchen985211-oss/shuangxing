"""Synthetic checks for the preregistered fixed-width diversity selector."""

from itertools import permutations

import pytest

from screen_v4_uf_shortlist_diversity_20261127 import select_ranks


def test_preserves_first_24_and_returns_sorted_fixed_width():
    ranked = [(float(i), mapping) for i, mapping in enumerate(permutations(range(6)))]
    selected = select_ranks(ranked[:64])
    assert len(selected) == 32
    assert selected == sorted(selected)
    assert selected[:24] == list(range(1, 25))


def test_replaces_near_tail_with_best_distinct_next_candidate():
    identity = tuple(range(8))
    near = [mapping for mapping in permutations(range(8))
            if sum(a != b for a, b in zip(mapping, identity)) <= 3]
    far = [mapping for mapping in permutations(range(8))
           if sum(a != b for a, b in zip(mapping, identity)) == 4
           and all(sum(a != b for a, b in zip(mapping, anchor)) > 3 for anchor in near[:24])]
    assert len(near) >= 32 and far
    ranked = [(float(i), mapping) for i, mapping in enumerate(near[:32])]
    ranked.extend((float(i), mapping) for i, mapping in enumerate(far[:32], 32))
    selected = select_ranks(ranked[:64])
    assert len(selected) == 32
    assert all(rank <= 24 for rank in selected[:24])
    assert 32 not in selected
    assert 33 in selected


def test_uses_deferred_original_tail_if_no_distinct_outside_candidate():
    identity = tuple(range(8))
    near = [mapping for mapping in permutations(range(8))
            if sum(a != b for a, b in zip(mapping, identity)) <= 3]
    ranked = [(float(i), mapping) for i, mapping in enumerate(near[:64])]
    selected = select_ranks(ranked)
    assert selected == list(range(1, 33))


def test_rejects_unsorted_or_duplicate_mapping_prefix():
    identity = tuple(range(8))
    valid = list(permutations(range(8)))[:64]
    unsorted = [(float(i), mapping) for i, mapping in enumerate(valid)][::-1]
    with pytest.raises(ValueError):
        select_ranks(unsorted)
    duplicate = [(float(i), identity if i == 63 else mapping)
                 for i, mapping in enumerate(valid)]
    with pytest.raises(ValueError):
        select_ranks(duplicate)


def test_rejects_short_or_invalid_prefix():
    identity = tuple(range(8))
    with pytest.raises(ValueError):
        select_ranks([(float(i), identity) for i in range(63)])
    bad = list(permutations(range(8)))
    bad[0] = (0, 1, 2, 3, 4, 4)
    with pytest.raises(ValueError):
        select_ranks([(float(i), mapping) for i, mapping in enumerate(bad[:64])])
