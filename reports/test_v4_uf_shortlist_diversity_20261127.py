"""Small synthetic checks for read-only shortlist structural metrics."""

from itertools import permutations

from audit_v4_uf_shortlist_diversity_20261127 import boundary_structure, mapping_distance, prefix_structure


def test_permutation_hamming_distance_and_swap_minimum():
    identity = (0, 1, 2, 3)
    swap = (1, 0, 2, 3)
    reverse = (3, 2, 1, 0)
    assert mapping_distance(identity, identity) == 0
    assert mapping_distance(identity, swap) == 2
    assert mapping_distance(identity, reverse) == 4


def test_prefix_metric_uses_unique_edges_and_all_pairs():
    maps = [
        (0.0, (0, 1, 2)),
        (1.0, (1, 0, 2)),
        (2.0, (2, 1, 0)),
    ]
    row = prefix_structure(maps, 3, 3)
    assert row['edge_types_covered'] == 7
    assert row['edge_type_universe'] == 9
    assert row['pair_count'] == 3
    assert row['pairs_at_distance_2'] == 2


def test_full_permutation_set_covers_every_possible_edge():
    maps = [(float(i), m) for i, m in enumerate(permutations(range(3)))]
    row = prefix_structure(maps, 3, 6)
    assert row['edge_types_covered'] == 9
    assert row['pairwise_hamming_min'] == 2
    assert row['pairwise_hamming_max'] == 3


def test_boundary_uses_protected_prefix_not_truth():
    basis = tuple(range(6))
    near = next(m for m in permutations(basis) if mapping_distance(basis, m) == 2)
    far = basis[::-1]
    rank = [(float(i), basis) for i in range(1, 25)]  # Isolate the boundary predicate.
    rank.extend((float(i), near) for i in range(25, 33))
    rank.extend((float(i), far) for i in range(33, 65))
    row = boundary_structure(rank)
    assert [x['rank'] for x in row['redundant_tail_vs_anchors']] == list(range(25, 33))
    assert [x['rank'] for x in row['distinct_outside_vs_anchors']] == list(range(33, 65))
    assert row['distinct_outside_vs_anchors'][0]['rank_J_ratio_to_cutoff'] == 33 / 32
