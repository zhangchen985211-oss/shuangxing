"""Unit checks for the post-hoc competing-fit diagnostic comparisons."""

import pytest

from audit_v4_uf_pair_fit_20261127 import _compare, _same_cost


@pytest.mark.parametrize(
    ('reference', 'winner', 'expected'),
    [(1.0, 2.0, 'lower_J'), (2.0, 1.0, 'higher_J'), (1.0, 1.0 + 1e-9, 'near_tie')],
)
def test_paired_fit_comparison(reference, winner, expected):
    assert _compare(reference, winner) == expected


def test_missing_positive_depth_fit_is_not_compared():
    assert _compare(None, 1.0) == 'no_feasible_reference'
    assert _same_cost(5.0, 5.0 + 1e-9)
