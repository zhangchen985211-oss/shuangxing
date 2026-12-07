"""Exercise the v2 resource screen with no project data and fake budgets."""

from itertools import permutations
import random

import pytest

from audit_v4_loo_rank_artificial_20261123 import hybrid_selection
from audit_v4_loo_rank_resources_20261123 import _bounded_hybrid, _bounded_loo


@pytest.mark.parametrize('loo_count', [0, 8, 16, 100, 720])
def test_bounded_hybrid_matches_frozen_selection_on_overlap_and_ties(loo_count):
    rng = random.Random(45)
    mappings = list(permutations(range(6)))
    base_costs = [(rng.randrange(3), m) for m in mappings]
    rng.shuffle(mappings)
    loo_costs = [(rng.randrange(3), m) for m in mappings[:loo_count]]
    base_order = [m for _, m in sorted(base_costs)]
    assert _bounded_hybrid(base_order, loo_costs, 32, 16) == hybrid_selection(base_costs, loo_costs)


def test_expired_budget_does_not_return_partial_loo_shortlist():
    base_order = list(reversed(list(permutations(range(6)))))
    clock = iter([0., 1., 2.])
    selected, evaluated, state, _ = _bounded_loo(
        6, lambda m: 0., base_order, 32, 16, 2., clock=lambda: next(clock),
    )
    assert (selected, evaluated, state) == (base_order[:32], 2, 'FALLBACK_RANK_BUDGET')


def test_expired_selection_does_not_return_hybrid():
    base_order = list(reversed(list(permutations(range(6)))))
    clock = iter([0.] * 721 + [3.])
    selected, evaluated, state, selection_s = _bounded_loo(
        6, lambda m: 0., base_order, 32, 16, 2., clock=lambda: next(clock),
    )
    assert (selected, evaluated, state, selection_s) == (base_order[:32], 720, 'FALLBACK_RANK_BUDGET', 3.)


def test_nonfinite_loo_defaults_to_original_shortlist():
    base_order = list(permutations(range(6)))
    selected, evaluated, state, _ = _bounded_loo(
        6, lambda m: float('nan'), base_order, 32, 16, 2., clock=lambda: 0.,
    )
    assert (selected, evaluated, state) == (base_order[:32], 0, 'FALLBACK_NONFINITE')


def test_insufficient_track_count_never_calls_loo():
    base_order = list(permutations(range(5)))

    def forbidden(mapping):
        pytest.fail(f'LOO should not be used for N=5: {mapping!r}')

    selected, evaluated, state, _ = _bounded_loo(5, forbidden, base_order, 32, 16, 2.)
    assert (selected, evaluated, state) == (base_order[:32], 0, 'FALLBACK_N_LT_6')
