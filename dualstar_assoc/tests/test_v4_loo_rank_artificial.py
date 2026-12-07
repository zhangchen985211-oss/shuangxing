"""Artificial-only checks for the leave-one-track-out ranking gate."""

import math
import time

from audit_v4_loo_rank_artificial_20261123 import hybrid_selection, leave_one_track_out_cost
from dualstar.baselines import g0_v4_rank as baseline
from test_v4_rank_cov import synthetic


def test_loo_cost_is_finite_and_deterministic_without_truth_access():
    batch, truth = synthetic(0)
    first = leave_one_track_out_cost(batch, truth)
    second = leave_one_track_out_cost(batch, truth)
    assert math.isfinite(first) and first >= 0.0
    assert first == second


def test_loo_ranking_is_exhaustive_and_uses_fixed_ties():
    batch, truth = synthetic(4)
    from audit_v4_loo_rank_artificial_20261123 import _rank
    from itertools import permutations

    costs = [(leave_one_track_out_cost(batch, mapping), mapping)
             for mapping in permutations(range(len(batch.ids_a)))]
    assert len(costs) == math.factorial(len(batch.ids_a))
    assert 1 <= _rank(costs, truth) <= len(costs)
    assert list(baseline._rankings(batch, "norm_r2", time.monotonic() + 60.0))


def test_hybrid_shortlist_has_fixed_width_and_protects_original_prefix():
    batch, _ = synthetic(2)
    from itertools import permutations

    base_costs = list(baseline._rankings(batch, "norm_r2", time.monotonic() + 60.0))
    loo_costs = [(leave_one_track_out_cost(batch, mapping), mapping)
                 for mapping in permutations(range(len(batch.ids_a)))]
    selected = hybrid_selection(base_costs, loo_costs)
    base_order = [mapping for _, mapping in sorted(base_costs)]
    assert len(selected) == baseline.v1.BEAM_WIDTH
    assert len(set(selected)) == baseline.v1.BEAM_WIDTH
    assert selected[:baseline.v1.BEAM_WIDTH // 2] == base_order[:baseline.v1.BEAM_WIDTH // 2]


def test_hybrid_shortlist_skips_protected_mappings_before_taking_loo_budget():
    from itertools import permutations

    base_order = list(permutations(range(5)))
    loo_order = base_order[:3] + base_order[50:78]
    base_costs = [(float(index), mapping) for index, mapping in enumerate(base_order)]
    loo_costs = [(float(index), mapping) for index, mapping in enumerate(loo_order)]
    assert hybrid_selection(base_costs, loo_costs) == base_order[:16] + base_order[50:66]
    assert hybrid_selection(base_costs, loo_costs[:4]) == base_order[:16] + base_order[50:51] + base_order[16:31]


def test_loo_gate_does_not_use_formal_or_dev_inputs():
    batch, truth = synthetic(1)
    assert batch.scene_id == "S1000"
    assert truth == tuple(truth)
    assert math.isfinite(leave_one_track_out_cost(batch, truth))
