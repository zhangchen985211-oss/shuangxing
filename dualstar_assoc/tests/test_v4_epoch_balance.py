"""Regression tests for the fixed-budget coverage ablation."""

from dataclasses import replace
from itertools import permutations
import time

import pytest

from dualstar.baselines import g0_v4, g0_v4_epoch_balance as balance, g0_v4_rank
from test_v4_candidate import admit, raw_view


def test_epoch_balance_replays_baseline_norm_r2_and_preserves_budget():
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    reference = sorted(g0_v4_rank._rankings(batch, "norm_r2", time.monotonic() + 5.))
    baseline, variant = balance.rank_orders(batch, deadline=time.monotonic() + 5.)
    assert [(cost, mapping) for cost, mapping, _, _ in baseline] == reference
    assert len(variant) == len(set(row[1] for row in variant)) == 120
    assert variant[:16] == baseline[:16]
    assert len(variant[:32]) == balance.WIDTH == g0_v4.BEAM_WIDTH == 32
    for cost, _, early, late in baseline:
        assert cost == pytest.approx((early + late) * len(batch.ids_a), rel=1e-14)


def test_low_total_cost_can_lose_extra_slot_on_worst_epoch_and_ties_are_stable(monkeypatch):
    batch, _ = admit(raw_view())
    mappings = list(permutations(range(len(batch.ids_a))))
    # Prefix is always retained. The rest has at least 16 balanced alternatives to the uneven row.
    prefix = [(1., mapping, .1, .1) for mapping in mappings[:16]]
    uneven = (30., mappings[16], 0., 6.)
    alternatives = [(40., mapping, 4., 4.) for mapping in mappings[17:]]
    monkeypatch.setattr(balance, "_rankings", lambda *_: iter([*reversed(alternatives), uneven, *reversed(prefix)]))
    baseline, variant = balance.rank_orders(batch, deadline=time.monotonic() + 5.)
    assert baseline[16] == uneven
    assert variant[:32] == prefix + alternatives[:16]


def test_non_two_epoch_input_rejected():
    batch, _ = admit(raw_view())
    with pytest.raises(ValueError, match="two complete epochs"):
        balance.rank_orders(replace(batch, exposures=batch.exposures[:1]), deadline=time.monotonic() + 5.)


def test_expired_ranking_deadline_returns_no_partial_order():
    batch, _ = admit(raw_view())
    with pytest.raises(g0_v4.DeadlineExceeded):
        balance.rank_orders(batch, deadline=time.monotonic())
