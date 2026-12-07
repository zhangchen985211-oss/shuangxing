from copy import deepcopy
from itertools import permutations
import time

import pytest

from dualstar.baselines import g0_v4_middle_rank as middle, g0_v4_rank as rank
from v4_k3_joint_artificial import make_fixture


def test_missing_middle_replays_original_order():
    batch, document, *_ = make_fixture()
    stop = time.monotonic() + 5.
    original, proposed = middle.rank_orders(batch, None, deadline=stop)
    assert original == proposed
    assert [(j, p) for j, p, _ in original] == sorted(rank._rankings(batch, 'norm_r2', stop))
    assert all(j_mid is None for _, _, j_mid in proposed)


def test_midpoint_cost_only_reorders_unprotected_mappings(monkeypatch):
    batch, document, *_ = make_fixture()
    permutations_n = list(permutations(range(len(batch.ids_a))))
    retained = [(1., p, 5.) for p in permutations_n[:16]]
    downgraded = (10., permutations_n[16], 99.)
    promoted = [(20., p, 1.) for p in permutations_n[17:]]
    monkeypatch.setattr(middle, "_costs", lambda *_: iter([*reversed(promoted), downgraded, *reversed(retained)]))
    original, proposed = middle.rank_orders(batch, document, deadline=time.monotonic() + 5.)
    assert original[16] == downgraded
    assert proposed[:32] == [*retained, *promoted[:16]]
    assert len({row[1] for row in proposed}) == len(original)


def test_middle_observations_do_not_affect_endpoint_score():
    batch, document, *_ = make_fixture()
    changed = deepcopy(document)
    a, b, c = changed["sides"]["A"][0]["bearing"]
    changed["sides"]["A"][0]["bearing"] = [-a, -b, c]
    original, _ = middle.rank_orders(batch, document, deadline=time.monotonic() + 5.)
    other, _ = middle.rank_orders(batch, changed, deadline=time.monotonic() + 5.)
    assert [(j, p) for j, p, _ in original] == [(j, p) for j, p, _ in other]
    assert any(x[2] != y[2] for x, y in zip(original, other))
