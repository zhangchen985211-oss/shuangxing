"""Checks on construction, depth feasibility, and fixed-width membership."""

from dataclasses import replace
from fractions import Fraction
from itertools import permutations
import time

import numpy as np
import pytest

from dualstar.baselines import g0_v4_pose_assignment as probe
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from dualstar.geometry.refinement import check_positive_depth
from test_v4_rank_cov import synthetic
from v4_k3_joint_artificial import make_fixture


def test_exact_assignment_accounts_for_conflicts_and_ties():
    positive = np.ones((2, 2), dtype=bool)
    costs = [[.125, .25], [.125, 1.]]
    assert probe._solve_edges(costs, positive) == (Fraction(3, 8), (1, 0))
    assert probe._solve_edges([[.125]*2]*2, positive) == (Fraction(1, 4), (0, 1))
    positive[:, 1] = False
    assert probe._solve_edges(costs, positive) is None


def test_fixed_pose_recovers_nonidentity_bijection_with_positive_depth():
    batch, _, correct, r, t = make_fixture()
    n = len(correct)
    pairs = probe._all_pair_observations(batch)
    score, mapping = probe._proposal_at_pose(pairs, n, r, t)
    assert mapping == correct and score < 1e-20
    assert check_positive_depth(r, t, batch.observations(correct))[0]
    assert not check_positive_depth(r, -t, batch.observations(correct))[0]
    wrong_sign = probe._proposal_at_pose(pairs, n, r, -t)
    assert wrong_sign is None or wrong_sign[1] != correct


def test_edge_requires_depth_in_both_epochs():
    batch, _, _, r, t = make_fixture()
    m = len(batch.ids_a)
    pairs = probe._all_pair_observations(batch)
    # Reversing all B rays only at epoch two makes those pairs incompatible
    # with simultaneously positive depths in both cameras at this pose.
    old = pairs.b
    bearing, tangent = old.bearing.copy(), old.tangent.copy()
    bearing[m*m:] *= -1
    tangent[m*m:, :, 1] *= -1
    inconsistent = probe.CovariantPairs(pairs.a, probe.CovariantRays(bearing, tangent, old.covariance), pairs.mapping)
    assert probe._proposal_at_pose(inconsistent, m, r, t) is None


def test_novel_and_original_slots_keep_the_full_fixed_width():
    ranked = [(float(i), p) for i, p in enumerate(permutations(range(5)))]
    empty = probe._select(ranked, {}, 64, 0)
    assert empty.original == empty.proposed
    first, second = ranked[99][1], ranked[66][1]
    result = probe._select(ranked, {empty.original[-1]: Fraction(0), first: Fraction(3), second: Fraction(3)}, 64, 3)
    assert result.proposed == (*empty.original[:16], second, first, *empty.original[16:30])
    assert result.novel_proposals == (second, first)


def test_end_to_end_uses_only_fixed_poses_and_enforces_deadline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Full mapping refinement on candidate generation path")

    monkeypatch.setattr(probe.rank, '_fit_mapping', unexpected)
    monkeypatch.setattr(probe.rank.v1, '_refine', unexpected)
    batch, _ = synthetic()
    batch = replace(batch, exposures=ENDPOINTS)
    result = probe.shortlists(batch, deadline=time.monotonic()+10.)
    assert result.pose_evaluations == 64
    assert 0 <= len(result.novel_proposals) <= result.feasible_poses <= 64
    assert len(set(result.proposed)) == len(result.original) == 32
    assert result.original[:16] == result.proposed[:16]
    with pytest.raises(probe.rank.v1.DeadlineExceeded):
        probe.shortlists(batch, deadline=time.monotonic()-1.)
