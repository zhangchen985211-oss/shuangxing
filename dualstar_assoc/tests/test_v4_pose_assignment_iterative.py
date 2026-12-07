from dataclasses import replace
from itertools import permutations
import time

import pytest

from dualstar.baselines import g0_v4_pose_assignment_iterative as iterative
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from test_v4_rank_cov import synthetic
from v4_k3_joint_artificial import make_fixture


def test_iteration_keeps_width_prefix_and_operation_budget_and_is_deterministic(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('Full mapping refinement is outside the shortlisted mechanism')

    monkeypatch.setattr(iterative.rank, '_fit_mapping', unexpected)
    batch, _ = synthetic(1000)
    batch = replace(batch, exposures=ENDPOINTS)
    first = iterative.shortlists(batch, deadline=time.monotonic() + 20.)
    second = iterative.shortlists(batch, deadline=time.monotonic() + 20.)
    assert first == second
    assert len(set(first.original)) == iterative.WIDTH
    assert first.static.expanded_mappings[:iterative.ROUND_WIDTH] == first.feedback.expanded_mappings[:iterative.ROUND_WIDTH]
    assert first.static.feedback_mappings == first.static.feedback_outside_static_prefix == 0
    for arm in (first.static, first.feedback):
        assert len(arm.proposed) == len(set(arm.proposed)) == iterative.WIDTH
        assert arm.proposed[:iterative.PROTECTED] == first.original[:iterative.PROTECTED]
        assert len(set(arm.expanded_mappings)) == iterative.MAPPING_BUDGET
        assert 0 <= arm.feasible_poses <= arm.pose_evaluations == iterative.POSE_BUDGET
        assert all(p not in first.original for p in arm.novel_proposals)


def test_empty_proposal_order_preserves_original_beam():
    ranked = [(float(i), p) for i, p in enumerate(permutations(range(6)))]
    proposed, novel = iterative._select(ranked, {})
    assert proposed == tuple(p for _, p in ranked[:iterative.WIDTH])
    assert novel == ()


def test_nominal_geometry_retains_true_mapping_in_both_arms():
    batch, _, truth, _, _ = make_fixture()
    comp = iterative.shortlists(batch, deadline=time.monotonic() + 10.)
    assert truth in comp.original and truth in comp.static.proposed and truth in comp.feedback.proposed


def test_no_feasible_assignments_falls_back_without_extra_work(monkeypatch):
    monkeypatch.setattr(iterative.fixed, '_proposal_at_pose', lambda *args: None)
    batch, _, _, _, _ = make_fixture()
    comp = iterative.shortlists(batch, deadline=time.monotonic() + 10.)
    assert comp.static == comp.feedback
    assert comp.feedback.proposed == comp.original
    assert comp.feedback.pose_evaluations == iterative.POSE_BUDGET
    assert comp.feedback.feasible_poses == comp.feedback.feedback_mappings == 0


def test_expired_deadline_fails_before_emitting_shortlist():
    batch, _ = synthetic(1001)
    batch = replace(batch, exposures=ENDPOINTS)
    with pytest.raises(iterative.rank.v1.DeadlineExceeded):
        iterative.shortlists(batch, deadline=time.monotonic() - 1.)
