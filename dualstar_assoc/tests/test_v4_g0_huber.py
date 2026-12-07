import time

import numpy as np
import pytest

from dualstar.baselines import g0_v4_huber as huber
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective_v2 import objective_v2
from test_v4_candidate import admit, raw_view


def test_huber_J_matches_l2_inside_delta_and_has_linear_outlier_growth():
    delta = huber.DELTA
    residuals = np.array([0.5, -1.0, delta, 2.0 * delta])
    expected = 0.5**2 + 1.0**2 + 4.0 * delta**2
    assert huber.huber_J(residuals) == pytest.approx(expected, rel=1e-14)

    # Above delta, adding one more delta increases the cost linearly by 2*delta**2.
    increment = huber.huber_J([3.0 * delta]) - huber.huber_J([2.0 * delta])
    assert increment == pytest.approx(2.0 * delta**2, rel=1e-14)


def test_huber_can_prefer_four_consistent_constraints_over_one_gross_outlier():
    consistent_with_one_outlier = [0.0, 0.0, 0.0, 0.0, 10.0]
    consistently_moderate_alternative = [2.6] * 5
    assert sum(x * x for x in consistently_moderate_alternative) < sum(
        x * x for x in consistent_with_one_outlier
    )
    assert huber.huber_J(consistent_with_one_outlier) < huber.huber_J(
        consistently_moderate_alternative
    )


@pytest.mark.parametrize("residuals,delta", [([], 1.0), ([np.nan], 1.0), ([1.0], 0.0), ([1.0], float("inf"))])
def test_huber_J_rejects_invalid_inputs(residuals, delta):
    with pytest.raises(ValueError):
        huber.huber_J(residuals, delta)


def test_solve_reports_robust_selection_and_recomputable_l2_q(monkeypatch):
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    monkeypatch.setattr(huber, "BEAM_WIDTH", 32)
    monkeypatch.setattr(huber, "REFINE_SEEDS", 1)
    prediction = huber.solve(batch, deadline=time.monotonic() + 20.0)

    assert prediction["state"] == "candidate_only", prediction["reason_codes"]
    assert prediction["method"] == huber.METHOD
    assert prediction["robust_delta"] == huber.DELTA
    candidates = prediction["diagnostics"]["candidates"]
    assert len(candidates) >= 1
    assert candidates == sorted(candidates, key=lambda row: (row["robust_J"], row["mapping_columns"]))

    chosen = candidates[0]
    observations = batch.observations(tuple(chosen["mapping_columns"]))
    E = essential_from_pose(chosen["pose"]["R"], chosen["pose"]["t"])
    l2 = objective_v2(E, observations)
    assert prediction["J"] == pytest.approx(l2.J, rel=1e-12, abs=1e-12)
    assert prediction["q"] == pytest.approx(l2.q, rel=1e-12, abs=1e-12)
    assert prediction["robust_J"] == pytest.approx(chosen["robust_J"], rel=1e-12, abs=1e-12)


def test_expired_deadline_never_returns_partial_candidate():
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    prediction = huber.solve(batch, deadline=time.monotonic())
    assert prediction["state"] == "undetermined"
    assert prediction["reason_codes"] == ["SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"]
    assert prediction["pose"] is None and prediction["predicted_mapping"] == []
