"""Artificial numerical reference checks, with no dataset or truth access."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace

import numpy as np
import pytest

import dualstar.baselines.g0 as g0
from dualstar.baselines.g0 import solve_g0
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
from test_geometry import make_synthetic_batch


def _assert_json_result(result):
    json.dumps(result, allow_nan=False)
    assert result["state"] in {"candidate_match", "undetermined"}
    assert result["confirmation_policy"] == "candidate_only"
    assert result["objective_version"] == "objective_v1"
    assert result["elapsed_s"] >= 0
    assert "continuous-global" in result["diagnostics"]["top2_gap_reference"]


@pytest.mark.parametrize("view", ["forward", "negative_z"])
def test_artificial_nonidentity_mapping_and_multiepoch_pose(view):
    batch, R, t, mapping = make_synthetic_batch(view=view, permutation=(2, 4, 1, 0, 3))
    result = solve_g0(batch, mode="beam", beam_width=3, five_point_subsets=1, max_nfev=40, budget_s=5)
    _assert_json_result(result)
    assert result["state"] == "candidate_match"
    expected = [[int(a), int(batch.tracklet_ids_b[j])] for a, j in zip(batch.tracklet_ids_a, mapping)]
    assert result["predicted_mapping"] == expected
    assert result["J"] < 1e-16
    assert result["diagnostics"]["mappings_ranked"] == 120
    assert result["diagnostics"]["mappings_started"] == 3
    assert result["diagnostics"]["mappings_completed"] == 3
    assert result["diagnostics"]["mappings_unrefined"] == 117
    assert result["diagnostics"]["beam_cut"] == 117
    assert result["diagnostics"]["completion_state"] == "beam_complete"
    assert not result["discrete_exhaustive"]
    pose = result["pose"]
    reevaluated = evaluate_objective(essential_from_pose(pose["R"], pose["t"]), observations_for_mapping(batch, mapping))
    assert result["J"] == pytest.approx(reevaluated.J, abs=1e-20)
    assert result["q"] == pytest.approx(result["J"]/(batch.k*batch.n_a - 5), abs=1e-20)


def test_discrete_exhaustive_only_after_every_mapping_completed():
    batch, _, _, _ = make_synthetic_batch()
    result = solve_g0(batch, five_point_subsets=0, max_nfev=1, budget_s=5)
    _assert_json_result(result)
    assert result["mappings_total"] == 120
    assert result["mappings_refined"] == 120
    assert result["diagnostics"]["mappings_ranked"] == 120
    assert result["diagnostics"]["mappings_completed"] == 120
    assert result["diagnostics"]["mappings_unrefined"] == 0
    assert result["discrete_exhaustive"]
    assert "REFERENCE_INCOMPLETE" not in result["reason_codes"]
    # These were bounded local fits, even when every discrete mapping was visited.
    assert any(item["failed_fits"] > 0 for item in result["diagnostics"]["mapping_fit"])


def test_zero_budget_does_not_enumerate_rank_or_claim_discrete_completion(monkeypatch):
    batch, _, _, _ = make_synthetic_batch(n=8)
    monkeypatch.setattr(g0, "_ranking_score", lambda *args, **kwargs: pytest.fail("no budget for ranking"))
    result = solve_g0(batch, mode="beam", budget_s=0)
    _assert_json_result(result)
    assert result["state"] == "undetermined"
    assert result["J"] is None and result["pose"] is None
    assert result["mappings_total"] == 40320
    assert result["mappings_refined"] == 0
    assert result["diagnostics"]["mappings_ranked"] == 0
    assert result["diagnostics"]["mappings_started"] == 0
    assert "TIMEOUT" in result["reason_codes"]
    assert "REFERENCE_INCOMPLETE" in result["reason_codes"]
    assert not result["discrete_exhaustive"]


def test_partial_ranking_is_explicitly_incomplete_and_all_costs_are_timed(monkeypatch):
    batch, _, _, _ = make_synthetic_batch(n=7)
    tick = [0.]
    original_ranking = g0._ranking_score

    def time_limited_ranking(*args, **kwargs):
        tick[0] += 1.
        return original_ranking(*args, **kwargs)

    monkeypatch.setattr(g0.time, "monotonic", lambda: tick[0])
    monkeypatch.setattr(g0, "_ranking_score", time_limited_ranking)
    result = solve_g0(batch, mode="beam", budget_s=3)
    assert result["elapsed_s"] == 3
    assert result["diagnostics"]["mappings_ranked"] == 3
    assert not result["diagnostics"]["ranking_complete"]
    assert result["diagnostics"]["mappings_started"] == 0
    assert "TIMEOUT" in result["reason_codes"]


def test_absolute_deadline_overrides_remaining_relative_budget():
    batch, _, _, _ = make_synthetic_batch()
    result = solve_g0(batch, budget_s=60, deadline=time.monotonic() - 1)
    assert result["mappings_refined"] == 0
    assert "TIMEOUT" in result["reason_codes"]


def test_budget_preserves_best_mapping_and_counts_partial_fit(monkeypatch):
    batch, R, t, truth_mapping = make_synthetic_batch(permutation=(4, 3, 1, 2, 0))
    tick = [0.]
    calls = []

    def bounded_fit(batch_arg, mapping, **kwargs):
        calls.append(mapping)
        J = 1. if len(calls) == 1 else 0.5
        timed_out = len(calls) == 2
        tick[0] = 1. if not timed_out else 10.
        return {
            "mapping_columns": list(mapping), "J": J, "q": J/5,
            "feasible": True, "pose": {"R": R.tolist(), "t": t.tolist()},
        }, {"fits": 1, "completed": not timed_out, "timed_out": timed_out}

    monkeypatch.setattr(g0.time, "monotonic", lambda: tick[0])
    monkeypatch.setattr(g0, "_fit_one", bounded_fit)
    result = solve_g0(batch, budget_s=10)
    _assert_json_result(result)
    assert result["state"] == "candidate_match"
    assert result["J"] == 0.5
    assert result["mappings_refined"] == 2
    assert result["diagnostics"]["mappings_started"] == 2
    assert result["diagnostics"]["mappings_completed"] == 1
    assert result["top2_gap"] == 0.5
    assert "TIMEOUT" in result["reason_codes"]
    assert "REFERENCE_INCOMPLETE" in result["reason_codes"]


def test_beam_seven_tracks_ranks_all_5040_and_reports_truncation():
    batch, _, _, mapping = make_synthetic_batch(n=7, k=3, permutation=(5, 3, 2, 6, 0, 4, 1))
    result = solve_g0(batch, mode="beam", beam_width=1, five_point_subsets=0, max_nfev=30, budget_s=5)
    _assert_json_result(result)
    assert result["diagnostics"]["ranking_complete"]
    assert result["diagnostics"]["mappings_ranked"] == math.factorial(7)
    assert result["diagnostics"]["mappings_completed"] == 1
    assert result["diagnostics"]["beam_cut"] == 5039
    assert result["top2_gap"] is None
    assert result["J"] < 1e-15
    expected = [[int(a), int(batch.tracklet_ids_b[j])] for a, j in zip(batch.tracklet_ids_a, mapping)]
    assert result["predicted_mapping"] == expected


def test_stable_score_ties_and_gap_use_distinct_mappings(monkeypatch):
    batch, R, t, _ = make_synthetic_batch()
    seen = []
    monkeypatch.setattr(g0, "_ranking_score", lambda *args, **kwargs: (1., {}))

    def fake_fit(batch_arg, mapping, **kwargs):
        seen.append(mapping)
        return {
            "mapping_columns": list(mapping), "J": 1., "q": .2,
            "feasible": True, "pose": {"R": R.tolist(), "t": t.tolist()},
        }, {"fits": 1, "completed": True, "timed_out": False}

    monkeypatch.setattr(g0, "_fit_one", fake_fit)
    result = solve_g0(batch, mode="beam", beam_width=2, budget_s=5)
    assert seen == [(0, 1, 2, 3, 4), (0, 1, 2, 4, 3)]
    assert result["top2_gap"] == 0.
    assert result["state"] == "candidate_match"


@pytest.mark.parametrize("change,expected", [
    ({"valid_b": np.zeros((2, 5), dtype=bool)}, "MISSING_OBSERVATION"),
    ({"sigma_b_rad": np.full((2, 5), 2e-3)}, "SIGMA_POLICY_MISMATCH"),
    ({"times_b_s": np.full((2, 5), 50.)}, "TIME_NOT_ALIGNED"),
])
def test_core_input_failures_return_undetermined(change, expected):
    batch, _, _, _ = make_synthetic_batch()
    result = solve_g0(replace(batch, **change))
    _assert_json_result(result)
    assert result["state"] == "undetermined"
    assert expected in result["reason_codes"]


def test_exhaustive_does_not_silently_expand_to_n7():
    batch, _, _, _ = make_synthetic_batch(n=7)
    result = solve_g0(batch, mode="exhaustive")
    assert "N_UNSUPPORTED" in result["reason_codes"]
    assert result["mappings_refined"] == 0


@pytest.mark.parametrize("options", [
    {"mode": "unknown"}, {"budget_s": -1.}, {"budget_s": float("nan")},
    {"beam_width": 0}, {"five_point_subsets": -1}, {"max_nfev": 0},
    {"seed": True}, {"v_floor": 0}, {"deadline": float("inf")},
    {"ftol": 0.}, {"seed_family": ""},
])
def test_bad_options_fail_explicitly(options):
    batch, _, _, _ = make_synthetic_batch()
    with pytest.raises(ValueError):
        solve_g0(batch, **options)


def test_solver_has_no_filesystem_reads_or_truth_dependency(monkeypatch):
    import builtins
    from pathlib import Path

    batch, _, _, _ = make_synthetic_batch()

    def forbidden(*args, **kwargs):
        raise AssertionError("Numerical solve must not read files or truth")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    result = solve_g0(batch, mode="beam", beam_width=1, five_point_subsets=0, max_nfev=1, budget_s=5)
    _assert_json_result(result)
    assert result["state"] == "candidate_match"


def test_seed_and_optimizer_configuration_reaches_shared_fit(monkeypatch):
    batch, _, _, _ = make_synthetic_batch()
    seen = []

    def fake_fit(observations, **kwargs):
        seen.append(kwargs)
        return None, None, {"fits": 1, "completed": True, "timed_out": False}

    monkeypatch.setattr(g0, "fit_mapping", fake_fit)
    result = solve_g0(
        batch, mode="beam", beam_width=1, five_point_subsets=2,
        seed_family="custom_shared_family", ftol=1e-8, xtol=2e-8, gtol=3e-8,
    )
    assert result["state"] == "undetermined"
    assert len(seen) == 1
    assert seen[0]["seed_family"] == "custom_shared_family"
    assert seen[0]["ftol"] == 1e-8
    assert seen[0]["xtol"] == 2e-8
    assert seen[0]["gtol"] == 3e-8
