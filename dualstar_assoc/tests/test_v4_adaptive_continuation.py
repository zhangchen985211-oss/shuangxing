"""Behavioral checks for the isolated adaptive local-fit development arm."""

from types import SimpleNamespace
import time

import numpy as np
import pytest

from dualstar.baselines import g0_v4_adaptive_continuation as adaptive


def _candidate(*, nfev=80, success=False, cost=20., positive=True):
    return {
        "J": cost,
        "q": cost,
        "pose": {"R": np.eye(3).tolist(), "t": [1., 0., 0.]},
        "source": "frozen_incumbent:test",
        "nfev": nfev,
        "local_stop_success": success,
        "depth": {"positive_depth": positive, "depth_min": 1.},
    }


def _fit(success, nfev, x=None):
    return SimpleNamespace(success=success, nfev=nfev, x=np.zeros(5) if x is None else x)


class _FakeBatch:
    ids_a = tuple(range(5))
    ids_b = tuple(range(5))
    scene_id = "S0001"
    input_hash = "frozen-input"
    rays_a = SimpleNamespace(bearing=[None] * 10)
    rays_b = SimpleNamespace(bearing=[None] * 10)

    def observations(self, mapping):
        return tuple(mapping)


def _baseline_result(*, timed_out=False):
    row = {**_candidate(nfev=80, success=False), "mapping_columns": [0, 1, 2, 3, 4]}
    return {
        "scene_id": "S0001",
        "input_hash": "frozen-input",
        "method": "uniform",
        "elapsed_s": 1.,
        "diagnostics": {
            "timed_out": timed_out,
            "mappings_possible": 720,
            "mappings_ranked": 720,
            "mappings_started": 32,
            "mappings_completed": 32,
            "feasible_mappings": 1,
            "candidates": [row],
            "uniform_refit": {"baseline_candidates": []},
        },
    }


def test_each_extended_cap_replays_the_same_original_start(monkeypatch):
    calls = []
    starts = []
    increments = []

    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        calls.append(max_nfev)
        starts.append((rotation.copy(), translation.copy()))
        increments.append(x0.copy())
        if len(calls) == 1:
            return (_fit(False, 200), rotation, translation, SimpleNamespace(J=10., q=10.), True,
                    {"positive_depth": True, "depth_min": 1.})
        return (_fit(True, 575), rotation, translation, SimpleNamespace(J=4., q=4.), True,
                {"positive_depth": True, "depth_min": .5})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    trace = {}
    original_start = (np.eye(3), np.array([0., 1., 0.]))
    result = adaptive.continue_row(
        _candidate(), object(), float("inf"), trace=trace, start_pose=original_start
    )

    assert calls == [200, 600]
    assert all(np.array_equal(r, original_start[0]) and np.array_equal(t, original_start[1])
               for r, t in starts)
    assert all(np.array_equal(x, np.zeros(5)) for x in increments)
    assert result["J"] == 4.
    assert result["nfev"] == 575
    assert result["adaptive_work_nfev"] == 775
    assert result["adaptive_completed_cap"] == 600
    assert result["local_stop_success"] is True
    assert trace["outcome"] == "accepted"
    assert [row["cumulative_replay_nfev"] for row in trace["stages"]] == [200, 775]


def test_unresolved_original_start_is_rejected_without_endpoint_fallback(monkeypatch):
    calls = []

    monkeypatch.setattr(adaptive, "_refine_stage", lambda *args: calls.append(args))
    trace = {}
    result = adaptive.continue_row(_candidate(), object(), float("inf"), trace=trace)

    assert result is None
    assert calls == []
    assert trace["outcome"] == "original_start_unresolved"


@pytest.mark.parametrize("success,positive", [(True, False), (False, True)])
def test_converged_infeasible_and_budget_exhausted_fits_are_rejected(monkeypatch, success, positive):
    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        return (_fit(success, max_nfev), rotation, translation, SimpleNamespace(J=2., q=2.), positive,
                {"positive_depth": positive, "depth_min": 1. if positive else -1.})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    trace = {}
    result = adaptive.continue_row(
        _candidate(), object(), float("inf"), trace=trace,
        start_pose=(np.eye(3), np.array([1., 0., 0.])),
    )

    assert result is None
    assert trace["outcome"] == ("converged_infeasible" if success else "nonconverged")


def test_already_converged_candidate_is_not_refit(monkeypatch):
    row = _candidate(nfev=7, success=True)
    monkeypatch.setattr(adaptive, "_refine_stage", lambda *args: pytest.fail("Unexpected continuation"))
    assert adaptive.continue_row(row, object(), float("inf")) is row


def test_missing_completion_marker_is_not_treated_as_converged():
    row = _candidate(nfev=7, success=True)
    del row["local_stop_success"]
    assert adaptive._valid_completed(row) is False


def test_extension_requires_a_consistent_positive_depth_witness(monkeypatch):
    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        return (_fit(True, 120), rotation, translation, SimpleNamespace(J=2., q=2.), True,
                {"positive_depth": False, "depth_min": -0.1})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    trace = {}
    result = adaptive.continue_row(
        _candidate(), object(), float("inf"), trace=trace,
        start_pose=(np.eye(3), np.array([1., 0., 0.])),
    )
    assert result is None
    assert trace["outcome"] == "converged_infeasible"


def test_continuation_refuses_a_partial_or_duplicate_baseline_candidate_pool(monkeypatch):
    batch = _FakeBatch()
    monkeypatch.setattr(adaptive, "_validate_batch", lambda _: None)
    baseline = _baseline_result()
    baseline["diagnostics"]["mappings_completed"] = 31
    result = adaptive.continue_result(baseline, batch, run_start=0.)
    assert result["state"] == "undetermined"
    assert "BASELINE_CANDIDATE_POOL_INCOMPLETE" in result["reason_codes"]
    assert result["diagnostics"]["baseline_candidate_pool_complete"] is False

    duplicate = _baseline_result()
    duplicate["diagnostics"]["candidates"].append(dict(duplicate["diagnostics"]["candidates"][0]))
    duplicate["diagnostics"]["feasible_mappings"] = 2
    result = adaptive.continue_result(duplicate, batch, run_start=0.)
    assert result["state"] == "undetermined"
    assert "BASELINE_CANDIDATE_POOL_INCOMPLETE" in result["reason_codes"]


def test_complete_baseline_with_no_feasible_rows_is_not_mislabeled_incomplete(monkeypatch):
    monkeypatch.setattr(adaptive, "_validate_batch", lambda _: None)
    baseline = _baseline_result()
    baseline["diagnostics"].update(candidates=[], feasible_mappings=0)

    result = adaptive.continue_result(baseline, _FakeBatch(), run_start=0.)

    assert result["state"] == "undetermined"
    assert "BASELINE_CANDIDATE_POOL_INCOMPLETE" not in result["reason_codes"]
    assert result["diagnostics"]["continuation_candidate_coverage_complete"] is True


def test_continuation_rejects_baseline_from_a_different_input(monkeypatch):
    monkeypatch.setattr(adaptive, "_validate_batch", lambda _: None)
    baseline = _baseline_result()
    baseline["input_hash"] = "different-input"
    with pytest.raises(ValueError, match="input hashes differ"):
        adaptive.continue_result(baseline, _FakeBatch(), run_start=0.)


def test_configuration_records_distinct_dynamic_budget_and_acceptance_rule():
    cfg = adaptive.configuration()
    assert cfg["method"] == adaptive.METHOD
    assert cfg["local_budget_schedule"] == [80, 200, 600]
    assert cfg["replay_policy"] == "each_extended_cap_restarts_from_resolved_original_pose_with_zero_increment"
    assert cfg["start_provenance"] == "explicit_original_local_start_pose_v1"
    assert cfg["continuation_trigger"] == "local_stop_success_false_or_nfev_zero"
    assert cfg["partial_continuation_policy"].endswith("except_converged_infeasible_replays")
    assert cfg["extension_acceptance"] == "converged_and_positive_depth_only"
    assert cfg["extension_regression_policy"] == "retain_baseline_row_if_extended_objective_is_worse"
    assert cfg["budget_s"] == 60.


def test_partial_continuation_preserves_pool_and_keeps_successful_extension(monkeypatch):
    mappings = ([0, 1, 2, 3, 4], [1, 0, 2, 3, 4])
    candidates = [
        {**_candidate(cost=20.), "mapping_columns": mappings[0]},
        {**_candidate(cost=30.), "mapping_columns": mappings[1]},
    ]
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: 0.)

    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        return (_fit(True, 121), rotation, translation, SimpleNamespace(J=15., q=15.), True,
                {"positive_depth": True, "depth_min": .8})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    diag = {}
    rows = adaptive.continue_candidates(
        candidates,
        _FakeBatch(),
        1.,
        diag,
        start_resolver=lambda candidate: (np.eye(3), np.array([1., 0., 0.]))
        if candidate["mapping_columns"] == mappings[0] else None,
    )

    by_mapping = {tuple(mapping): row for _, mapping, row in rows}
    assert set(by_mapping) == {tuple(mapping) for mapping in mappings}
    assert by_mapping[tuple(mappings[0])]["J"] == 15.
    assert by_mapping[tuple(mappings[0])]["adaptive_continuation_status"] == "accepted"
    assert by_mapping[tuple(mappings[1])]["J"] == 30.
    assert by_mapping[tuple(mappings[1])]["local_stop_success"] is False
    assert by_mapping[tuple(mappings[1])]["adaptive_continuation_status"] == "original_start_unresolved"
    assert diag["continuation_pool_preserved"] is True
    assert diag["continuations_accepted"] == 1
    assert diag["continuation_fallback_mappings"] == [mappings[1]]


def test_worse_converged_extension_does_not_replace_baseline(monkeypatch):
    mapping = [0, 1, 2, 3, 4]
    candidate = {**_candidate(cost=20.), "mapping_columns": mapping}
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: 0.)

    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        return (_fit(True, 100), rotation, translation, SimpleNamespace(J=25., q=25.), True,
                {"positive_depth": True, "depth_min": .8})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    diag = {}
    rows = adaptive.continue_candidates(
        [candidate], _FakeBatch(), 1., diag,
        start_resolver=lambda _: (np.eye(3), np.array([1., 0., 0.])),
    )

    assert rows[0][2]["J"] == 20.
    assert rows[0][2]["adaptive_continuation_status"] == "completed_without_improvement"
    assert diag["continuations_accepted"] == 0


def test_converged_negative_depth_extension_eliminates_incomplete_baseline(monkeypatch):
    mapping = [0, 1, 2, 3, 4]
    candidate = {**_candidate(cost=20., positive=True), "mapping_columns": mapping}
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: 0.)

    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        return (_fit(True, 140), rotation, translation, SimpleNamespace(J=1., q=1.), False,
                {"positive_depth": False, "depth_min": -0.2})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    diag = {}
    rows = adaptive.continue_candidates(
        [candidate], _FakeBatch(), 1., diag,
        start_resolver=lambda _: (np.eye(3), np.array([1., 0., 0.])),
    )

    assert rows == []
    assert diag["continuation_traces"][0]["mapping_eliminated"] is True
    assert diag["continuation_eliminated_mappings"] == [mapping]
    assert diag["continuation_candidate_coverage_complete"] is True
    assert diag["continuation_pool_preserved"] is False


def test_continuation_trace_and_outcome_counts_are_not_duplicated(monkeypatch):
    mapping = [0, 1, 2, 3, 4]
    already_mapping = [1, 0, 2, 3, 4]
    candidate = {**_candidate(cost=20.), "mapping_columns": mapping}
    already = {**_candidate(nfev=20, success=True, cost=10.), "mapping_columns": already_mapping}
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: 0.)

    def stage(rotation, translation, observations, source, stop, x0, max_nfev):
        return (_fit(True, 120), rotation, translation, SimpleNamespace(J=10., q=10.), True,
                {"positive_depth": True, "depth_min": .5})

    monkeypatch.setattr(adaptive, "_refine_stage", stage)
    diag = {}
    adaptive.continue_candidates(
        [candidate, already], _FakeBatch(), 1., diag,
        start_resolver=lambda _: (np.eye(3), np.array([1., 0., 0.])),
    )
    assert len(diag["continuation_traces"]) == 2
    assert diag["continuations_started"] == 1
    assert diag["continuations_accepted"] == 1
    assert diag["continuations_already_converged"] == 1
    assert diag["continuations_unattempted"] == 0


def test_start_resolver_uses_exact_recorded_pose_when_seed_labels_are_ambiguous(monkeypatch):
    batch = _FakeBatch()
    starts = [np.eye(3), np.diag([-1., -1., 1.]), np.diag([1., -1., -1.])]
    chosen = {"R": starts[2].tolist(), "t": [0., 0., 1.]}
    row = {**_candidate(), "source": "refined:linear", "mapping_columns": [0, 1, 2, 3, 4],
           "continuation_start_pose": chosen}
    calls = []
    monkeypatch.setattr(adaptive.g0, "pose_seeds", lambda *args, **kwargs: calls.append(args))

    resolve = adaptive._uniform_start_resolver([], batch, float("inf"))
    rotation, translation = resolve(row)

    assert np.array_equal(rotation, starts[2])
    assert np.array_equal(translation, np.array([0., 0., 1.]))
    assert calls == []


def test_start_resolver_fails_closed_when_original_pose_provenance_is_missing():
    resolve = adaptive._uniform_start_resolver([], _FakeBatch(), float("inf"))
    assert resolve({**_candidate(), "source": "refined:linear"}) is None


def test_budget_exhaustion_keeps_prior_extension_and_unattempted_baseline(monkeypatch):
    mappings = ([0, 1, 2, 3, 4], [1, 0, 2, 3, 4], [2, 0, 1, 3, 4])
    candidates = [
        {**_candidate(cost=20.), "mapping_columns": mappings[0]},
        {**_candidate(cost=30.), "mapping_columns": mappings[1]},
        {**_candidate(cost=40.), "mapping_columns": mappings[2]},
    ]
    ticks = iter([0., 2.])
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: next(ticks))

    def completed(candidate, observations, stop, *, trace, start_pose):
        trace["outcome"] = "accepted"
        return {**candidate, "J": 10., "local_stop_success": True, "nfev": 120}

    monkeypatch.setattr(adaptive, "continue_row", completed)
    diag = {}
    rows = adaptive.continue_candidates(
        candidates, _FakeBatch(), 1., diag,
        start_resolver=lambda _: (np.eye(3), np.array([1., 0., 0.])),
    )

    by_mapping = {tuple(mapping): row for _, mapping, row in rows}
    assert set(by_mapping) == {tuple(mapping) for mapping in mappings}
    assert by_mapping[tuple(mappings[0])]["J"] == 10.
    assert by_mapping[tuple(mappings[1])]["adaptive_continuation_status"] == "not_attempted_budget"
    assert by_mapping[tuple(mappings[2])]["adaptive_continuation_status"] == "not_attempted_budget"
    assert diag["continuation_budget_exhausted"] is True
    assert diag["continuation_pool_preserved"] is True
    assert diag["continuations_unattempted_budget"] == 2


def test_deadline_during_extension_keeps_prior_success_and_remaining_baselines(monkeypatch):
    mappings = ([0, 1, 2, 3, 4], [1, 0, 2, 3, 4], [2, 0, 1, 3, 4])
    candidates = [
        {**_candidate(cost=20.), "mapping_columns": mappings[0]},
        {**_candidate(cost=30.), "mapping_columns": mappings[1]},
        {**_candidate(cost=40.), "mapping_columns": mappings[2]},
    ]
    ticks = iter([0., 0.])
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: next(ticks))
    calls = []

    def continue_row(candidate, observations, stop, *, trace, start_pose):
        calls.append(tuple(candidate["mapping_columns"]))
        if len(calls) == 1:
            trace["outcome"] = "accepted"
            return {**candidate, "J": 10., "local_stop_success": True, "nfev": 120}
        trace["outcome"] = "deadline"
        raise adaptive.g0.DeadlineExceeded

    monkeypatch.setattr(adaptive, "continue_row", continue_row)
    diag = {}
    rows = adaptive.continue_candidates(
        candidates, _FakeBatch(), 1., diag,
        start_resolver=lambda _: (np.eye(3), np.array([1., 0., 0.])),
    )

    by_mapping = {tuple(mapping): row for _, mapping, row in rows}
    assert set(by_mapping) == {tuple(mapping) for mapping in mappings}
    assert by_mapping[tuple(mappings[0])]["J"] == 10.
    assert by_mapping[tuple(mappings[1])]["adaptive_continuation_status"] == "deadline"
    assert by_mapping[tuple(mappings[2])]["adaptive_continuation_status"] == "not_attempted_budget"
    assert diag["continuation_budget_exhausted"] is True
    assert diag["continuations_accepted"] == 1
    assert diag["continuation_pool_preserved"] is True


def test_unresolved_extension_retains_baseline_candidate(monkeypatch):
    monkeypatch.setattr(adaptive, "CandidateBatch", _FakeBatch)
    monkeypatch.setattr(adaptive.uniform, "solve", lambda *args, **kwargs: _baseline_result())
    result = adaptive.solve(_FakeBatch(), deadline=time.monotonic() + 30.)

    assert result["state"] == "candidate_only"
    assert result["predicted_mapping"] == [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]
    assert result["diagnostics"]["last_phase"] == "adaptive_continuation_partial"
    assert result["diagnostics"]["continuation_fallback_to_baseline"] is True
    assert result["diagnostics"]["continuation_fallback_scope"] == "affected_mappings_only"
    assert result["diagnostics"]["continuation_pool_preserved"] is True
    assert result["diagnostics"]["candidates"][0]["adaptive_continuation_status"] == "original_start_unresolved"
    assert result["reason_codes"] == ["CONTINUATION_START_UNRESOLVED"]


def test_incomplete_baseline_pool_never_emits_a_partial_winner(monkeypatch):
    monkeypatch.setattr(adaptive, "CandidateBatch", _FakeBatch)
    monkeypatch.setattr(adaptive.uniform, "solve", lambda *args, **kwargs: _baseline_result(timed_out=True))
    monkeypatch.setattr(adaptive, "continue_candidates", lambda *args, **kwargs: pytest.fail("Unexpected continuation"))

    result = adaptive.solve(_FakeBatch(), deadline=time.monotonic() + 30.)

    assert result["state"] == "undetermined"
    assert result["predicted_mapping"] == []
    assert result["J"] is None
    assert result["diagnostics"]["candidates"] == []
    assert result["reason_codes"] == ["SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"]


def test_solve_caps_baseline_at_43_seconds_and_preserves_earlier_outer_deadline(monkeypatch):
    monkeypatch.setattr(adaptive, "CandidateBatch", _FakeBatch)
    monkeypatch.setattr(adaptive.time, "monotonic", lambda: 100.)
    captured = {}

    def baseline(batch, *, deadline):
        captured["baseline_deadline"] = deadline
        return _baseline_result()

    monkeypatch.setattr(adaptive.uniform, "solve", baseline)
    monkeypatch.setattr(adaptive, "continue_result", lambda *args, **kwargs: {"captured": kwargs})
    adaptive.solve(_FakeBatch(), deadline=200.)
    assert captured["baseline_deadline"] == 143.
    adaptive.solve(_FakeBatch(), deadline=120.)
    assert captured["baseline_deadline"] == 120.

