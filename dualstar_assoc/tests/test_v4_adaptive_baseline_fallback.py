from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from dualstar.baselines import g0_v4_adaptive_baseline_fallback as fallback


def _row(mapping, objective, *, nfev=10, success=True):
    return {
        "mapping_columns": list(mapping),
        "J": objective,
        "q": objective / 2,
        "pose": {"R": np.eye(3).tolist(), "t": [1.0, 0.0, 0.0]},
        "depth": {"positive_depth": True, "depth_min": 0.5},
        "nfev": nfev,
        "local_stop_success": success,
        "source": "baseline:test",
    }


def test_infeasible_replay_restores_only_its_positive_depth_baseline():
    retained = _row((0, 1), 2.0, nfev=80, success=False)
    continued = {**_row((1, 0), 3.0), "adaptive_continuation_status": "already_converged"}
    baseline = {
        "input_hash": "same",
        "diagnostics": {"candidates": [retained, _row((1, 0), 3.0)]},
    }
    trace = {
        "mapping_columns": [0, 1],
        "outcome": "converged_infeasible",
        "mapping_eliminated": True,
        "initial": {
            "J": 2.0,
            "q": 1.0,
            "nfev": 80,
            "local_stop_success": False,
            "depth_positive": True,
        },
    }
    result = {
        "input_hash": "same",
        "state": "candidate_only",
        "reason_codes": [],
        "predicted_mapping": [[10, 21], [11, 20]],
        "J": 3.0,
        "q": 1.5,
        "pose": continued["pose"],
        "top2_gap": None,
        "diagnostics": {
            "continuation_traces": [trace, {"mapping_columns": [1, 0], "outcome": "already_converged"}],
            "continuation_candidate_pool_size": 2,
            "continuation_candidate_coverage_complete": True,
            "continuation_eliminated_mappings": [[0, 1]],
            "continuations_eliminated_infeasible": 1,
            "continuations_converged_infeasible": 1,
            "continuation_fallback_mappings": [],
            "candidates": [continued],
            "feasible_mappings": 1,
        },
    }
    original = deepcopy(result)
    batch = SimpleNamespace(ids_a=(10, 11), ids_b=(20, 21))

    output = fallback.retain_infeasible_replay_baselines(result, baseline, batch)

    assert output["predicted_mapping"] == [[10, 20], [11, 21]]
    assert output["J"] == 2.0
    assert output["diagnostics"]["continuation_output_pool_size"] == 2
    assert output["diagnostics"]["continuation_candidate_coverage_complete"] is True
    assert output["diagnostics"]["continuation_eliminated_mappings"] == []
    assert output["diagnostics"]["continuations_converged_infeasible"] == 1
    assert output["diagnostics"]["continuations_eliminated_infeasible"] == 0
    assert output["diagnostics"]["candidates"][0]["adaptive_continuation_status"] == "infeasible_replay_fallback"
    assert output["diagnostics"]["continuation_traces"][0]["baseline_retained"] is True
    assert result == original


def test_fallback_does_not_clear_a_continuation_timeout():
    row = _row((0, 1), 2.0)
    baseline = {"input_hash": "same", "diagnostics": {"candidates": [row]}}
    result = {
        "input_hash": "same",
        "state": "candidate_only",
        "reason_codes": ["CONTINUATION_BUDGET_EXHAUSTED"],
        "predicted_mapping": [],
        "J": None,
        "q": None,
        "pose": None,
        "top2_gap": None,
        "diagnostics": {
            "continuation_traces": [{
                "mapping_columns": [0, 1],
                "outcome": "converged_infeasible",
                "mapping_eliminated": True,
                "initial": {"J": 2.0, "q": 1.0, "nfev": 10,
                            "local_stop_success": True, "depth_positive": True},
            }],
            "continuation_candidate_pool_size": 1,
            "continuation_candidate_coverage_complete": True,
            "continuation_eliminated_mappings": [[0, 1]],
            "continuations_eliminated_infeasible": 1,
            "continuations_converged_infeasible": 1,
            "continuation_fallback_mappings": [],
            "candidates": [],
            "feasible_mappings": 0,
        },
    }

    output = fallback.retain_infeasible_replay_baselines(
        result, baseline, SimpleNamespace(ids_a=(10, 11), ids_b=(20, 21))
    )

    assert output["state"] == "candidate_only"
    assert "CONTINUATION_BUDGET_EXHAUSTED" in output["reason_codes"]
    assert output["predicted_mapping"] == [[10, 20], [11, 21]]


def test_fallback_rejects_a_baseline_without_a_positive_depth_witness():
    row = _row((0, 1), 2.0)
    row["depth"] = {"positive_depth": False, "depth_min": -0.1}
    baseline = {"input_hash": "same", "diagnostics": {"candidates": [row]}}
    result = {
        "input_hash": "same",
        "diagnostics": {
            "continuation_traces": [{
                "mapping_columns": [0, 1], "outcome": "converged_infeasible",
                "mapping_eliminated": True,
                "initial": {"J": 2.0, "q": 1.0, "nfev": 10,
                            "local_stop_success": True, "depth_positive": True},
            }],
            "continuation_candidate_pool_size": 1,
            "continuation_candidate_coverage_complete": True,
            "continuation_eliminated_mappings": [[0, 1]],
            "continuations_eliminated_infeasible": 1,
            "continuations_converged_infeasible": 1,
            "continuation_fallback_mappings": [],
            "candidates": [],
        },
    }

    with pytest.raises(ValueError, match="positive-depth witness"):
        fallback.retain_infeasible_replay_baselines(
            result, baseline, SimpleNamespace(ids_a=(10, 11), ids_b=(20, 21))
        )
