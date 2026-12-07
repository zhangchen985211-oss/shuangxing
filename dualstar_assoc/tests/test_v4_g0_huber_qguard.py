import time

import numpy as np
import pytest

from dualstar.baselines import g0_v4_huber as huber
from dualstar.baselines import g0_v4_huber_qguard as qguard
from dualstar.baselines import g0_v4_uniform_refit as l2_solver
from test_v4_candidate import admit, raw_view


def _batch():
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    return batch


def _paired_prediction(batch, *, q=8.0):
    mapping = list(range(len(batch.ids_a)))
    pose = {"R": np.eye(3).tolist(), "t": [1.0, 0.0, 0.0]}
    candidate = {"mapping_columns": mapping, "pose": pose, "J": 10.0, "q": q}
    return {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": l2_solver.METHOD,
        "state": "candidate_only",
        "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
        "pose": pose,
        "diagnostics": {"candidates": [candidate]},
    }, mapping, pose


def _robust_result(batch, mapping, pose, *, q=12.0, timed_out=False):
    candidate = {
        "mapping_columns": mapping,
        "pose": pose,
        "J": 30.0,
        "q": q,
        "robust_J": 1.0,
        "feasible": True,
        "source": "initial_huber",
    }
    return {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": huber.METHOD,
        "state": "undetermined" if timed_out else "candidate_only",
        "reason_codes": ["SOLVER_TIMEOUT"] if timed_out else [],
        "diagnostics": {
            "timed_out": timed_out,
            "ranked_beam": [] if timed_out else [{"mapping_columns": mapping, "rank_huber_J": 1.0}],
            "candidates": [] if timed_out else [candidate],
        },
    }


def test_qguard_preserves_q_eligible_l2_seed_when_huber_fit_crosses_gate(monkeypatch):
    batch = _batch()
    baseline, mapping, pose = _paired_prediction(batch, q=9.0)
    robust = _robust_result(batch, mapping, pose, q=12.0)
    monkeypatch.setattr(qguard.huber, "solve", lambda *_args, **_kwargs: robust)
    monkeypatch.setattr(qguard.huber, "_row", lambda *_args, **_kwargs: {
        "pose": pose, "J": 10.0, "q": 9.0, "robust_J": 5.0, "feasible": True,
        "source": "paired_l2_candidate", "depth": {}, "nfev": 0,
        "local_stop_success": True,
    })
    monkeypatch.setattr(qguard.huber, "_refine", lambda *_args, **_kwargs: {
        "pose": pose, "J": 30.0, "q": 12.0, "robust_J": 1.0, "feasible": True,
        "source": "refined:paired_l2_candidate", "depth": {}, "nfev": 4,
        "local_stop_success": True,
    })

    result = qguard.solve(batch, baseline, deadline=time.monotonic() + 10.0)
    assert result["state"] == "candidate_only"
    assert result["q_gate"] == {
        "applied": True, "accepted": True, "q": 9.0, "q_max": 10.0,
        "reason": "Q_WITHIN_LIMIT",
    }
    assert result["q"] == 9.0
    assert result["robust_J"] == 5.0
    assert result["diagnostics"]["q_feasible_mappings"] == 1


def test_qguard_rejects_partial_results_on_timeout(monkeypatch):
    batch = _batch()
    baseline, mapping, pose = _paired_prediction(batch, q=9.0)
    timed_out = _robust_result(batch, mapping, pose, timed_out=True)
    monkeypatch.setattr(qguard.huber, "solve", lambda *_args, **_kwargs: timed_out)

    result = qguard.solve(batch, baseline, deadline=time.monotonic() + 10.0)
    assert result["state"] == "undetermined"
    assert result["reason_codes"] == ["SOLVER_TIMEOUT", "NO_Q_FEASIBLE_CANDIDATE"]
    assert result["predicted_mapping"] == []
    assert result["diagnostics"]["candidates"] == []


def test_qguard_requires_same_scene_and_input_hash():
    batch = _batch()
    baseline, _, _ = _paired_prediction(batch)
    baseline["input_hash"] = "0" * 64
    with pytest.raises(ValueError, match="exact candidate batch"):
        qguard.solve(batch, baseline, deadline=time.monotonic() + 10.0)
