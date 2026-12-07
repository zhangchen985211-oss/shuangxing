from types import SimpleNamespace

import v4_adaptive_trial_worker as worker
import numpy as np


def test_adaptive_arm_inherits_affine_ua_contract_and_records_continuation():
    cfg = worker.job_config(worker.ARM)

    assert cfg["role"] == "dev_only"
    assert cfg["release_authorized"] is False
    assert cfg["arm"] == worker.ARM
    assert cfg["solver"]["method"] == worker.METHOD
    assert cfg["solver"]["baseline_method"] == worker.affine.METHOD
    assert cfg["solver"]["affine_selection"] == worker.affine.RULE
    assert cfg["solver"]["local_budget_schedule"] == [80, 200, 600]
    assert cfg["solver"]["baseline_budget_s"] == 43.
    assert cfg["solver"]["continuation_enabled"] is True
    assert cfg["solver"]["start_provenance"] == "explicit_original_local_start_pose_v1"


def test_ua_control_arm_uses_the_same_baseline_budget_without_continuation():
    cfg = worker.job_config("UA")
    assert cfg["arm"] == "UA"
    assert cfg["solver"]["method"] == worker.affine.METHOD
    assert cfg["solver"]["baseline_budget_s"] == 43.
    assert cfg["solver"]["continuation_enabled"] is False


def test_adaptive_solver_wraps_the_completed_affine_baseline(monkeypatch):
    batch = SimpleNamespace(input_hash="input-hash")
    tracking, camera, deadline = object(), object(), 123.0
    baseline = {"method": worker.affine.METHOD, "diagnostics": {}}
    seen = {}
    monkeypatch.setattr(worker.time, "monotonic", lambda: 100.)

    monkeypatch.setattr(worker.affine, "solve_affine",
                        lambda *args: baseline if args == (batch, tracking, camera, deadline) else None)

    def continue_result(actual_baseline, actual_batch, **kwargs):
        seen.update(baseline=actual_baseline, batch=actual_batch, kwargs=kwargs)
        return {"method": "internal", "diagnostics": {}}

    monkeypatch.setattr(worker.adaptive, "continue_result", continue_result)
    result, sidecar = worker.solve_adaptive(batch, tracking, camera, deadline)

    assert sidecar is None
    assert seen["baseline"] is baseline
    assert seen["batch"] is batch
    assert seen["kwargs"] == {
        "deadline": deadline,
        "run_start": 100.,
        "seed_input_hash": "input-hash",
    }
    assert result["method"] == worker.METHOD
    assert result["diagnostics"]["adaptive_method"] == worker.adaptive.METHOD
    assert result["diagnostics"]["baseline_deadline_offset_s"] == 23.


def test_adaptive_solver_reserves_the_continuation_window(monkeypatch):
    batch = SimpleNamespace(input_hash="input-hash")
    calls = {}
    monkeypatch.setattr(worker.time, "monotonic", lambda: 100.)
    def baseline(*args):
        calls["deadline"] = args[-1]
        return {"diagnostics": {}}

    monkeypatch.setattr(worker.affine, "solve_affine", baseline)
    monkeypatch.setattr(worker.adaptive, "continue_result",
                        lambda *args, **kwargs: {"method": "internal", "diagnostics": {}})

    result, _ = worker.solve_adaptive(batch, object(), object(), 200.)
    assert calls["deadline"] == 143.
    assert result["diagnostics"]["baseline_deadline_offset_s"] == 43.


def test_baseline_worker_records_the_exact_pose_for_replay(monkeypatch):
    rotation = np.diag([-1., -1., 1.])
    translation = np.array([0., 0., 1.])

    def solve_affine(*args):
        row = worker.g0._pose_row(rotation, translation, SimpleNamespace(J=1., q=1.),
                                  {"positive_depth": True, "depth_min": 1.}, "linear")
        return {"diagnostics": {"candidate": row}}

    monkeypatch.setattr(worker.affine, "solve_affine", solve_affine)
    result, sidecar = worker.solve_baseline(object(), object(), object(), 100.)

    assert sidecar is None
    assert result["diagnostics"]["candidate"]["continuation_start_pose"] == {
        "R": rotation.tolist(), "t": translation.tolist(),
    }
