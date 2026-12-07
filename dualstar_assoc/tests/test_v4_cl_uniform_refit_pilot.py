"""Regress uniform fitting, resource-compatible jobs, and task recovery."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dualstar.baselines import g0_v4_uniform_refit as uniform
import run_v4_cl_uniform_refit_20261124 as runner
import run_v4_cl_uniform_refit_scoring_20261124 as scorer
from v4_candidate_artifacts import digest, load, write


def _fit(mapping, cost):
    return {"mapping_columns": mapping, "J": cost, "q": cost,
            "pose": {"R": np.eye(3).tolist(), "t": [1., 0., 0.]}}


def _baseline():
    fits = [_fit([0, 1], 3.), _fit([1, 0], 5.)]
    return {"scene_id": "artificial", "input_hash": "abc", "J": 3., "q": 3.,
            "pose": fits[0]["pose"], "method": "baseline", "objective_version": "objective_v2",
            "confirmation_policy": "candidate_only", "state": "candidate_only", "reason_codes": [],
            "predicted_mapping": [[10, 20], [11, 21]], "top2_gap": 2., "elapsed_s": 0.,
            "diagnostics": {"timed_out": False, "last_phase": "complete", "refinement_errors": 0,
                            "candidates": fits, "ranked_beam": [
                                {"mapping_columns": [0, 1], "rank_J": 1.},
                                {"mapping_columns": [1, 0], "rank_J": 2.}]}}


def test_uniform_centers_have_22_local_starts_and_normalized_poses():
    starts = list(uniform._offset_starts(_fit([0, 1], 1.), "own"))
    assert len(starts) == 11
    for _, rotation, translation in starts:
        assert np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-14)
        assert np.linalg.norm(translation) == pytest.approx(1.)
    assert uniform.STARTS_PER_MAPPING == 22


def test_expand_gives_each_mapping_equal_budget_and_preserves_baseline(monkeypatch):
    baseline = _baseline()
    calls = []
    batch = SimpleNamespace(observations=lambda mapping: mapping)
    monkeypatch.setattr(uniform.g0, "_check", lambda stop: None)
    monkeypatch.setattr(uniform.g0, "_evaluate", lambda *args: (SimpleNamespace(J=100., q=100.), False, {}))

    def refine(rotation, translation, observations, source, stop):
        calls.append(observations)
        return None

    monkeypatch.setattr(uniform.g0, "_refine", refine)
    summary = {"per_mapping": []}
    fits = uniform._expand(batch, baseline["diagnostics"]["ranked_beam"],
                           baseline["diagnostics"]["candidates"], 1., summary)
    assert [row["J"] for row in fits] == [3., 5.]
    assert len(calls) == 44
    assert [row["starts"] for row in summary["per_mapping"]] == [22, 22]
    assert [row["errors"] for row in summary["per_mapping"]] == [0, 0]


def test_deadline_discards_partial_refit_winner(monkeypatch):
    baseline = _baseline()
    saved = deepcopy(baseline)
    monkeypatch.setattr(uniform.rank, "solve", lambda *args, **kwargs: baseline)

    def timeout(batch, beam, original, stop, summary):
        summary["per_mapping"].append({"mapping_columns": [0, 1], "starts": 1, "errors": 0})
        raise uniform.g0.DeadlineExceeded

    monkeypatch.setattr(uniform, "_expand", timeout)
    result = uniform.solve(SimpleNamespace(ids_a=(10, 11), ids_b=(20, 21)))
    assert result["state"] == "undetermined"
    assert result["predicted_mapping"] == [] and result["pose"] is None and result["J"] is None
    assert result["diagnostics"]["timed_out"] is True
    assert result["diagnostics"]["uniform_refit"]["extra_refinement_attempts"] == 1
    assert baseline == saved


def test_baseline_timeout_and_no_pose_do_not_start_additional_fitting(monkeypatch):
    batch = SimpleNamespace(ids_a=(10, 11), ids_b=(20, 21))
    baseline = _baseline()
    baseline["diagnostics"]["timed_out"] = True
    monkeypatch.setattr(uniform.rank, "solve", lambda *args, **kwargs: baseline)
    monkeypatch.setattr(uniform, "_expand", lambda *args: pytest.fail("Unexpected additional fitting"))
    result = uniform.solve(batch)
    assert result["diagnostics"]["uniform_refit"]["state"] == "baseline_timeout"
    baseline["diagnostics"].update(timed_out=False, candidates=[])
    result = uniform.solve(batch)
    assert result["diagnostics"]["uniform_refit"]["state"] == "no_baseline_pose"
    assert not result["diagnostics"]["timed_out"]
    assert result["state"] == "undetermined"


def test_uniform_complete_result_uses_best_mapping_and_deterministic_tie_break(monkeypatch):
    baseline = _baseline()
    monkeypatch.setattr(uniform.rank, "solve", lambda *args, **kwargs: baseline)
    monkeypatch.setattr(uniform, "_expand", lambda *args: [_fit([1, 0], 1.), _fit([0, 1], 3.)])
    result = uniform.solve(SimpleNamespace(ids_a=(10, 11), ids_b=(20, 21)))
    assert result["predicted_mapping"] == [[10, 21], [11, 20]]
    assert result["J"] == 1. and result["top2_gap"] == 2.
    assert result["diagnostics"]["uniform_refit"]["state"] == "complete"


def test_executor_context_restores_globals_after_error(tmp_path):
    original = {name: getattr(runner.executor, name) for name in ("RUN", "APP", "WORKER", "DATA", "PUBLIC")}
    with pytest.raises(RuntimeError):
        with runner._executor_configuration(tmp_path, ("test.py",)):
            assert runner.executor.PUBLIC == runner.source_runner.PUBLIC
            assert runner.executor.RUN == tmp_path
            raise RuntimeError("test")
    assert original == {name: getattr(runner.executor, name) for name in original}


def test_candidate_job_keeps_frozen_c_frontend_and_resource_limits():
    jobs = runner._pilot_jobs()
    assert {key: value for key, value in jobs["C"].items() if key not in ("arm", "solver")} == {
        key: value for key, value in jobs["U"].items() if key not in ("arm", "solver")}
    assert jobs["U"]["solver"]["partial_refit_policy"] == "no_candidate_on_deadline_no_fallback"
    assert jobs["U"]["outer_budget_s"] == 60. and jobs["U"]["address_space_bytes"] == 2**31


def _terminal_fixture(run, arm, sid):
    folder = run / arm / sid
    (folder / "payload").mkdir(parents=True)
    write(folder / "payload/result.json", {"prediction": None})
    write(folder / "verified_commit.json", {"result_sha256": digest(folder / "payload/result.json"),
                                            "disposition": "refused", "wall_s": 0.1})
    write(folder / "terminal.json", {"opaque_id": sid, "arm": arm, "status": "refused",
                                     "verified_commit_wall_s": 0.11,
                                     "payload_sha256": {"result.json": digest(folder / "payload/result.json")}})


def test_recovery_reuses_valid_checkpoint_and_rejects_changed_task(tmp_path, monkeypatch):
    (tmp_path / "checkpoints").mkdir()
    _terminal_fixture(tmp_path, "C", "S0001")
    monkeypatch.setattr(runner, "_run_scene", lambda *args: pytest.fail("Completed task reran"))
    row = runner._recoverable_task(tmp_path, {}, {}, 1, "C", "S0001")
    assert row == load(tmp_path / "checkpoints/001.json")
    assert runner._recoverable_task(tmp_path, {}, {}, 1, "C", "S0001") == row
    (tmp_path / "C/S0001/worker.log").write_text("changed")
    with pytest.raises(ValueError, match="Committed task changed"):
        runner._recoverable_task(tmp_path, {}, {}, 1, "C", "S0001")


def test_recovery_preserves_interrupted_task_before_retry(tmp_path, monkeypatch):
    (tmp_path / "checkpoints").mkdir()
    folder = tmp_path / "U/S0001"
    (folder / "payload").mkdir(parents=True)
    (folder / "payload/result.pending").write_text("partial")
    monkeypatch.setattr(runner, "_run_scene", lambda arm, sid, *args: _terminal_fixture(tmp_path, arm, sid))
    row = runner._recoverable_task(tmp_path, {}, {}, 1, "U", "S0001")
    assert row["terminal"] == "refused"
    assert next((tmp_path / "interrupted").rglob("result.pending")).read_text() == "partial"


def test_atomic_json_publication_keeps_matching_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.json"
    runner._save_atomic(path, {"complete": True})
    assert load(path) == {"complete": True} and not path.with_suffix(".json.pending").exists()


def test_atomic_json_publication_recovers_matching_pending_file(tmp_path):
    path = tmp_path / "checkpoint.json"
    pending = path.with_suffix(".json.pending")
    write(pending, {"complete": True})
    runner._save_atomic(path, {"complete": True})
    assert load(path) == {"complete": True} and not pending.exists()


def test_recovery_preserves_partial_checkpoint_without_rerunning_finished_worker(tmp_path, monkeypatch):
    (tmp_path / "checkpoints").mkdir()
    _terminal_fixture(tmp_path, "C", "S0001")
    pending = tmp_path / "checkpoints/001.json.pending"
    pending.write_text('{"ordinal":')
    monkeypatch.setattr(runner, "_run_scene", lambda *args: pytest.fail("Finished worker reran"))

    row = runner._recoverable_task(tmp_path, {}, {}, 1, "C", "S0001")

    assert row == load(tmp_path / "checkpoints/001.json")
    assert next((tmp_path / "checkpoints/interrupted").iterdir()).read_text() == '{"ordinal":'


def test_execution_order_recovers_and_preserves_interrupted_prefix(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"ordinal": 1, "arm": "C", "opaque_id": "S0001"},
            {"ordinal": 2, "arm": "U", "opaque_id": "S0001"}]
    order = run / runner.ORDER
    complete = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                       for row in rows).encode()
    order.write_bytes(complete[:17])

    runner._publish_order(run, rows)

    assert order.read_bytes() == complete
    assert next((run / "interrupted").iterdir()).read_bytes() == complete[:17]


def test_receipt_invalid_terminal_is_preserved_and_reclassified(tmp_path, monkeypatch):
    def invalid_receipt(arm, sid, run, manifest, registration):
        folder = run / arm / sid
        (folder / "payload").mkdir(parents=True)
        write(folder / "terminal.json", {"opaque_id": sid, "arm": arm, "status": "receipt_invalid",
                                          "error": "bad replay", "payload_sha256": {}})
        raise ValueError("worker receipt rejected")

    monkeypatch.setattr(runner.executor, "_run_scene", invalid_receipt)
    terminal = runner._run_scene("U", "S0001", {}, {}, tmp_path)

    assert terminal["status"] == "worker_error"
    assert terminal["reported_status"] == "receipt_invalid"
    assert load(tmp_path / "U/S0001/terminal.receipt_invalid.json")["status"] == "receipt_invalid"
    assert runner._terminal(tmp_path / "U/S0001", "U", "S0001")["status"] == "worker_error"


def test_registration_specs_are_valid_without_data_in_clean_copy(monkeypatch):
    monkeypatch.setattr(runner, "_source_registration", lambda: pytest.fail("Unexpected data read"))
    assert runner.worker.job_config("U")["arm"] == "U"
    assert len(runner._source_hashes()) >= len(runner.APP)


def test_refit_receipt_rejects_partial_candidate():
    original = _baseline()
    result = deepcopy(original)
    result["diagnostics"]["uniform_refit"] = {
        "state": "deadline_exceeded", "baseline_candidates": original["diagnostics"]["candidates"]}
    with pytest.raises(ValueError, match="Partial uniform refit"):
        runner._uniform_receipt(result, original, "U")


def test_row_metadata_handles_candidate_and_missing_result(monkeypatch):
    monkeypatch.setattr(scorer, "score_from_frozen", lambda reference, terminal, result: {"scene_exact": False})
    terminal = {"status": "worker_error", "process_wall_s": 0.3, "verified_commit_wall_s": None}
    row = scorer._row("S0001", terminal, None, {"n": 6, "baseline_km": 0.3, "score": {}})
    assert row["diagnostics"]["uniform_refit"] is None and row["uniform_refit_s"] is None
