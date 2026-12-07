from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from dualstar.examples import create_artificial_example


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_tca_supervised", ROOT / "scripts/run_tca_supervised.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def _input(tmp_path):
    create_artificial_example(tmp_path / "example")
    return tmp_path / "example/public/solver_input/artificial_permuted.jsonl"


def test_resource_terminal_is_reused_without_extra_budget_and_tampering_rejected(tmp_path):
    path = _input(tmp_path)
    output = tmp_path / "run"
    limits = dict(wall_time_s=3., verify_reserve_s=1., max_rss_mib=1., isolated=False)
    result = runner.run_supervised(path, output, **limits)
    assert result["state"] == "undetermined" and result["reason"] == "MEMORY_LIMIT"
    terminal = (output / "terminal.json").read_bytes()
    receipt = (output / "receipt.json").read_bytes()
    assert runner.run_supervised(path, output, resume=True, **limits) == result
    assert (output / "terminal.json").read_bytes() == terminal
    assert (output / "receipt.json").read_bytes() == receipt
    with pytest.raises(ValueError, match="Resume rejected"):
        runner.run_supervised(path, output, resume=True, **{**limits, "wall_time_s": 4.})
    (output / "search_monitor/stdout.log").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.run_supervised(path, output, resume=True, **limits)


@pytest.mark.parametrize("state,reason,mapping", [
    ("confirmed_match", "MEMORY_LIMIT", []),
    ("candidate_match", "QUALITY_THRESHOLDS_UNFROZEN", [[1, 2]]),
    ("undetermined", "MEMORY_LIMIT", [[1, 2]]),
])
def test_resume_rejects_consistent_hashes_with_invalid_terminal_state(tmp_path, state, reason, mapping):
    path, output = _input(tmp_path), tmp_path / "run"
    limits = dict(wall_time_s=3., verify_reserve_s=1., max_rss_mib=1., isolated=False)
    result = runner.run_supervised(path, output, **limits)
    terminal_path = output / "terminal.json"
    terminal = runner.read_json(terminal_path)
    terminal.update(state=state, reason=reason, predicted_mapping=mapping)
    runner.write_json(terminal_path, terminal)
    runner.write_json(output / "receipt.json", {**result, "state": state, "reason": reason,
                                               "terminal_sha256": runner.sha256_file(terminal_path)})
    with pytest.raises(ValueError, match="Resume rejected"):
        runner.run_supervised(path, output, resume=True, **limits)


@pytest.mark.parametrize("kwargs", [
    {"wall_time_s": True}, {"wall_time_s": float("inf")}, {"wall_time_s": -1},
    {"verify_reserve_s": float("nan")}, {"verify_reserve_s": 60},
    {"max_nodes": True}, {"max_nodes": 23}, {"max_rss_mib": False}, {"max_rss_mib": 1.5},
])
def test_invalid_settings_rejected_without_output(tmp_path, kwargs):
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        runner.run_supervised(tmp_path / "missing.jsonl", output, **kwargs)
    assert not output.exists()


def test_missing_isolation_program_never_falls_back_to_full_workspace(tmp_path, monkeypatch):
    path = _input(tmp_path)
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    result = runner.run_supervised(path, tmp_path / "run", wall_time_s=3., verify_reserve_s=1.)
    terminal = json.loads((tmp_path / "run/terminal.json").read_text())
    assert result["state"] == "undetermined" and result["reason"] == "PIPELINE_ERROR"
    assert "bwrap unavailable" in terminal["phases"]["error"]["message"]
    assert not (tmp_path / "run/search/summary.json").exists()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="requires bwrap")
def test_isolated_artificial_search_replay_and_complete_terminal_receipt(tmp_path):
    path = _input(tmp_path)
    output = tmp_path / "run"
    settings = dict(wall_time_s=20., verify_reserve_s=8., max_nodes=64, min_halfwidth=2.**-8)
    registration = tmp_path / "registration.json"
    runner.prepare_registration(path, output, registration, **settings)
    receipt = runner.run_supervised(path, output, registration_path=registration, **settings)
    terminal = json.loads((output / "terminal.json").read_text())
    assert receipt["budget_met"] and receipt["state"] == "candidate_match", terminal
    assert terminal["verification"]["status"] == "passed"
    assert terminal["verification"]["positive_depth_proved"]
    assert terminal["verification"]["quality_gate_status"] == "QUALITY_THRESHOLDS_UNFROZEN"
    assert terminal["verification"]["minimum_competition_lower_integer"] == 0
    assert terminal["registration_sha256"] == runner.sha256_file(registration)
    checkpoint = runner.read_json(output / "search/checkpoint.json")
    assert checkpoint["semantic"]["config"]["min_halfwidth"] == 2.**-8
    assert receipt["elapsed_through_terminal_s"] >= terminal["elapsed_before_terminal_s"]
    for phase in ("search", "verify"):
        monitor = terminal["phases"][phase]
        assert monitor["reason"] == "success" and monitor["cleanup"]["complete"]
        assert monitor["sampled_peak_rss_mib"] > 0
        worker_dir = output / ("search" if phase == "search" else "verification")
        isolation = json.loads((worker_dir / "isolation.json").read_text())
        assert isolation["original_project_visible"] is False and isolation["isolated"]
    assert not any(receipt[key] for key in runner.FLAGS)
    assert runner.run_supervised(path, output, registration_path=registration, resume=True, **settings) == receipt
    runner.write_json(output / "receipt.json", {**receipt, "state": "confirmed_match"})
    with pytest.raises(ValueError, match="Resume rejected"):
        runner.run_supervised(path, output, registration_path=registration, resume=True, **settings)


def test_registration_budget_or_source_mismatch_rejected_before_output(tmp_path):
    path = _input(tmp_path)
    output, registration = tmp_path / "run", tmp_path / "registration.json"
    settings = dict(wall_time_s=3., verify_reserve_s=1., max_rss_mib=1., isolated=False)
    frozen = runner.prepare_registration(path, output, registration, max_nodes=128, **settings)
    with pytest.raises(ValueError, match="Registration differs"):
        runner.run_supervised(path, output, registration_path=registration, max_nodes=64, **settings)
    with pytest.raises(ValueError, match="Registration differs"):
        runner.run_supervised(path, output, registration_path=registration, max_nodes=128,
                              min_halfwidth=2.**-8, **settings)
    runner.write_json(registration, {**frozen, "source_hash": "0" * 64})
    with pytest.raises(ValueError, match="Registration differs"):
        runner.run_supervised(path, output, registration_path=registration, max_nodes=128, **settings)
    assert not output.exists()


@pytest.mark.parametrize("stop,rss,reason", [
    ("memory_limit", 30., "MEMORY_LIMIT"),
    ("node_limit", 2049., "MEMORY_LIMIT"),
    ("time_limit", 30., "TIMEOUT"),
])
def test_search_resource_stop_overrides_outer_worker_success(tmp_path, monkeypatch, stop, rss, reason):
    path, output = _input(tmp_path), tmp_path / "run"
    calls = []
    def finished_search(argv, destination, **kwargs):
        calls.append(destination.name)
        runner.write_json(output / "search/summary.json", {
            "stop_reason": stop, "peak_rss_mib": rss, "incumbent": {"attempt_id": 0}})
        return {"reason": "success", "wall_limit_exceeded_after_terminal": False,
                "worker_output_eligible_for_validation": True}
    monkeypatch.setattr(runner, "supervise", finished_search)
    result = runner.run_supervised(path, output, isolated=False)
    assert calls == ["search_monitor"]
    assert result["state"] == "undetermined" and result["reason"] == reason
    assert not runner.read_json(output / "terminal.json")["predicted_mapping"]


@pytest.mark.parametrize("change", ["search_isolation", "verify_isolation", "visible_root", "depth_type", "depth_conflict"])
def test_malformed_worker_receipts_prevent_candidate_publication(tmp_path, monkeypatch, change):
    path, output = _input(tmp_path), tmp_path / "run"
    input_sha = runner.sha256_file(path)
    ids, mapping = [[7, 1033]], [0]
    flags = runner.FLAGS
    calls = []
    monkeypatch.setattr(runner, "_command", lambda phase, *args, **kwargs: [phase])
    def worker_result(argv, destination, **kwargs):
        phase = argv[0]
        calls.append(phase)
        directory = output / ("search" if phase == "search" else "verification")
        runner.write_json(directory / "isolation.json", {"public_input_sha256": input_sha,
                          "isolated": True, "original_project_visible": phase == "verify" and change == "visible_root", **flags})
        if (phase == "search" and change == "search_isolation") or (phase == "verify" and change == "verify_isolation"):
            (directory / "isolation.json").unlink()
        if phase == "search":
            runner.write_json(directory / "summary.json", {"stop_reason": "node_limit", "peak_rss_mib": 20.,
                "predicted_mapping": ids, "incumbent": {"mapping_columns": mapping}})
            runner.write_json(directory / "checkpoint.json", {"state": {"archives": []}})
            (directory / "cells.jsonl").write_text("{}\n")
            runner.write_json(directory / "candidates.json", [])
        else:
            candidate = {"status": "passed", "input_sha256": input_sha, "mapping_ids": ids, "mapping_columns": mapping,
                         "positive_depth_proved": change != "depth_conflict", "feasible_upper_bound_proved": True, **flags}
            runner.write_json(directory / "quality.json", {"input_sha256": input_sha, "mapping_ids": ids,
                "candidate_replay": candidate, "quality_policy": {"status": "QUALITY_THRESHOLDS_UNFROZEN", "passed": False}, **flags})
            (directory / "frontier.jsonl").write_text("{}\n")
            runner.write_json(directory / "verification.json", {"status": "passed", "input_sha256": input_sha,
                "search_artifact_sha256": runner._artifacts(output / "search"),
                "positive_depth_proved": "false" if change == "depth_type" else True,
                "quality_gate_status": "QUALITY_THRESHOLDS_UNFROZEN",
                "quality_sha256": runner.sha256_file(directory / "quality.json"),
                "frontier_ledger_sha256": runner.sha256_file(directory / "frontier.jsonl"), **flags})
        return {"reason": "success", "wall_limit_exceeded_after_terminal": False,
                "worker_output_eligible_for_validation": True}
    monkeypatch.setattr(runner, "supervise", worker_result)
    result = runner.run_supervised(path, output)
    assert calls == (["search"] if change == "search_isolation" else ["search", "verify"])
    assert result["state"] == "undetermined" and result["reason"] == "PIPELINE_ERROR"
    assert not runner.read_json(output / "terminal.json")["predicted_mapping"]


def test_terminal_publication_overrun_is_downgraded_in_post_io_receipt(tmp_path, monkeypatch):
    path = _input(tmp_path)
    output = tmp_path / "run"
    original = runner.write_json
    clock = [100.]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    def write(target, value):
        original(target, value)
        if Path(target).name == "terminal.json":
            clock[0] += 4.
    monkeypatch.setattr(runner, "write_json", write)
    # Resource rejection makes the worker phase finish immediately; advancing
    # only publication time tests accounting independently of machine speed.
    receipt = runner.run_supervised(path, output, wall_time_s=3., verify_reserve_s=1., max_rss_mib=1., isolated=False)
    assert receipt["elapsed_through_terminal_s"] == 4.
    assert receipt["reason"] == "TIMEOUT" and not receipt["budget_met"]
