"""Candidate-audit artifacts remain truthful on success, interruption and failure."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from dualstar.examples import create_artificial_example
from dualstar.utils import read_json, sha256_file


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_tca_candidates.py"
spec = importlib.util.spec_from_file_location("audit_tca_candidates", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def _arguments(tmp_path, *, coverage_seconds="10"):
    example = create_artificial_example(tmp_path / "input")
    output = tmp_path / "audit"
    return [
        "--public-root", example["public_root"], "--tasks", example["tasks"],
        "--artificial", "--output", str(output), "--max-nodes", "24",
        "--coverage-seconds", coverage_seconds, "--candidate-seconds", "10",
        "--max-candidate-mappings", "1", "--five-point-subsets", "0", "--max-nfev", "2",
    ], example, output


def test_artificial_audit_serializes_real_fit_diagnostics_and_completes(tmp_path):
    arguments, _, output = _arguments(tmp_path)
    audit.main(arguments)
    meta = read_json(output / "run_meta.json")
    report = read_json(output / "audit.json")
    scene = report["results"][0]
    assert meta["status"] == report["status"] == "completed"
    assert meta["audit_sha256"] == sha256_file(output / "audit.json")
    assert scene["candidate_fit_count"] == 1
    assert scene["candidate_fits"][0]["fit_diagnostics"]["fit_attempts"]
    assert read_json(output / scene["scene_id"] / "candidate_audit_progress.json")["state"] == "completed"
    assert not report["truth_read"] and not report["confirmed_match"]
    assert report["pruned_count"] == report["proven_count"] == 0
    assert not report["interval_certified"]


def test_no_evaluated_frontier_never_reports_a_verified_competition(tmp_path):
    arguments, _, output = _arguments(tmp_path, coverage_seconds="1e-9")
    audit.main(arguments)
    report = read_json(output / "audit.json")
    scene = report["results"][0]
    assert scene["coverage"]["unevaluated_nodes"] == 24
    assert scene["candidate_fit_count"] == scene["competition_checked_cells"] == 0
    assert not scene["competition_frontier_complete"]
    assert scene["minimum_competing_lower_numerical_only"] is None
    assert report["competition_assignment_dp_verified"] is None


def test_audit_exception_persists_failed_status_before_propagating(tmp_path, monkeypatch):
    arguments, _, output = _arguments(tmp_path)

    def fail_scene(*args, **kwargs):
        raise AssertionError("independent replay mismatch")

    monkeypatch.setattr(audit, "_audit_scene", fail_scene)
    with pytest.raises(AssertionError, match="independent replay mismatch"):
        audit.main(arguments)
    meta = read_json(output / "run_meta.json")
    failure = read_json(output / "audit_failure.json")
    assert meta["status"] == failure["status"] == "failed"
    assert failure["failed_scene"] == "artificial_permuted"
    assert failure["completed_scene_ids"] == []
    assert meta["failure_sha256"] == sha256_file(output / "audit_failure.json")
    assert not (output / "audit.json").exists()


def test_scene_rejects_input_changed_between_initial_hash_and_parse(tmp_path, monkeypatch):
    _, example, output = _arguments(tmp_path)
    original_reader = audit.read_scene

    def changed_reader(*args, **kwargs):
        return replace(original_reader(*args, **kwargs), input_hash="changed-during-read")

    monkeypatch.setattr(audit, "read_scene", changed_reader)
    arguments = SimpleNamespace(
        public_root=example["public_root"], output=str(output), normalization_tolerance=1e-8,
    )
    with pytest.raises(ValueError, match="changed while parsing"):
        audit._audit_scene("artificial_permuted", args=arguments, task_sha256="task-hash")
    assert not output.exists()
