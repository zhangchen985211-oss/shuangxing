"""The local interval audit binds frozen evidence and rejects altered inputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from dualstar.examples import create_artificial_example
from dualstar.utils import canonical_hash, read_json, sha256_file, write_json


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_tca_exact_bounds.py"
spec = importlib.util.spec_from_file_location("audit_tca_exact_bounds", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def _frozen_case(tmp_path, monkeypatch):
    create_artificial_example(tmp_path / "input")
    public = tmp_path / "input/public/solver_input/artificial_permuted.jsonl"
    input_hash = sha256_file(public)
    route = tmp_path / "route"
    scene = route / "artificial/artificial_permuted"
    scene.mkdir(parents=True)
    incumbent = {"mapping_columns": list(range(5)), "upper_J": 0., "attempt_id": 0}
    cell = {"cell_id": "test-cell", "status": "active", "incumbent_version": 1,
            "competition_incumbent_version": 1, "lower_comp_integer": 1,
            "competing_mapping": [1, 0, 2, 3, 4],
            "rotation_chart": 0, "translation_axis": 0, "translation_sign": 1,
            "lower": [.25, -.5, .75, -.125, .375],
            "upper": [.25, -.5, .75, -.125, .375]}
    (scene / "cells.jsonl").write_text(__import__("json").dumps(cell) + "\n")
    write_json(scene / "candidates.json", [])
    write_json(scene / "summary.json", {"incumbent_version": 1, "incumbent": incumbent,
                                        "input_hash": input_hash, "node_count": 1})
    source_files = {"test-only-source": "frozen-test-hash"}
    source_hash = canonical_hash(source_files)
    state = {"incumbent": incumbent, "nodes": {cell["cell_id"]: cell},
             "published_artifacts": {name: sha256_file(scene / name) for name in
                                     ("summary.json", "cells.jsonl", "candidates.json")}}
    semantic = {"input_hash": input_hash}
    write_json(scene / "checkpoint.json", {"state": state, "state_hash": canonical_hash(state),
                                          "semantic": semantic, "semantic_hash": canonical_hash(semantic),
                                          "source_files": source_files})
    write_json(route / "artificial/run_meta.json", {"source_hash": source_hash})
    route_registration = tmp_path / "route_registration.json"
    write_json(route_registration, {"run_id": "route", "source_hash": source_hash,
                                    "dev_scene_ids": [],
                                    "input_sha256": {"artificial_permuted": input_hash}})
    registration = tmp_path / "registration.json"
    write_json(registration, {
        "status": "registered_before_execution", "route_source_hash": source_hash,
        "route_registration_sha256": sha256_file(route_registration),
        "audit_script_sha256": sha256_file(SCRIPT),
        "evaluator_source_sha256": sha256_file(
            SCRIPT.parents[1] / "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py"),
        "configuration": {"sqrt_bits": 192, "scale_bits": 32, "v_floor_binary64": 1e-24},
        "selected_cells": {"artificial_permuted": {
            "cell_id": cell["cell_id"], "cell_sha256": canonical_hash(cell),
            "route_numeric_lower_comp_integer": cell["lower_comp_integer"],
            "artifact_sha256": {name: sha256_file(scene / name) for name in
                                ("checkpoint.json", "summary.json", "cells.jsonl", "candidates.json")},
        }},
    })
    output = tmp_path / "output"
    argv = [str(SCRIPT), "--route-run", str(route), "--route-registration", str(route_registration),
            "--registration", str(registration), "--artificial-input", str(public),
            "--dev-public-root", str(tmp_path / "unused-dev"), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    return scene, public, registration, output


def test_local_interval_audit_serializes_pass_without_global_certificate(tmp_path, monkeypatch):
    _, _, _, output = _frozen_case(tmp_path, monkeypatch)
    audit.main()
    report = read_json(output / "audit.json")
    assert report["status"] == "passed" and report["scene_count"] == 1
    assert not report["interval_certified"] and not report["confirmed_match"]
    assert not report["coverage_closed"] and not report["truth_read"]
    assert report["results_sha256"]["artificial_permuted"] == sha256_file(output / "artificial_permuted.json")


@pytest.mark.parametrize("filename", ["cells.jsonl", "candidates.json", "checkpoint.json", "summary.json"])
def test_altered_frozen_artifacts_fail_closed_and_record_failure(tmp_path, monkeypatch, filename):
    scene, _, _, output = _frozen_case(tmp_path, monkeypatch)
    path = scene / filename
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Frozen route artifact changed"):
        audit.main()
    assert read_json(output / "failure.json")["status"] == "failed"
    assert not (output / "audit.json").exists()


def test_altered_public_input_cannot_receive_a_successful_replay(tmp_path, monkeypatch):
    _, public, _, output = _frozen_case(tmp_path, monkeypatch)
    public.write_text(public.read_text().replace('"camera":', '"camera" :'))
    with pytest.raises(ValueError, match="Public input hash differs"):
        audit.main()
    assert read_json(output / "failure.json")["completed_scenes"] == []
    assert not (output / "audit.json").exists()
