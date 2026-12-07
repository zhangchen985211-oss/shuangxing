from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from dualstar.utils import canonical_hash, read_json, sha256_file, write_json


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_tca_exact_candidates.py"
spec = importlib.util.spec_from_file_location("audit_tca_exact_candidates", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def _frozen_case(tmp_path, monkeypatch):
    public_path = tmp_path / "input.jsonl"
    mapping_ids = [[10+i, 100+i] for i in range(5)]
    rows = []
    for epoch in range(2):
        for index, (a_id, b_id) in enumerate(mapping_ids):
            a = [0.03*index, 0.02*index*index, 1.]
            norm = sum(value*value for value in a)**.5
            a = [value/norm for value in a]
            point_b = [12*value + (1. if dimension == 0 else 0.) for dimension, value in enumerate(a)]
            norm_b = sum(value*value for value in point_b)**.5
            b = [value/norm_b for value in point_b]
            for camera, tracklet, bearing in (("A", a_id, a), ("B", b_id, b)):
                rows.append({"epoch": epoch, "camera": camera, "tracklet": tracklet,
                             "bearing": bearing, "sigma_rad": 2.**-10,
                             "frame_time_s": float(epoch)})
    public_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    input_hash = sha256_file(public_path)

    route = tmp_path / "route"
    scene_dir = route / "artificial/artificial_permuted"
    scene_dir.mkdir(parents=True)
    candidate = {"attempt_id": 3, "status": "feasible", "mapping_columns": list(range(5)),
                 "mapping_ids": mapping_ids, "upper_J": 0.,
                 "pose": {"R": [[1., 0, 0], [0, 1., 0], [0, 0, 1.]], "t": [1., 0, 0]}}
    incumbent = {"attempt_id": 3, "mapping_columns": list(range(5)), "upper_J": 0.}
    summary = {"incumbent": incumbent, "incumbent_version": 1, "input_hash": input_hash,
               "pose": candidate["pose"], "predicted_mapping": mapping_ids}
    candidates = [candidate]
    cells_path = scene_dir / "cells.jsonl"
    cells_path.write_text("")
    write_json(scene_dir / "summary.json", summary)
    write_json(scene_dir / "candidates.json", candidates)
    route_source_files = {"test-route-source": "frozen"}
    route_source_hash = canonical_hash(route_source_files)
    state = {"incumbent": incumbent, "incumbent_version": 1, "candidates": candidates,
             "published_artifacts": {name: sha256_file(scene_dir / name) for name in
                                     ("summary.json", "candidates.json", "cells.jsonl")}}
    semantic = {"input_hash": input_hash, "source_hash": route_source_hash,
                "config": {"v_floor": 1e-24}}
    write_json(scene_dir / "checkpoint.json", {
        "state": state, "state_hash": canonical_hash(state),
        "semantic": semantic, "semantic_hash": canonical_hash(semantic),
        "source_files": route_source_files,
    })

    route_registration = tmp_path / "route_registration.json"
    write_json(route_registration, {"run_id": "route", "source_hash": route_source_hash,
                                    "dev_scene_ids": [], "input_sha256": {"artificial_permuted": input_hash}})
    output = tmp_path / "candidate_replay_v1"
    q_bar = audit.propose_quaternion(candidate["pose"]["R"])
    registration = tmp_path / "registration.json"
    write_json(registration, {
        "status": "registered_before_execution", "run_id": output.name, "route_run_id": route.name,
        "route_registration_sha256": sha256_file(route_registration), "route_source_hash": route_source_hash,
        "source_files": audit._sources(), "source_hash": canonical_hash(audit._sources()),
        "configuration": {"v_floor": 1e-24, "depth_margin": 1e-9,
                           "parallax_sine_floor": 1e-10, "sqrt_bits": 192, "retry_sqrt_bits": 384},
        "selected_candidates": {"artificial_permuted": {
            "attempt_id": 3, "incumbent_version": 1, "candidate_sha256": canonical_hash(candidate),
            "q_bar": q_bar, "t_bar": candidate["pose"]["t"],
            "artifact_sha256": {name: sha256_file(scene_dir / name) for name in
                                ("checkpoint.json", "summary.json", "candidates.json", "cells.jsonl")},
        }},
    })
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--route-run", str(route),
                                      "--route-registration", str(route_registration),
                                      "--registration", str(registration),
                                      "--artificial-input", str(public_path),
                                      "--dev-public-root", str(tmp_path / "unused-dev"),
                                      "--output", str(output)])
    return scene_dir, output


def test_registered_candidate_audit_passes_with_only_local_upper_bound(tmp_path, monkeypatch):
    _, output = _frozen_case(tmp_path, monkeypatch)
    audit.main()
    report = read_json(output / "audit.json")
    result = read_json(output / "artificial_permuted.json")
    assert report["status"] == "passed" and report["scene_count"] == 1
    assert report["ray_pair_replays"] == 10
    assert result["exact"]["status"] == "passed" and result["exact"]["feasible_upper_bound_proved"]
    assert result["exact"]["J_interval"]["float_upper"] >= result["route_numeric_J"]
    assert not report["confirmed_match"] and not report["coverage_closed"]


@pytest.mark.parametrize("filename", ["checkpoint.json", "summary.json", "candidates.json", "cells.jsonl"])
def test_registered_candidate_audit_rejects_mutated_route_artifact(tmp_path, monkeypatch, filename):
    scene_dir, output = _frozen_case(tmp_path, monkeypatch)
    path = scene_dir / filename
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Frozen route artifact changed"):
        audit.main()
    assert read_json(output / "failure.json")["status"] == "failed"
    assert not (output / "audit.json").exists()


def test_registered_candidate_audit_rejects_changed_public_input(tmp_path, monkeypatch):
    _, output = _frozen_case(tmp_path, monkeypatch)
    public = tmp_path / "input.jsonl"
    public.write_text(public.read_text() + " ")
    with pytest.raises(ValueError, match="Empty JSONL line|Public input hash differs"):
        audit.main()
    assert read_json(output / "failure.json")["completed_scenes"] == []
    assert not (output / "audit.json").exists()

