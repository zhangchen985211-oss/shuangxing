from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from dualstar.evaluation.exact_coverage_replay import (
    canonical_hash,
    verify_coverage_tree,
    verify_route_checkpoint,
)


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_tca_exact_coverage.py"
_SPEC = importlib.util.spec_from_file_location("audit_tca_exact_coverage", SCRIPT)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scene_nodes(version: int, incumbent_mapping: tuple[int, ...] | None) -> dict[str, dict]:
    competing = [1, 0, 2, 3, 4]
    nodes = {}
    for rotation in range(4):
        for axis in range(3):
            for sign in (-1, 1):
                cell_id = f"r{rotation}_t{axis}_{sign:+d}"
                evaluated = incumbent_mapping is not None
                nodes[cell_id] = {
                    "cell_id": cell_id,
                    "rotation_chart": rotation,
                    "translation_axis": axis,
                    "translation_sign": sign,
                    "lower": [-1., -1., -1., -1., -1.],
                    "upper": [1., 1., 1., 1., 1.],
                    "parent_id": None,
                    "depth": 0,
                    "status": "active",
                    "children": [],
                    "incumbent_version": version,
                    "competition_incumbent_version": version if evaluated else None,
                    "lower_all_integer": 0,
                    "lower_comp_integer": 0 if evaluated else None,
                    "competing_mapping": competing if evaluated else None,
                    "bound_status": "numerical_bound_only",
                    "precision_mode": "prototype_float64",
                    "interval_certified": False,
                }

    root_id = "r0_t0_-1"
    root = nodes[root_id]
    root["status"] = "split"
    root["children"] = [f"{root_id}d00", f"{root_id}d01"]
    for side, status in enumerate(("active", "unresolved")):
        cell_id = root["children"][side]
        lower = [-1., -1., -1., -1., -1.]
        upper = [1., 1., 1., 1., 1.]
        if side == 0:
            upper[0] = 0.
        else:
            lower[0] = 0.
        evaluated = incumbent_mapping is not None
        nodes[cell_id] = {
            "cell_id": cell_id,
            "rotation_chart": 0,
            "translation_axis": 0,
            "translation_sign": -1,
            "lower": lower,
            "upper": upper,
            "parent_id": root_id,
            "depth": 1,
            "status": status,
            "children": [],
            "incumbent_version": version,
            "competition_incumbent_version": version if evaluated else None,
            "lower_all_integer": 0,
            "lower_comp_integer": 0 if evaluated else None,
            "competing_mapping": competing if evaluated else None,
            "bound_status": "numerical_bound_only",
            "precision_mode": "prototype_float64",
            "interval_certified": False,
        }
    return nodes


def _prereg_case(tmp_path: Path) -> SimpleNamespace:
    route_run = tmp_path / "route_v3"
    candidate_run = tmp_path / "candidate_v1"
    route_registration = tmp_path / "route_registration.json"
    candidate_registration = tmp_path / "candidate_registration.json"
    artificial_input = tmp_path / "artificial.jsonl"
    dev_public_root = tmp_path / "dev_public"
    registration = tmp_path / "exact_coverage_registration.json"
    output = tmp_path / "exact_coverage_output"
    artificial_input.write_text("synthetic public artificial fixture\n", encoding="utf-8")
    dev_public_root.mkdir()

    route_source_hash = canonical_hash({
        "solver/search.py": hashlib.sha256(b"synthetic route source").hexdigest(),
    })
    input_hashes, selected, result_hashes = {}, {}, {}
    mapping = list(range(5))

    for scene in audit.SCENES:
        input_path = artificial_input if scene == audit.SCENES[0] else dev_public_root / f"{scene}.jsonl"
        if scene != audit.SCENES[0]:
            input_path.write_text(f"synthetic public input {scene}\n", encoding="utf-8")
        input_hash = _sha(input_path)
        input_hashes[scene] = input_hash

        run_dir = route_run / ("artificial/artificial_permuted" if scene == audit.SCENES[0]
                               else f"dev/{scene}")
        _, _, _, artifact_hashes, _, _ = _valid_route_checkpoint(
            tmp_path, run_dir=run_dir, input_hash=input_hash)
        candidate = json.loads((run_dir / "candidates.json").read_text(encoding="utf-8"))[0]
        candidate_digest = canonical_hash(candidate)
        result = {
            "candidate_sha256": candidate_digest,
            "input_sha256": input_hash,
            "incumbent_version": 1,
            "attempt_id": 0,
            "exact": {
                "status": "passed",
                "feasible_upper_bound_proved": True,
                "interval_certified": False,
                "confirmed_match": False,
                "mapping_columns": mapping,
                "J_interval": {"upper": {"numerator": "1", "denominator": "1"},
                               "float_upper": 1.0},
            },
        }
        result_path = candidate_run / f"{scene}.json"
        _write_json(result_path, result)
        result_hashes[scene] = _sha(result_path)
        selected[scene] = {
            "candidate_sha256": candidate_digest,
            "incumbent_version": 1,
            "attempt_id": 0,
            "artifact_sha256": artifact_hashes,
        }

    _write_json(route_registration, {
        "status": "registered_before_execution",
        "run_id": route_run.name,
        "source_hash": route_source_hash,
        "input_sha256": input_hashes,
    })
    route_registration_sha = _sha(route_registration)
    _write_json(candidate_registration, {
        "status": "registered_before_execution",
        "route_run_id": route_run.name,
        "route_registration_sha256": route_registration_sha,
        "output": str(candidate_run),
        "selected_candidates": selected,
        "input_sha256": input_hashes,
    })
    _write_json(candidate_run / "audit.json", {
        "status": "passed",
        "registration_sha256": _sha(candidate_registration),
        "results_sha256": result_hashes,
    })
    return SimpleNamespace(
        route_run=route_run,
        route_registration=route_registration,
        candidate_run=candidate_run,
        candidate_registration=candidate_registration,
        artificial_input=artificial_input,
        dev_public_root=dev_public_root,
        output=output,
        registration=registration,
    )


def _prepare_cli(args, monkeypatch) -> None:
    argv = [
        str(SCRIPT), "--route-run", str(args.route_run),
        "--route-registration", str(args.route_registration),
        "--candidate-run", str(args.candidate_run),
        "--candidate-registration", str(args.candidate_registration),
        "--artificial-input", str(args.artificial_input),
        "--dev-public-root", str(args.dev_public_root),
        "--output", str(args.output), "--registration", str(args.registration),
        "--prepare-registration",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    audit.main()


def _valid_route_checkpoint(tmp_path: Path, *, run_dir=None, input_hash=None):
    run_dir = run_dir or tmp_path / "route_scene"
    run_dir.mkdir(parents=True)
    mapping = tuple(range(5))
    incumbent = {"attempt_id": 0, "mapping_columns": list(mapping), "upper_J": 1.0}
    pose = {"R": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], "t": [1., 0., 0.]}
    mapping_ids = [[10 + index, 100 + index] for index in range(5)]
    candidate = {
        "attempt_id": 0,
        "status": "feasible",
        "mapping_columns": list(mapping),
        "mapping_ids": mapping_ids,
        "upper_J": 1.0,
        "pose": pose,
        "fresh_input_replay": {"status": "passed"},
    }
    candidates = [candidate]
    archive_nodes = _scene_nodes(0, None)
    archive_incumbent = None
    archive_coverage = verify_coverage_tree(
        archive_nodes, expected_version=0, incumbent_mapping=None, expected_n=5)
    archive_dir = run_dir / "epochs"
    archive_dir.mkdir()
    archive_path = archive_dir / "0000.json"
    _write_json(archive_path, {
        "incumbent_version": 0,
        "incumbent": archive_incumbent,
        "nodes": archive_nodes,
        "coverage": archive_coverage,
    })
    archive = {
        "file": "epochs/0000.json",
        "incumbent_version": 0,
        "sha256": _sha(archive_path),
        "coverage": archive_coverage,
    }
    current_nodes = _scene_nodes(1, mapping)
    current_coverage = verify_coverage_tree(
        current_nodes, expected_version=1, incumbent_mapping=mapping, expected_n=5)
    source_files = {"solver/search.py": hashlib.sha256(b"synthetic route source").hexdigest()}
    source_hash = canonical_hash(source_files)
    input_hash = input_hash or hashlib.sha256(b"synthetic public input bytes").hexdigest()

    cells_path = run_dir / "cells.jsonl"
    cells_path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n"
                                  for row in current_nodes.values()), encoding="utf-8")
    _write_json(run_dir / "candidates.json", candidates)
    summary = {
        **current_coverage,
        "incumbent": incumbent,
        "incumbent_version": 1,
        "input_hash": input_hash,
        "source_hash": source_hash,
        "semantic_hash": "filled-after-semantic",
        "archived_epochs": [archive],
        "total_created_nodes": current_coverage["node_count"] + archive_coverage["node_count"],
        "pose": pose,
        "predicted_mapping": mapping_ids,
        "pruned_count": 0,
        "proven_count": 0,
        "confirmed_match": False,
        "interval_certified": False,
    }
    state = {
        "n": 5,
        "nodes": current_nodes,
        "archives": [archive],
        "candidates": candidates,
        "incumbent": incumbent,
        "incumbent_version": 1,
        "events": [{
            "attempt_id": 0,
            "kind": "incumbent_update",
            "mapping_changed": True,
            "incumbent_version": 1,
            "upper_J": 1.0,
        }],
        "pending_operation": None,
        "total_created_nodes": summary["total_created_nodes"],
        "published_artifacts": {},
    }
    semantic = {
        "input_hash": input_hash,
        "source_hash": source_hash,
        "pruning": False,
        "config": {"v_floor": 1e-24},
    }
    summary["semantic_hash"] = canonical_hash(semantic)
    _write_json(run_dir / "summary.json", summary)
    state["published_artifacts"] = {
        name: _sha(run_dir / name) for name in ("summary.json", "cells.jsonl", "candidates.json")
    }
    checkpoint = {
        "state": state,
        "state_hash": canonical_hash(state),
        "semantic": semantic,
        "semantic_hash": canonical_hash(semantic),
        "source_files": source_files,
    }
    _write_json(run_dir / "checkpoint.json", checkpoint)
    artifact_hashes = {
        name: _sha(run_dir / name)
        for name in ("checkpoint.json", "summary.json", "cells.jsonl", "candidates.json")
    }
    artifact_hashes["epochs/0000.json"] = _sha(archive_path)
    return run_dir, input_hash, source_hash, artifact_hashes, current_coverage, archive_coverage


def test_prepare_registration_binds_candidate_audit_and_counts_frontier_leaves(tmp_path, monkeypatch):
    args = _prereg_case(tmp_path)

    _prepare_cli(args, monkeypatch)

    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    assert registration["status"] == "registered_before_execution"
    assert registration["candidate_audit_sha256"] == _sha(args.candidate_run / "audit.json")
    for scene in audit.SCENES:
        selected = registration["selected_inputs"][scene]
        result_path = args.candidate_run / f"{scene}.json"
        assert selected["candidate_result_sha256"] == _sha(result_path)
        assert selected["expected_frontier_count"] == 25
        assert selected["expected_frontier_count"] < 26
        assert selected["expected_incumbent_mapping_columns"] == list(range(5))
        assert "checkpoint.json" in selected["route_artifact_sha256"]
        assert "epochs/0000.json" in selected["route_artifact_sha256"]
    assert registration["association_solver_runs"] == 0
    assert registration["truth_read"] is False


@pytest.mark.parametrize("target", ["candidate_result", "candidate_audit"])
def test_prepare_registration_rejects_tampered_candidate_evidence(tmp_path, monkeypatch, target):
    args = _prereg_case(tmp_path)
    path = (args.candidate_run / f"{audit.SCENES[0]}.json" if target == "candidate_result"
            else args.candidate_run / "audit.json")
    if target == "candidate_result":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        parent_report = json.loads(path.read_text(encoding="utf-8"))
        parent_report["status"] = "failed"
        _write_json(path, parent_report)

    with pytest.raises(ValueError):
        _prepare_cli(args, monkeypatch)

    assert not args.registration.exists()


@pytest.mark.parametrize("target", ["route_registration", "candidate_registration", "candidate_audit"])
def test_execution_registration_rejects_changed_parent_registration_evidence(
        tmp_path, monkeypatch, target):
    args = _prereg_case(tmp_path)
    _prepare_cli(args, monkeypatch)
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    path = {
        "route_registration": args.route_registration,
        "candidate_registration": args.candidate_registration,
        "candidate_audit": args.candidate_run / "audit.json",
    }[target]
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(ValueError, match="Parent registration or route source hash changed"):
        audit._validate_registration(
            args,
            registration,
            json.loads(args.route_registration.read_text()),
            json.loads(args.candidate_registration.read_text()),
        )


def test_execution_registration_rejects_changed_source_manifest(tmp_path, monkeypatch):
    args = _prereg_case(tmp_path)
    _prepare_cli(args, monkeypatch)
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    route_reg = json.loads(args.route_registration.read_text(encoding="utf-8"))
    candidate_reg = json.loads(args.candidate_registration.read_text(encoding="utf-8"))
    registration["source_files"]["scripts/audit_tca_exact_coverage.py"] = "0" * 64

    with pytest.raises(ValueError, match="Audit sources/tests differ"):
        audit._validate_registration(args, registration, route_reg, candidate_reg)


def test_synthetic_audit_replays_every_active_and_unresolved_leaf_with_bound_evidence(
        tmp_path, monkeypatch):
    args = _prereg_case(tmp_path)
    _prepare_cli(args, monkeypatch)
    registration_digest = _sha(args.registration)
    seen = []

    class SyntheticScene:
        def __init__(self, public_path, *, expected_input_sha256, sqrt_bits):
            assert public_path.is_relative_to(tmp_path)
            assert _sha(public_path) == expected_input_sha256
            assert sqrt_bits == 192
            self.path = public_path

    def synthetic_leaf(scene_data, public_path, cell, incumbent_mapping, **configuration):
        assert scene_data.path == public_path
        assert _sha(public_path) == configuration["expected_input_sha256"]
        assert incumbent_mapping == tuple(range(5))
        assert not cell["children"]
        assert cell["status"] in {"active", "unresolved"}
        seen.append((public_path.name, cell["cell_id"], cell["status"]))
        is_fallback = cell["depth"] == 1
        return {
            "cell_id": cell["cell_id"],
            "cell_geometry_sha256": canonical_hash({key: cell[key] for key in (
                "rotation_chart", "translation_axis", "translation_sign", "lower", "upper")}),
            "method": ("full_rational_bernstein_replay" if is_fallback
                       else "exact_corner_zero_witness"),
            "incumbent_version": 1,
            "ordinary_lower_integer": 0,
            "competition_lower_integer": int(is_fallback),
            "interval_certified": False,
            "coverage_closed": False,
            "confirmed_match": False,
            "pruning": False,
        }

    monkeypatch.setattr(audit, "DyadicPublicScene", SyntheticScene)
    monkeypatch.setattr(audit, "replay_leaf_bound", synthetic_leaf)

    audit.run_audit(args)

    report = json.loads((args.output / "audit.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["registration_sha256"] == registration_digest
    assert report["scene_count"] == 4
    assert report["current_frontier_leaf_count"] == report["current_frontier_leaf_replays"] == 100
    assert report["archived_tree_count"] == 4
    assert report["all_epoch_tree_count"] == 8
    assert report["all_epoch_node_count"] == 208
    assert report["zero_corner_witness_cells"] == 92
    assert report["full_rational_fallback_cells"] == 8
    assert len(seen) == len(set((path, cell_id) for path, cell_id, _ in seen)) == 100
    assert sum(status == "unresolved" for _, _, status in seen) == 4
    assert report["association_solver_runs"] == report["calibration_or_test_algorithm_runs"] == 0
    assert not any(report[key] for key in (
        "truth_read", "interval_certified", "coverage_closed", "confirmed_match", "pruning"))
    for scene in audit.SCENES:
        result_path = args.output / f"{scene}.json"
        ledger_path = args.output / f"{scene}_frontier.jsonl"
        rows = [json.loads(line) for line in ledger_path.read_text().splitlines()]
        result = json.loads(result_path.read_text(encoding="utf-8"))
        assert report["results_sha256"][scene] == _sha(result_path)
        assert report["frontier_ledger_sha256"][scene] == _sha(ledger_path)
        assert result["frontier_ledger_sha256"] == _sha(ledger_path)
        assert len(rows) == len({row["cell_id"] for row in rows}) == 25
        assert result["current_frontier_all_leaves_replayed"] is True
        assert result["minimum_current_leaf_competition_lower_integer"] == 0
        assert result["candidate_exact_upper"] == {"numerator": "1", "denominator": "1"}


def test_audit_rejects_changed_candidate_result_before_replaying_any_leaf(tmp_path, monkeypatch):
    args = _prereg_case(tmp_path)
    _prepare_cli(args, monkeypatch)
    candidate_result = args.candidate_run / f"{audit.SCENES[0]}.json"
    candidate_result.write_bytes(candidate_result.read_bytes() + b" ")

    with pytest.raises(ValueError, match="Frozen exact candidate evidence changed"):
        audit.run_audit(args)

    assert not (args.output / "audit.json").exists()
    failure = json.loads((args.output / "failure.json").read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert failure["completed_scenes"] == []


def test_synthetic_checkpoint_reconciles_current_and_archived_coverage_without_claims(tmp_path):
    run_dir, input_hash, source_hash, artifacts, current, archived = _valid_route_checkpoint(tmp_path)

    route = verify_route_checkpoint(
        run_dir,
        expected_input_sha256=input_hash,
        expected_source_hash=source_hash,
        expected_artifact_hashes=artifacts,
    )

    assert current["frontier_count"] == 25
    assert archived["frontier_count"] == 25
    assert route["current_tree"]["frontier_count"] == 25
    assert route["all_epoch_tree_count"] == 2
    assert route["all_epoch_node_count"] == 52
    assert route["summary"]["pruned_count"] == 0
    assert route["summary"]["proven_count"] == 0
    assert route["summary"]["confirmed_match"] is False
    assert route["summary"]["interval_certified"] is False


@pytest.mark.parametrize("filename", [
    "checkpoint.json", "summary.json", "cells.jsonl", "candidates.json", "epochs/0000.json",
])
def test_route_checkpoint_fails_closed_when_registered_artifact_changes(tmp_path, filename):
    run_dir, input_hash, source_hash, artifacts, _, _ = _valid_route_checkpoint(tmp_path)
    path = run_dir / filename
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(ValueError, match="Frozen route artifact hash mismatch"):
        verify_route_checkpoint(
            run_dir,
            expected_input_sha256=input_hash,
            expected_source_hash=source_hash,
            expected_artifact_hashes=artifacts,
        )


@pytest.mark.parametrize("mismatch", ["source", "input"])
def test_route_checkpoint_fails_closed_on_source_or_input_identity_mismatch(tmp_path, mismatch):
    run_dir, input_hash, source_hash, artifacts, _, _ = _valid_route_checkpoint(tmp_path)
    if mismatch == "source":
        source_hash = "0" * 64
    else:
        input_hash = "1" * 64

    with pytest.raises(ValueError, match="Frozen checkpoint hash, source or input identity mismatch"):
        verify_route_checkpoint(
            run_dir,
            expected_input_sha256=input_hash,
            expected_source_hash=source_hash,
            expected_artifact_hashes=artifacts,
        )
