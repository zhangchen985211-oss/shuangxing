from __future__ import annotations

import ast
from copy import deepcopy
from fractions import Fraction
import inspect
from math import inf, nextafter
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.baselines import f16_coverage as coverage
from dualstar.evaluation import f16_cell_replay as geometry
from dualstar.evaluation import f16_coverage_replay as replay
from dualstar.evaluation.f16_local_replay import verify_exclusion, verify_witness
from dualstar.utils import canonical_hash, read_json, sha256_file, write_json
from dualstar.verify.f16_coverage_session import run_coverage_session


FIXTURE_PATH = Path(__file__).resolve().parents[2] / "configs/f16_artificial_coverage.json"
FIXTURE = read_json(FIXTURE_PATH)
INPUT_SHA = sha256_file(FIXTURE_PATH)
OPTIONS = {"input_sha256": INPUT_SHA, "operation_budget": FIXTURE["operation_budget"],
           "node_budget": FIXTURE["node_budget"]}


class Interrupted(RuntimeError):
    pass


def _run(path, **kwargs):
    return run_coverage_session(path, **{**OPTIONS, **kwargs})


def _crash(stage, ordinal):
    def hook(observed, step):
        if (observed, step) == (stage, ordinal):
            raise Interrupted
    return hook


def _rewrite_state(path, state):
    state.pop("checkpoint_sha256", None)
    write_json(path / "checkpoint.json", {**state, "checkpoint_sha256": canonical_hash(state)})


def test_exact_product_partition_replays_two_sphere_subdivision_levels(tmp_path):
    result = _run(tmp_path)
    checked = replay.verify_published(tmp_path)
    assert result["ledger_sha256"] == checked["ledger_sha256"]
    assert checked["root_count"] == 8
    assert checked["operations_completed"] == 94
    assert checked["rotation_splits"] == 72
    assert checked["sphere_splits"] == 22
    assert checked["frontier_count"] == 146
    assert checked["node_count"] == 240
    assert checked["max_depth"] == 4
    assert checked["sphere_midpoints"] == 21
    assert checked["next_operation"] is None
    before = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    _run(tmp_path, resume=True)
    assert before == {file.name: file.read_bytes() for file in tmp_path.iterdir()}


@pytest.mark.parametrize("stage,ordinal", [("after_reservation", 1), ("after_reservation", 9),
                                         ("after_split_commit", 9), ("after_ledger_write", 12)])
def test_crash_resume_equals_whole_run_bytes(tmp_path, stage, ordinal):
    whole, recovered = tmp_path / "whole", tmp_path / "recovered"
    _run(whole, operation_budget=12)
    with pytest.raises(Interrupted):
        _run(recovered, operation_budget=12, _fault_hook=_crash(stage, ordinal))
    _, checked = replay.verify_checkpoint(recovered)
    assert checked["operations_completed"] == ordinal - (stage == "after_reservation")
    assert checked["ledger_sha256"] is None
    if stage == "after_ledger_write":
        with pytest.raises(ValueError, match="no published"):
            replay.verify_published(recovered)
    _run(recovered, operation_budget=12, resume=True)
    replay.verify_published(recovered)
    for name in ("checkpoint.json", "coverage_ledger.json"):
        assert (whole / name).read_bytes() == (recovered / name).read_bytes()


def test_pause_resume_and_zero_step_reservation_do_not_reset_budget(tmp_path):
    path = tmp_path / "pause"
    _run(path, operation_budget=12, run_steps=9)
    replay.verify_published(path)
    assert _run(path, operation_budget=12, resume=True, run_steps=2)["operations_completed"] == 11
    second = tmp_path / "reserved"
    with pytest.raises(Interrupted):
        _run(second, operation_budget=12, _fault_hook=_crash("after_reservation", 9))
    before = (second / "checkpoint.json").read_bytes()
    assert _run(second, operation_budget=12, resume=True, run_steps=0)["status"] == "pending"
    assert (second / "checkpoint.json").read_bytes() == before
    result = _run(second, operation_budget=12, resume=True, run_steps=1)
    assert result["operations_completed"] == 9
    result = _run(second, operation_budget=12, resume=True, run_steps=999)
    assert result["operations_completed"] == 12


@pytest.mark.parametrize("cap,steps,nodes", [(8, 0, 8), (9, 0, 8), (11, 1, 10), (24, 8, 24),
                                           (27, 8, 24), (28, 9, 28), (31, 9, 28)])
def test_cumulative_node_limit_is_checked_before_full_child_commit(tmp_path, cap, steps, nodes):
    result = _run(tmp_path, node_budget=cap)
    assert result["operations_completed"] == steps
    assert result["node_count"] == nodes
    replay.verify_published(tmp_path)
    assert _run(tmp_path, node_budget=cap, resume=True)["ledger_sha256"] == result["ledger_sha256"]


def test_zero_operation_budget_publishes_all_eight_roots(tmp_path):
    result = _run(tmp_path, operation_budget=0)
    assert result["frontier_count"] == result["node_count"] == 8
    assert result["stop_reason"] == "operation_budget"
    replay.verify_published(tmp_path)


@pytest.mark.parametrize("change", ["root", "child", "endpoint", "midpoint", "frontier", "order",
                                    "budget", "input", "source", "scope", "unknown_field", "boolean_endpoint"])
def test_rehashed_structural_or_contract_tampering_is_rejected_before_writes(tmp_path, change):
    _run(tmp_path, run_steps=9)
    state = replay.read_record(tmp_path / "checkpoint.json")
    state["published_sha256"] = None
    ledger = state["coverage"]
    if change == "root":
        del ledger["nodes"]["R00"]
    elif change == "child":
        del ledger["nodes"]["R00/0"]
    elif change == "endpoint":
        ledger["nodes"]["R00/0"]["rotation_upper"][0] = [1, 2]
    elif change == "midpoint":
        vertex = next(iter(ledger["midpoints"]))
        ledger["midpoints"][vertex].reverse()
    elif change == "frontier":
        ledger["frontier_ids"].pop()
    elif change == "order":
        ledger["split_order"][0:2] = reversed(ledger["split_order"][0:2])
    elif change == "budget":
        ledger["contract"]["operation_budget"] += 1
    elif change == "input":
        ledger["contract"]["input_sha256"] = "0" * 64
    elif change == "source":
        ledger["contract"]["sources"]["baselines/f16_coverage.py"] = "0" * 64
    elif change == "scope":
        ledger["contract"]["scope"] = "confirmed_match"
    elif change == "unknown_field":
        ledger["nodes"]["R00"]["unknown"] = 0
    else:
        ledger["nodes"]["R00"]["rotation_upper"][0][0] = True
    _rewrite_state(tmp_path, state)
    before = (tmp_path / "checkpoint.json").read_bytes()
    with pytest.raises(ValueError):
        _run(tmp_path, resume=True)
    assert (tmp_path / "checkpoint.json").read_bytes() == before


@pytest.mark.parametrize("change", ["ordinal", "parent", "published", "extra"])
def test_rehashed_bad_reservations_are_rejected(tmp_path, change):
    with pytest.raises(Interrupted):
        _run(tmp_path, _fault_hook=_crash("after_reservation", 9))
    state = replay.read_record(tmp_path / "checkpoint.json")
    if change == "ordinal":
        state["reservation"]["ordinal"] += 1
    elif change == "parent":
        state["reservation"]["parent_id"] = "R02/0"
    elif change == "published":
        state["published_sha256"] = "0" * 64
    else:
        state["reservation"]["extra"] = True
    _rewrite_state(tmp_path, state)
    with pytest.raises(ValueError, match="reservation"):
        _run(tmp_path, resume=True)


def test_published_ledger_and_checkpoint_must_bind_exactly(tmp_path):
    _run(tmp_path, run_steps=8)
    path = tmp_path / "coverage_ledger.json"
    path.write_text(path.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Published"):
        _run(tmp_path, resume=True)
    state = replay.read_record(tmp_path / "checkpoint.json")
    ledger = replay.read_record(path)
    ledger["frontier_ids"].pop()
    write_json(path, ledger)
    state["published_sha256"] = sha256_file(path)
    _rewrite_state(tmp_path, state)
    with pytest.raises(ValueError, match="Published"):
        _run(tmp_path, resume=True)


def test_duplicate_json_fields_are_rejected(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text('{"coverage":{}, "coverage":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        _run(tmp_path, resume=True)


def test_partial_file_crash_keeps_last_complete_partition(tmp_path, monkeypatch):
    _run(tmp_path, operation_budget=12, run_steps=8)
    before = (tmp_path / "checkpoint.json").read_bytes()

    def interrupted_replace(source, destination):
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(coverage.os, "replace", interrupted_replace)
        with pytest.raises(Interrupted):
            _run(tmp_path, operation_budget=12, resume=True)
    assert (tmp_path / "checkpoint.json").read_bytes() == before
    assert (tmp_path / "checkpoint.json.partial").is_file()
    assert replay.verify_published(tmp_path)["operations_completed"] == 8
    assert _run(tmp_path, operation_budget=12, resume=True)["operations_completed"] == 12
    assert not (tmp_path / "checkpoint.json.partial").exists()


def test_concurrent_writer_rejected_while_first_writer_keeps_lock(tmp_path):
    def enter_again(stage, ordinal):
        if ordinal == 1:
            with pytest.raises(ValueError, match="writer"):
                _run(tmp_path, operation_budget=2, resume=True)

    assert _run(tmp_path, operation_budget=2, _fault_hook=enter_again)["operations_completed"] == 2
    replay.verify_published(tmp_path)


@pytest.mark.parametrize("options", [{"operation_budget": True}, {"operation_budget": -1},
                                    {"node_budget": 7}, {"node_budget": 8.0},
                                    {"input_sha256": "bad"}, {"run_steps": -1}, {"run_steps": True}])
def test_invalid_limits_or_input_digest_are_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        _run(tmp_path, **options)
    assert not list(tmp_path.iterdir())


def _geometry_input(tmp_path):
    _run(tmp_path, operation_budget=24)
    ledger = replay.read_record(tmp_path / "coverage_ledger.json")
    geometry_fixture = FIXTURE["geometry"]
    cell = deepcopy(ledger["nodes"][geometry_fixture["sphere_cell"]])
    cell.update({key: geometry_fixture[key] for key in ("rotation_lower", "rotation_upper")})
    return cell, ledger["midpoints"], geometry_fixture, ledger


def test_spherical_unit_midpoints_are_shared_and_second_level_is_angular(tmp_path):
    _run(tmp_path)
    ledger = replay.read_record(tmp_path / "coverage_ledger.json")
    midpoint_id = "m_" + canonical_hash(["x+", "y+"])
    for key in ("R06/1/0", "R06/1/1", "R07/1/0", "R07/1/1"):
        assert midpoint_id in ledger["nodes"][key]["translation_vertices"]
    negative_midpoint = "m_" + canonical_hash(["x-", "y-"])
    level2 = "m_" + canonical_hash(sorted(["x-", negative_midpoint]))
    assert level2 in ledger["midpoints"]
    enclosure = geometry.vertex_enclosures([level2, "x-", "z-"], ledger["midpoints"])[0]
    actual = np.array([-1 - 1 / np.sqrt(2), -1 / np.sqrt(2), 0.])
    actual /= np.linalg.norm(actual)
    for interval, value in zip(enclosure, actual, strict=True):
        assert abs(float((interval.lower + interval.upper) / 2) - value) < 1e-15
        assert interval.upper - interval.lower < Fraction(1, 1 << 80)
    # Primitive integer sums would yield (2, 1, 0) and change the split.
    assert abs(float(enclosure[1].lower / enclosure[0].upper) - .5) > .05


def test_rotation_center_error_prevents_false_exclusion_of_shared_boundary_witness(tmp_path):
    cell, midpoints, f, ledger = _geometry_input(tmp_path)
    assert verify_witness(f["bearing_a"], f["bearing_b"], f["exact_pose"], f["baseline_a"],
                          f["epsilon_rad"], f["point_a"])
    boxes = geometry.vertex_enclosures(cell["translation_vertices"], midpoints)
    rounded = [tuple((v.lower + v.upper) / 2 for v in box) for box in boxes]
    q = f["perturbed_pose"]
    margin = geometry.rotation_margin(cell, q)
    relaxed = nextafter(float(Fraction(f["epsilon_rad"]) + margin.halfwidth_upper_rad), inf)
    assert verify_exclusion(f["bearing_a"], f["bearing_b"], q, rounded, f["epsilon_rad"],
                            f["center_boundary_normal"], epsilon_b_rad=relaxed)
    assert margin.center_error_upper_rad > Fraction(6, 100)
    for key in (f["sphere_cell"], f["sphere_neighbor"]):
        neighbor = {**ledger["nodes"][key], **{k: f[k] for k in ("rotation_lower", "rotation_upper")}}
        assert not geometry.verify_cell_exclusion(f["bearing_a"], f["bearing_b"], q, neighbor,
                                                  midpoints, f["epsilon_rad"], f["center_boundary_normal"])


def test_exact_sphere_vertex_enclosure_keeps_tangent_while_strict_separator_works(tmp_path):
    cell, mids, f, _ = _geometry_input(tmp_path)
    boxes = geometry.vertex_enclosures(cell["translation_vertices"], mids)
    rounded = [tuple(float((v.lower + v.upper) / 2) for v in box) for box in boxes]
    rounded[0] = (nextafter(rounded[0][0], -inf), *rounded[0][1:])
    args = (f["bearing_a"], f["tangent_bearing_b"], f["rounded_pose"])
    assert verify_exclusion(*args, rounded, f["epsilon_rad"], f["tangent_normal"])
    assert not geometry.verify_cell_exclusion(*args, cell, mids, f["epsilon_rad"], f["tangent_normal"])
    assert geometry.verify_cell_exclusion(*args, cell, mids, f["epsilon_rad"], f["strict_normal"])


@pytest.mark.parametrize("seed", [19, 91])
def test_certified_rotation_margins_enclose_constructed_rotations(seed):
    rng = np.random.default_rng(seed)
    for _ in range(16):
        lo = rng.integers(-1024, 1000, size=3)
        hi = np.minimum(lo + rng.integers(1, 25, size=3), 1024)
        cell = {"rotation_lower": [[int(v), 1024] for v in lo],
                "rotation_upper": [[int(v), 1024] for v in hi]}
        center = np.pi * (lo + hi) / 2048
        rotation = Rotation.from_rotvec(center)
        qxyzw = rotation.as_quat()
        q = (qxyzw[3], *qxyzw[:3])
        margin = geometry.rotation_margin(cell, q)
        assert float(margin.center_error_upper_rad) < 1e-12
        assert geometry.rotation_margin(cell, tuple(-v for v in q)) == margin
        boundary = np.pi * lo / 1024
        distance = (rotation.inv() * Rotation.from_rotvec(boundary)).magnitude()
        assert distance <= float(margin.halfwidth_upper_rad) + 2e-15


@pytest.mark.parametrize("field,value", [("pose", [0, 0, 0, 0]), ("pose", [float("nan"), 0, 0, 0]),
                                      ("epsilon", 0), ("epsilon", 2), ("vertices", ["bad"] * 3)])
def test_uncertain_geometry_keeps_edge(tmp_path, field, value):
    cell, mids, f, _ = _geometry_input(tmp_path)
    q, eps = f["rounded_pose"], f["epsilon_rad"]
    if field == "pose":
        q = value
    elif field == "epsilon":
        eps = value
    else:
        cell["translation_vertices"] = value
    assert not geometry.verify_cell_exclusion(f["bearing_a"], f["tangent_bearing_b"], q,
                                              cell, mids, eps, f["strict_normal"])


def test_root_rotation_relaxation_keeps_all_edges(tmp_path):
    cell, mids, f, _ = _geometry_input(tmp_path)
    cell.update(rotation_lower=[[-1, 1]] * 3, rotation_upper=[[1, 1]] * 3)
    assert not geometry.verify_cell_exclusion(f["bearing_a"], f["tangent_bearing_b"], (1, 0, 0, 0),
                                              cell, mids, f["epsilon_rad"], f["strict_normal"])


def test_independent_reconstruction_has_no_solver_or_numpy_imports():
    tree = ast.parse(inspect.getsource(replay))
    modules = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    modules.extend(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
    assert not any(name and ("baselines" in name or "search" in name or "numpy" in name) for name in modules)


def test_coverage_producer_has_no_evaluator_imports():
    tree = ast.parse(inspect.getsource(coverage))
    modules = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    modules.extend(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
    assert not any(name and "evaluation" in name for name in modules)
