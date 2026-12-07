"""Freeze and verify the artificial F16 coverage and process recovery exercise."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from math import inf, nextafter
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

from dualstar.evaluation.f16_cell_replay import rotation_margin, verify_cell_exclusion, vertex_enclosures
from dualstar.evaluation.f16_coverage_replay import read_record, verify_checkpoint, verify_published
from dualstar.evaluation.f16_local_replay import verify_exclusion, verify_witness
from dualstar.f16_coverage_contract import make_contract
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json
from dualstar.verify.f16_coverage_session import run_coverage_session


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261119_f16_coverage_v2"
FIXTURE = ROOT / "configs/f16_artificial_coverage.json"
PAPER = ROOT / "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf"
TESTS = ROOT / "dualstar_assoc/tests/test_f16_coverage.py"
REGISTRATION = ROOT / f"reports/{RUN_ID}_registration.json"
OUTPUT = ROOT / f"runs/{RUN_ID}"
CRASH_EXIT = 86
FILES = ("checkpoint.json", "coverage_ledger.json")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _options(fixture: dict) -> dict:
    return {"input_sha256": sha256_file(FIXTURE), "operation_budget": fixture["operation_budget"],
            "node_budget": fixture["node_budget"]}


def _registration(fixture: dict) -> dict:
    _require(fixture["schema"] == "f16-artificial-coverage-fixture-v1", "Unexpected fixture schema")
    return {
        "run_id": RUN_ID,
        "scope": "one artificial fixture, product partition and recovery only",
        "contract": make_contract(**_options(fixture)),
        "files": {str(path.relative_to(ROOT)): sha256_file(path)
                  for path in (FIXTURE, PAPER, TESTS, Path(__file__).resolve())},
        "pause_after": fixture["pause_after"],
        "crash_points": {"after_reservation": fixture["fault_operation"],
                         "after_split_commit": fixture["fault_operation"],
                         "after_ledger_write": fixture["operation_budget"]},
        "resource_scope": "logical split/node caps; process interruptions; no production wall time claim",
    }


def _abrupt_exit(output, options, point, ordinal):
    def hook(stage, step):
        if (stage, step) == (point, ordinal):
            os._exit(CRASH_EXIT)

    run_coverage_session(output, **options, _fault_hook=hook)


def _interrupt(output, options, point, ordinal):
    worker = multiprocessing.get_context("fork").Process(target=_abrupt_exit,
                                                          args=(output, options, point, ordinal))
    worker.start()
    worker.join(35)
    if worker.is_alive():
        worker.kill()
        worker.join()
        raise TimeoutError(f"Fault injection stalled: {point}")
    exit_code = worker.exitcode
    worker.close()
    _require(exit_code == CRASH_EXIT, f"Expected abrupt process exit at {point}, got {exit_code}")


def _fraction(value):
    return [str(value.numerator), str(value.denominator)]


def _geometry(ledger: dict, f: dict) -> dict:
    mids = ledger["midpoints"]
    sphere_cell, neighbor = f["sphere_cell"], f["sphere_neighbor"]
    bounds = {key: f[key] for key in ("rotation_lower", "rotation_upper")}
    compared = [{**ledger["nodes"][key], **bounds} for key in (sphere_cell, neighbor)]
    expected_midpoint = "m_" + canonical_hash(["x+", "y+"])
    shared_vertex = all(expected_midpoint in cell["translation_vertices"] for cell in compared)
    a, b, q, eps, normal = (f[key] for key in ("bearing_a", "bearing_b", "perturbed_pose",
                                                "epsilon_rad", "center_boundary_normal"))
    witness = verify_witness(a, b, f["exact_pose"], f["baseline_a"], eps, f["point_a"])
    margin = rotation_margin(compared[0], q)
    boxes = vertex_enclosures(compared[0]["translation_vertices"], mids)
    centers = [tuple((v.lower + v.upper) / 2 for v in box) for box in boxes]
    unsafe_b = nextafter(float(Fraction(eps) + margin.halfwidth_upper_rad), inf)
    unsafe_center = verify_exclusion(a, b, q, centers, eps, normal, epsilon_b_rad=unsafe_b)
    safe_center = not any(verify_cell_exclusion(a, b, q, cell, mids, eps, normal) for cell in compared)

    rounded = [tuple(float(value) for value in vertex) for vertex in centers]
    rounded[0] = (nextafter(rounded[0][0], -inf), *rounded[0][1:])
    args = (a, f["tangent_bearing_b"], f["rounded_pose"])
    unsafe_vertex = verify_exclusion(*args, rounded, eps, f["tangent_normal"])
    safe_vertex = not verify_cell_exclusion(*args, compared[0], mids, eps, f["tangent_normal"])
    strict_separator = verify_cell_exclusion(*args, compared[0], mids, eps, f["strict_normal"])
    _require(all((shared_vertex, witness, unsafe_center, safe_center, unsafe_vertex, safe_vertex, strict_separator)),
             "F16 angular or spherical boundary contract failed")
    return {
        "shared_vertex_in_both_cells": shared_vertex,
        "finite_positive_directional_witness_replays": witness,
        "without_center_error_margin_excludes_witness": unsafe_center,
        "certified_margin_retains_witness_in_both_cells": safe_center,
        "rounded_vertices_exclude_tangent": unsafe_vertex,
        "certified_vertex_enclosure_retains_tangent": safe_vertex,
        "certified_strict_separator_succeeds": strict_separator,
        "rotation_halfwidth_upper_rad": _fraction(margin.halfwidth_upper_rad),
        "rotation_center_error_upper_rad": _fraction(margin.center_error_upper_rad),
    }


def _run_case(name, options, registration):
    contract = registration["contract"]
    path = OUTPUT / name
    start = perf_counter()
    interrupted_state = None
    if name == "continuous":
        result = run_coverage_session(path, **options)
    elif name == "pause_resume":
        run_coverage_session(path, **options, run_steps=registration["pause_after"])
        interrupted_state = verify_published(path, expected_contract=contract)
        _require(interrupted_state["operations_completed"] == registration["pause_after"], "Wrong pause count")
        result = run_coverage_session(path, **options, resume=True)
    else:
        target = registration["crash_points"][name]
        _interrupt(path, options, name, target)
        _, interrupted_state = verify_checkpoint(path, expected_contract=contract)
        reserved = name == "after_reservation"
        _require(interrupted_state["operations_completed"] == target - reserved, "Wrong crash commit count")
        _require((interrupted_state["reservation"] is not None) == reserved, "Wrong reservation after crash")
        _require(interrupted_state["ledger_sha256"] is None, "Interrupted checkpoint advertised a ledger")
        if name == "after_ledger_write":
            _require((path / "coverage_ledger.json").is_file(), "Missing unpublished ledger at crash point")
        result = run_coverage_session(path, **options, resume=True)
    rechecked = verify_published(path, expected_contract=contract)
    _require(result["stop_reason"] == "operation_budget" and rechecked["next_operation"] is None,
             "Session did not exercise the complete registered split budget")
    return {
        "final": rechecked,
        "prior_checkpoint": interrupted_state,
        "process_exit_code": CRASH_EXIT if name in registration["crash_points"] else None,
        "sha256": {file: sha256_file(path / file) for file in FILES},
        "elapsed_seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    args = parser.parse_args()
    fixture = read_record(FIXTURE)
    expected = _registration(fixture)
    _require(not OUTPUT.exists(), "Audit run output already exists")
    if args.mode == "prepare":
        _require(not REGISTRATION.exists(), "Audit registration already exists")
        write_json(REGISTRATION, {**expected, "registered_at": local_time()})
        print(json.dumps({"registration": str(REGISTRATION.relative_to(ROOT)),
                          "sha256": sha256_file(REGISTRATION)}), flush=True)
        return

    registration = read_record(REGISTRATION)
    _require(registration.pop("registered_at", None) and registration == expected,
             "F16 artificial registration, input, source or test changed")
    OUTPUT.mkdir(parents=True)
    try:
        options = _options(fixture)
        names = ("continuous", "pause_resume", *registration["crash_points"])
        cases = {name: _run_case(name, options, registration) for name in names}
        baseline = cases["continuous"]["sha256"]
        _require(all(case["sha256"] == baseline for case in cases.values()), "Recovered output differs bytewise")
        ledger = read_record(OUTPUT / "continuous" / "coverage_ledger.json")
        geometry = _geometry(ledger, fixture["geometry"])
        _require(_registration(fixture) == registration, "Inputs or implementation changed during audit")
        audit = {
            "status": "passed",
            "recorded_at": local_time(),
            "registration": str(REGISTRATION.relative_to(ROOT)),
            "registration_sha256": sha256_file(REGISTRATION),
            "cases": cases,
            "checkpoint_and_ledger_byte_identical": True,
            "geometry_boundary": geometry,
            "pose_search_performed": False,
            "identity_exclusion_performed": False,
            "pruned_count": 0,
            "association_solver_runs": 0,
            "dev_association_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0,
            "truth_read": False,
            "tca_policy": "STOP_BEFORE_PILOT32",
        }
        write_json(OUTPUT / "audit.json", audit)
    except Exception as exc:
        write_json(OUTPUT / "failure.json", {"status": "failed", "error": str(exc), "recorded_at": local_time()})
        raise
    print(json.dumps({"audit": str((OUTPUT / "audit.json").relative_to(ROOT)),
                      "coverage": cases["continuous"]["final"], "byte_identical": list(cases)}), flush=True)


if __name__ == "__main__":
    main()
