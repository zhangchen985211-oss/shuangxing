#!/usr/bin/env python3
"""Pre-register and replay every leaf of the frozen TCA route frontier."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

from dualstar.evaluation.exact_coverage_replay import (
    DyadicPublicScene,
    canonical_hash,
    read_json,
    replay_leaf_bound,
    sha256_file,
    verify_route_checkpoint,
)
from dualstar.utils import local_time, prepare_output, write_json


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = (
    "scripts/audit_tca_exact_coverage.py",
    "dualstar_assoc/dualstar/evaluation/exact_coverage_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py",
    "dualstar_assoc/dualstar/evaluation/assignment_verifier.py",
    "dualstar_assoc/dualstar/utils.py",
)
TEST_PATHS = (
    "dualstar_assoc/tests/test_exact_coverage_structure.py",
    "dualstar_assoc/tests/test_exact_coverage_witness.py",
    "dualstar_assoc/tests/test_exact_coverage_audit.py",
)
SCENES = ("artificial_permuted", "061f0a8a68cf59d3", "3f07a7f2ce955a86", "6a5cd909e1b1bc3f")


def _hashes(paths):
    return {name: sha256_file(ROOT / name) for name in paths}


def _case_paths(route_run: Path, artificial_input: Path, dev_public_root: Path):
    return {
        "artificial_permuted": (artificial_input, route_run / "artificial/artificial_permuted"),
        **{scene: (dev_public_root / f"{scene}.jsonl", route_run / "dev" / scene)
           for scene in SCENES[1:]},
    }


def prepare_registration(args) -> None:
    output = args.registration
    if output.exists():
        raise ValueError(f"Pre-registration already exists: {output}")
    route_registration_sha256 = sha256_file(args.route_registration)
    candidate_registration_sha256 = sha256_file(args.candidate_registration)
    route_reg = read_json(args.route_registration)
    candidate_reg = read_json(args.candidate_registration)
    candidate_audit_path = args.candidate_run / "audit.json"
    candidate_audit = read_json(candidate_audit_path)
    if (route_reg["status"] != "registered_before_execution"
            or candidate_reg["status"] != "registered_before_execution"
            or route_reg["run_id"] != args.route_run.name
            or candidate_reg["route_run_id"] != args.route_run.name
            or candidate_reg["route_registration_sha256"] != route_registration_sha256
            or candidate_reg["output"] != str(args.candidate_run)
            or candidate_audit["status"] != "passed"
            or candidate_audit["registration_sha256"] != candidate_registration_sha256):
        raise ValueError("Parent run registrations or output path do not match")
    if set(candidate_reg["selected_candidates"]) != set(SCENES):
        raise ValueError("Parent candidate registration must cover exactly the fixed four scenes")

    cases = {}
    for scene, (public_path, run_dir) in _case_paths(
            args.route_run, args.artificial_input, args.dev_public_root).items():
        candidate_record = candidate_reg["selected_candidates"][scene]
        candidate_path = args.candidate_run / f"{scene}.json"
        candidate_digest = candidate_audit["results_sha256"][scene]
        if sha256_file(candidate_path) != candidate_digest:
            raise ValueError(f"Parent exact candidate result changed: {scene}")
        candidate_result = read_json(candidate_path)
        if (candidate_result["candidate_sha256"] != candidate_record["candidate_sha256"]
                or candidate_result["input_sha256"] != candidate_reg["input_sha256"][scene]
                or candidate_result["incumbent_version"] != candidate_record["incumbent_version"]
                or candidate_result["attempt_id"] != candidate_record["attempt_id"]):
            raise ValueError(f"Parent exact candidate result does not match registration: {scene}")
        artifact_hashes = dict(candidate_record["artifact_sha256"])
        if (set(("checkpoint.json", "summary.json", "cells.jsonl", "candidates.json"))
                - artifact_hashes.keys()):
            raise ValueError(f"Parent route registration omitted a published artifact: {scene}")
        if any(sha256_file(run_dir / name) != digest for name, digest in artifact_hashes.items()):
            raise ValueError(f"Frozen route artifact changed before registration: {scene}")
        checkpoint = read_json(run_dir / "checkpoint.json")
        state = checkpoint["state"]
        for archive in state["archives"]:
            relative = Path(archive["file"])
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "epochs":
                raise ValueError("Archive must remain inside its scene epochs directory")
            archive_hash = sha256_file(run_dir / relative)
            if archive_hash != archive["sha256"]:
                raise ValueError(f"Frozen epoch changed before registration: {scene}")
            artifact_hashes[archive["file"]] = archive_hash
        cases[scene] = {
            "public_input": str(public_path),
            "input_sha256": candidate_reg["input_sha256"][scene],
            "route_run_relative": str(run_dir.relative_to(args.route_run)),
            "route_artifact_sha256": artifact_hashes,
            "candidate_result_relative": str(candidate_path.relative_to(args.candidate_run)),
            "candidate_result_sha256": candidate_digest,
            "expected_frontier_count": sum(not node["children"] for node in state["nodes"].values()),
            "expected_incumbent_mapping_columns": candidate_result["exact"]["mapping_columns"],
            "expected_incumbent_version": candidate_result["incumbent_version"],
        }

    sources = _hashes(SOURCE_PATHS)
    tests = _hashes(TEST_PATHS)
    registration = {
        "schema_version": "tca-exact-coverage-registration-v1",
        "status": "registered_before_execution",
        "registered_at": local_time(),
        "run_id": args.output.name,
        "purpose": "Independent structural replay of all current and archived route trees plus exact rational lower bounds on every current frontier leaf.",
        "plan": "技术实施方案_从零实现_完整版_20261117.md",
        "plan_sections": ["7.4", "10.1.1", "15.2"],
        "scope": "The same artificial input and three already registered dev parents; no solver/search, truth, calibration or test algorithm execution.",
        "route_run_id": args.route_run.name,
        "route_registration": str(args.route_registration),
        "route_registration_sha256": route_registration_sha256,
        "candidate_run_id": args.candidate_run.name,
        "candidate_registration": str(args.candidate_registration),
        "candidate_registration_sha256": candidate_registration_sha256,
        "candidate_audit": str(args.candidate_run / "audit.json"),
        "candidate_audit_sha256": sha256_file(candidate_audit_path),
        "route_source_hash": route_reg["source_hash"],
        "source_files": sources,
        "source_hash": canonical_hash(sources),
        "test_source_files": tests,
        "configuration": {"scale_bits": 32, "sqrt_bits": 192, "v_floor": 1e-24,
                           "zero_corner_sign_shortcut": True},
        "selected_inputs": cases,
        "pre_registration_checks": {
            "independent_structural_tests": 27,
            "actual_route_structural_smoke_scenes": 4,
            "artificial_leaf_corner_smoke_cells": 5,
            "truth_read": False,
        },
        "stopping_rule": "Any source, input or artifact mismatch; malformed coverage; exact bound failure; or incomplete frontier replay fails the audit. No pruning or certificate is emitted.",
        "output": str(args.output),
        "association_solver_runs": 0,
        "truth_read": False,
        "calibration_or_test_algorithm_runs": 0,
        "interval_certified": False,
        "coverage_closed": False,
        "confirmed_match": False,
        "pruning": False,
        "limitations": [
            "Historical route cell bounds are prototype float64 and do not prune; this audit separately computes exact current-leaf bounds.",
            "A zero-cost local relaxation witness proves only that a per-cell lower bound is zero, not that one pose jointly realizes all matched residual zeros.",
            "Even a complete positive numerical lower-bound gap would not establish physical identity or calibrated confirmation.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, registration)
    print(f"registered {output} source_hash={registration['source_hash']}", flush=True)


def _validate_registration(args, reg, route_reg, candidate_reg):
    if (reg["status"] != "registered_before_execution" or reg["run_id"] != args.output.name
            or reg["route_run_id"] != args.route_run.name
            or reg["candidate_run_id"] != args.candidate_run.name):
        raise ValueError("Execution differs from the preregistered run identity")
    if (sha256_file(args.route_registration) != reg["route_registration_sha256"]
            or sha256_file(args.candidate_registration) != reg["candidate_registration_sha256"]
            or sha256_file(args.candidate_run / "audit.json") != reg["candidate_audit_sha256"]
            or route_reg["source_hash"] != reg["route_source_hash"]):
        raise ValueError("Parent registration or route source hash changed")
    sources = _hashes(SOURCE_PATHS)
    tests = _hashes(TEST_PATHS)
    if (sources != reg["source_files"] or canonical_hash(sources) != reg["source_hash"]
            or tests != reg["test_source_files"]):
        raise ValueError("Audit sources/tests differ from the preregistration")
    if (candidate_reg["route_registration_sha256"] != reg["route_registration_sha256"]
            or set(reg["selected_inputs"]) != set(SCENES)):
        raise ValueError("Candidate registration lineage or scene set differs")
    if reg["configuration"] != {"scale_bits": 32, "sqrt_bits": 192, "v_floor": 1e-24,
                                 "zero_corner_sign_shortcut": True}:
        raise ValueError("Unsupported or changed exact replay configuration")
    for scene, selected in reg["selected_inputs"].items():
        if (selected["input_sha256"] != route_reg["input_sha256"][scene]
                or selected["input_sha256"] != candidate_reg["input_sha256"][scene]):
            raise ValueError("Selected input differs from the parent registrations")
    return sources, tests


def run_audit(args):
    registration_sha256 = sha256_file(args.registration)
    route_registration_sha256 = sha256_file(args.route_registration)
    candidate_registration_sha256 = sha256_file(args.candidate_registration)
    reg = read_json(args.registration)
    route_reg = read_json(args.route_registration)
    candidate_reg = read_json(args.candidate_registration)
    sources, tests = _validate_registration(args, reg, route_reg, candidate_reg)
    output = prepare_output(args.output)
    started = time.monotonic()
    scene_reports = []
    try:
        for scene in SCENES:
            selected = reg["selected_inputs"][scene]
            public_path = Path(selected["public_input"])
            run_dir = args.route_run / selected["route_run_relative"]
            route = verify_route_checkpoint(
                run_dir,
                expected_input_sha256=selected["input_sha256"],
                expected_source_hash=reg["route_source_hash"],
                expected_artifact_hashes=selected["route_artifact_sha256"],
            )
            current = route["current_tree"]
            if (current["frontier_count"] != selected["expected_frontier_count"]
                    or route["incumbent_mapping"] != tuple(selected["expected_incumbent_mapping_columns"])
                    or route["summary"]["incumbent_version"] != selected["expected_incumbent_version"]):
                raise ValueError(f"Frozen current frontier/incumbent differs from registration: {scene}")
            candidate_path = args.candidate_run / selected["candidate_result_relative"]
            if sha256_file(candidate_path) != selected["candidate_result_sha256"]:
                raise ValueError(f"Frozen exact candidate evidence changed: {scene}")
            candidate = read_json(candidate_path)
            if (candidate["exact"]["status"] != "passed"
                    or candidate["exact"]["feasible_upper_bound_proved"] is not True
                    or candidate["exact"]["interval_certified"] is not False
                    or candidate["exact"]["confirmed_match"] is not False
                    or candidate["candidate_sha256"] != canonical_hash(route["incumbent_candidate"])
                    or candidate["exact"]["mapping_columns"] != list(route["incumbent_mapping"])
                    or candidate["incumbent_version"] != route["summary"]["incumbent_version"]
                    or candidate["input_sha256"] != selected["input_sha256"]):
                raise ValueError(f"Candidate replay is not for the final route incumbent: {scene}")
            scene_data = DyadicPublicScene(
                public_path, expected_input_sha256=selected["input_sha256"],
                sqrt_bits=reg["configuration"]["sqrt_bits"])
            ledger_path = output / f"{scene}_frontier.jsonl"
            replay_started = time.monotonic()
            minimum_comp = None
            minimum_ordinary = None
            zero_shortcuts = fallback_replays = positive_competition = 0
            frontier_ids = current["coverage_frontier_ids"]
            with ledger_path.open("w", encoding="utf-8") as ledger:
                for index, cell_id in enumerate(frontier_ids, 1):
                    cell = route["checkpoint"]["state"]["nodes"][cell_id]
                    replay = replay_leaf_bound(
                        scene_data, public_path, cell, route["incumbent_mapping"],
                        scale_bits=reg["configuration"]["scale_bits"],
                        v_floor=reg["configuration"]["v_floor"],
                        sqrt_bits=reg["configuration"]["sqrt_bits"],
                        expected_input_sha256=selected["input_sha256"],
                    )
                    comp = replay["competition_lower_integer"]
                    ordinary = replay["ordinary_lower_integer"]
                    if comp is not None:
                        minimum_comp = comp if minimum_comp is None else min(minimum_comp, comp)
                    if ordinary is not None:
                        minimum_ordinary = ordinary if minimum_ordinary is None else min(minimum_ordinary, ordinary)
                    zero_shortcuts += replay["method"] == "exact_corner_zero_witness"
                    fallback_replays += replay["method"] == "full_rational_bernstein_replay"
                    positive_competition += comp > 0
                    ledger.write(json.dumps(replay, ensure_ascii=False, allow_nan=False,
                                            separators=(",", ":")) + "\n")
                    if index % 64 == 0:
                        ledger.flush()
                        print(f"frontier_progress {scene} {index}/{len(frontier_ids)}", flush=True)
                ledger.flush()
            if hashlib.sha256(public_path.read_bytes()).hexdigest() != selected["input_sha256"]:
                raise ValueError(f"Public input changed during the frontier replay: {scene}")
            ledger_sha256 = sha256_file(ledger_path)
            if (zero_shortcuts + fallback_replays != len(frontier_ids)
                    or minimum_comp is None or minimum_ordinary is None):
                raise ValueError(f"Frontier replay did not produce all assignment lower bounds: {scene}")
            upper = candidate["exact"]["J_interval"]["upper"]
            comp_lower = {"numerator": str(minimum_comp),
                          "denominator": str(1 << reg["configuration"]["scale_bits"])}
            gap_lower = (Fraction(minimum_comp, 1 << reg["configuration"]["scale_bits"])
                         - Fraction(int(upper["numerator"]), int(upper["denominator"])))
            comp_upper_gap = (minimum_comp / (1 << reg["configuration"]["scale_bits"])
                              - candidate["exact"]["J_interval"]["float_upper"])
            report = {
                "scene_id": scene, "input_sha256": selected["input_sha256"],
                "current_coverage_tree_verified": current["coverage_tree_verified"],
                "current_frontier_count": len(frontier_ids),
                "archived_tree_count_structurally_verified": len(route["archived_trees"]),
                "all_epoch_tree_count_structurally_verified": route["all_epoch_tree_count"],
                "all_epoch_node_count_structurally_verified": route["all_epoch_node_count"],
                "current_frontier_all_leaves_replayed": True,
                "current_tree": current,
                "archived_trees": route["archived_trees"],
                "zero_corner_witness_cells": zero_shortcuts,
                "full_rational_fallback_cells": fallback_replays,
                "positive_competition_lower_cells": positive_competition,
                "minimum_current_leaf_competition_lower_integer": minimum_comp,
                "minimum_current_leaf_competition_lower_exact": comp_lower,
                "minimum_current_leaf_ordinary_lower_integer": minimum_ordinary,
                "minimum_current_leaf_competition_lower_minus_candidate_upper_diagnostic": comp_upper_gap,
                "candidate_exact_upper": upper,
                "competition_gap_lower_exact": {"numerator": str(gap_lower.numerator),
                                                "denominator": str(gap_lower.denominator)},
                "frontier_ledger": ledger_path.name,
                "frontier_ledger_sha256": ledger_sha256,
                "elapsed_seconds": time.monotonic() - replay_started,
                "interval_certified": False, "coverage_closed": False,
                "confirmed_match": False, "pruning": False,
            }
            write_json(output / f"{scene}.json", report)
            scene_reports.append(report)
            print(f"exact_coverage_scene_passed {scene} leaves={len(frontier_ids)} "
                  f"zero={zero_shortcuts} fallback={fallback_replays} "
                  f"global_comp_lower={minimum_comp}/2^{reg['configuration']['scale_bits']}",
                  flush=True)

        if (_hashes(SOURCE_PATHS) != sources or _hashes(TEST_PATHS) != tests
                or sha256_file(args.registration) != registration_sha256
                or sha256_file(args.route_registration) != route_registration_sha256
                or sha256_file(args.candidate_registration) != candidate_registration_sha256):
            raise ValueError("Source, tests or registration changed during audit")
        for scene, selected in reg["selected_inputs"].items():
            run_dir = args.route_run / selected["route_run_relative"]
            if (sha256_file(Path(selected["public_input"])) != selected["input_sha256"]
                    or sha256_file(args.candidate_run / selected["candidate_result_relative"])
                    != selected["candidate_result_sha256"]
                    or any(sha256_file(run_dir / name) != digest
                           for name, digest in selected["route_artifact_sha256"].items())):
                raise ValueError(f"Frozen evidence changed during audit: {scene}")
        report = {
            "schema_version": "tca-exact-coverage-audit-v1", "status": "passed",
            "recorded_at": local_time(), "registration_sha256": registration_sha256,
            "route_registration_sha256": route_registration_sha256,
            "candidate_registration_sha256": candidate_registration_sha256,
            "source_hash": reg["source_hash"], "source_files": sources,
            "test_source_files": tests, "configuration": reg["configuration"],
            "scene_count": len(scene_reports),
            "current_frontier_leaf_count": sum(row["current_frontier_count"] for row in scene_reports),
            "current_frontier_leaf_replays": sum(row["current_frontier_count"] for row in scene_reports),
            "archived_tree_count": sum(row["archived_tree_count_structurally_verified"] for row in scene_reports),
            "all_epoch_tree_count": sum(row["all_epoch_tree_count_structurally_verified"] for row in scene_reports),
            "all_epoch_node_count": sum(row["all_epoch_node_count_structurally_verified"] for row in scene_reports),
            "zero_corner_witness_cells": sum(row["zero_corner_witness_cells"] for row in scene_reports),
            "full_rational_fallback_cells": sum(row["full_rational_fallback_cells"] for row in scene_reports),
            "positive_competition_lower_cells": sum(row["positive_competition_lower_cells"] for row in scene_reports),
            "scenes": {row["scene_id"]: row for row in scene_reports},
            "all_inputs_and_frozen_artifact_hashes_matched": True,
            "all_current_coverage_trees_verified": True,
            "all_historical_epoch_trees_structurally_verified": True,
            "all_current_frontier_leaves_replayed": True,
            "global_competition_lower_bounds_exact": True,
            "association_solver_runs": 0, "truth_read": False,
            "calibration_or_test_algorithm_runs": 0,
            "interval_certified": False, "coverage_closed": False,
            "confirmed_match": False, "pruning": False,
            "scope": "Every current frontier leaf has an exact rational local bound; archived route epochs were structurally checked only. Global lower bound is the minimum current-leaf competition lower bound.",
            "elapsed_seconds": time.monotonic() - started,
            "results_sha256": {row["scene_id"]: sha256_file(output / f"{row['scene_id']}.json")
                               for row in scene_reports},
            "frontier_ledger_sha256": {row["scene_id"]: row["frontier_ledger_sha256"]
                                       for row in scene_reports},
        }
        write_json(output / "audit.json", report)
        print(f"exact_coverage_audit_passed scenes={len(scene_reports)} "
              f"leaves={report['current_frontier_leaf_replays']} "
              f"seconds={report['elapsed_seconds']}", flush=True)
    except BaseException as exc:
        write_json(output / "failure.json", {
            "status": "failed", "recorded_at": local_time(),
            "error_type": type(exc).__name__, "error": str(exc),
            "completed_scenes": [row["scene_id"] for row in scene_reports],
            "interval_certified": False, "confirmed_match": False,
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route-run", type=Path, required=True)
    parser.add_argument("--route-registration", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--candidate-registration", type=Path, required=True)
    parser.add_argument("--artificial-input", type=Path, required=True)
    parser.add_argument("--dev-public-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--prepare-registration", action="store_true")
    args = parser.parse_args()
    if args.prepare_registration:
        prepare_registration(args)
    else:
        run_audit(args)


if __name__ == "__main__":
    main()
