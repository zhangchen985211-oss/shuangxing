#!/usr/bin/env python3
"""Pre-register a bounded public-input halfwidth scan before the 32-scene gate."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import re
import time

from dualstar.evaluation.exact_bound_replay import replay_cell_lower_bound
from dualstar.evaluation.exact_coverage_replay import read_json, read_jsonl, sha256_file
from dualstar.search.pose_charts import root_cells, split_cell
from dualstar.utils import local_time, write_json


ROOT = Path(__file__).resolve().parents[1]
EXPONENTS = (8, 10, 12)
SCENES = ("artificial_permuted", "061f0a8a68cf59d3", "3f07a7f2ce955a86", "6a5cd909e1b1bc3f")
LIMITS = dict(wall_time_s=60., verify_reserve_s=10., max_rss_mib=2048., max_nodes=1024)
FLAGS = dict(interval_certified=False, coverage_closed=False, confirmed_match=False, pruning=False)
PARENT = ROOT / "reports/20261118_tca_quality_v1_registration.json"
QUALITY = ROOT / "runs/20261118_tca_quality_v1/audit.json"


def _runner():
    spec = importlib.util.spec_from_file_location("depth_supervised_runner", ROOT / "scripts/run_tca_supervised.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fraction(value):
    return Fraction(int(value["numerator"]), int(value["denominator"]))


def candidate_path_cells(pose, exponents=EXPONENTS):
    """Diagnostic path near a frozen fitted pose, never a global search seed."""
    if not exponents or any(type(d) is not int or not 1 <= d <= 20 for d in exponents):
        raise ValueError("Expected integer halfwidth exponents in [1,20]")
    q, t = (tuple(map(Fraction, pose[key])) for key in ("q_bar", "t_bar"))
    chart = max(range(4), key=lambda i: abs(q[i]))
    axis = max(range(3), key=lambda i: abs(t[i]))
    sign = 1 if t[axis] > 0 else -1
    coordinates = ([q[i]/q[chart] for i in range(4) if i != chart]
                   + [t[i]/abs(t[axis]) for i in range(3) if i != axis])
    cell = next(cell for cell in root_cells() if
                (cell.rotation_chart, cell.translation_axis, cell.translation_sign) == (chart, axis, sign))
    result = {}
    for depth in range(max(exponents) * 5 + 1):
        for exponent in exponents:
            if depth == exponent * 5:
                result[exponent] = cell
        if depth == max(exponents) * 5:
            break
        children = split_cell(cell)
        if children is None:
            raise ValueError("Diagnostic path could not be bisected")
        cell = next(child for child in children if all(
            Fraction(lo) <= value <= Fraction(hi) for lo, value, hi in zip(child.lower, coordinates, child.upper)))
    return result


def _sources(runner):
    return {**runner._sources(), "scripts/audit_tca_depth.py": sha256_file(Path(__file__))}


def _verify_hashes(files, root=ROOT):
    for name, digest in files.items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")


def _batch_paths(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
        raise ValueError("Invalid run ID")
    return ROOT / "runs" / run_id, ROOT / "reports" / f"{run_id}_registration.json"


def _parents():
    parent, quality = read_json(PARENT), read_json(QUALITY)
    if (set(parent["selected_inputs"]) != set(SCENES) or quality["status"] != "passed"
            or quality["registration_sha256"] != sha256_file(PARENT)):
        raise ValueError("The fixed four-scene quality parent differs")
    selected = parent["selected_inputs"]
    for entry in selected.values():
        _verify_hashes({entry["public_input"]: entry["input_sha256"],
                        entry["candidate_result"]: entry["candidate_result_sha256"],
                        entry["coverage_result"]: entry["coverage_result_sha256"]})
    return selected


def prepare(run_id):
    output, registration = _batch_paths(run_id)
    if output.exists() or registration.exists():
        raise ValueError("Use a new run ID for the frozen diagnostic")
    runner, selected = _runner(), _parents()
    planned = []
    output.mkdir()
    for scene in SCENES:
        role = "artificial_development_only" if scene == SCENES[0] else "dev"
        for exponent in EXPONENTS:
            case = output / scene / f"h{exponent}"
            case_reg = output / "registrations" / f"{scene}_h{exponent}.json"
            runner.prepare_registration(ROOT / selected[scene]["public_input"], case, case_reg,
                                        min_halfwidth=2.**-exponent, declared_role=role, **LIMITS)
            planned.append(dict(scene_id=scene, declared_role=role, exponent=exponent,
                                output=str(case.relative_to(ROOT)), registration=str(case_reg.relative_to(ROOT)),
                                registration_sha256=sha256_file(case_reg)))
    record = dict(schema_version="tca-depth-registration-v1", status="registered_before_execution",
                  registered_at=local_time(), run_id=run_id, output=str(output.relative_to(ROOT)),
                  source_files=_sources(runner), test_source_files=runner._tests(),
                  quality_registration_sha256=sha256_file(PARENT), quality_audit_sha256=sha256_file(QUALITY),
                  selected_inputs=selected, exponents=EXPONENTS, limits=LIMITS, planned=planned,
                  planned_association_solver_runs=12, planned_dev_association_solver_runs=9,
                  candidate_path="Local cells around an existing fitted public-input candidate; never truth or global initialization.",
                  candidate_path_precision="Exact rational component ratios of the frozen binary64 pose; longest-side split, left child at a shared endpoint.",
                  timing="Each supervised receipt measures API entry through terminal publication; batch imports, local probes and report aggregation are separate evaluator costs.",
                  stop_condition="Run this finite 12-case grid once. If no positive global gap, do not start pilot32 or increase this batch's budget.",
                  truth_read=False, calibration_or_test_algorithm_runs=0, **FLAGS)
    write_json(registration, record)
    return record


def _local_probes(record, output):
    rows = []
    for scene in SCENES:
        source = record["selected_inputs"][scene]
        candidate = read_json(ROOT / source["candidate_result"])["exact"]
        upper = _fraction(candidate["J_interval"]["upper"])
        path = candidate_path_cells(candidate["pose_raw_binary64"])
        for exponent, cell in path.items():
            geometry = dict(cell_id=cell.cell_id, rotation_chart=cell.rotation_chart,
                            translation_axis=cell.translation_axis, translation_sign=cell.translation_sign,
                            lower=cell.lower.tolist(), upper=cell.upper.tolist(), depth=cell.depth)
            started = time.monotonic()
            exact = replay_cell_lower_bound(ROOT / source["public_input"], geometry,
                                           incumbent=candidate["mapping_columns"],
                                           expected_input_sha256=source["input_sha256"])
            elapsed = time.monotonic() - started
            lower = Fraction(exact["competition"]["integer_cost"], 1 << exact["scale_bits"])
            evidence = output / "local_probes" / f"{scene}_h{exponent}.json"
            write_json(evidence, dict(scene_id=scene, exponent=exponent, elapsed_seconds=elapsed,
                                      localization=record["candidate_path_precision"], exact=exact, **FLAGS))
            rows.append(dict(scene_id=scene, exponent=exponent, depth=cell.depth,
                             max_halfwidth=float(max(cell.halfwidth)),
                             zero_edge_fraction=1-exact["positive_edge_count"]/exact["n"]**2,
                             local_competition_lower=float(lower), frozen_candidate_upper=float(upper),
                             local_gap=float(lower-upper), elapsed_seconds=elapsed,
                             evidence=str(evidence.relative_to(ROOT)), evidence_sha256=sha256_file(evidence)))
    return rows


def summarize_case(case, receipt):
    terminal = read_json(case / "terminal.json")
    checkpoint = read_json(case / "search/checkpoint.json") if (case / "search/checkpoint.json").is_file() else None
    summary = read_json(case / "search/summary.json") if (case / "search/summary.json").is_file() else None
    result = dict(state=receipt["state"], reason=receipt["reason"], budget_met=receipt["budget_met"],
                  elapsed_through_terminal_s=receipt["elapsed_through_terminal_s"],
                  sampled_peak_rss_mib=terminal["sampled_peak_rss_mib"],
                  cleanup_complete=all(p.get("cleanup", {}).get("complete") is True
                                       for p in terminal["phases"].values()),
                  search_phase_seconds=terminal["phases"].get("search", {}).get("elapsed_s"),
                  replay_seconds=terminal["phases"].get("verify", {}).get("elapsed_s"),
                  search_stop_reason=summary["stop_reason"] if summary else "not_published",
                  nodes=summary["total_created_nodes"] if summary else None,
                  global_competition_lower=None, candidate_upper=None, gap=None, positive_gap=False,
                  verification_completed=terminal["verification"] is not None)
    if checkpoint:
        nodes = checkpoint["state"]["nodes"].values()
        frontier = [node for node in nodes if node["status"] != "split"]
        widths = [max((hi-lo)/2 for lo, hi in zip(node["lower"], node["upper"])) for node in frontier]
        target = checkpoint["semantic"]["config"]["min_halfwidth"]
        result.update(frontier_count=len(frontier), max_reached_depth=max(node["depth"] for node in nodes),
                      min_frontier_halfwidth=min(widths), target_halfwidth_reached=min(widths) <= target)
        depth_stats = {}
        n = checkpoint["state"]["n"]
        for node in nodes:
            stats = depth_stats.setdefault(node["depth"], dict(nodes=0, evaluated=0, zero_edges=0, bound_seconds=0.))
            stats["nodes"] += 1
            if node["bound_status"] == "numerical_bound_only":
                stats["evaluated"] += 1
                stats["zero_edges"] += n*n - node["combined_positive_edges"]
                stats["bound_seconds"] += node["bound_seconds"]
        for stats in depth_stats.values():
            total = stats["evaluated"] * n*n
            stats["numeric_zero_edge_fraction"] = stats["zero_edges"]/total if total else None
        result["current_checkpoint_numeric_depth_stats"] = depth_stats
    if summary:
        result.update(bound_seconds=summary["timing_seconds_cumulative"]["bound"],
                      ledger_io_seconds=summary["timing_seconds_cumulative"]["io"],
                      numeric_global_lower=summary["minimum_competing_lower_numerical_only"])
    if terminal["verification"]:
        verification = terminal["verification"]
        result["global_competition_lower"] = verification["minimum_competition_lower_integer"] / 2**verification["scale_bits"]
        quality = read_json(case / "verification/quality.json")
        if quality["candidate_replay"]["feasible_upper_bound_proved"]:
            result["candidate_upper"] = float(_fraction(quality["candidate_replay"]["J_interval"]["upper"]))
            gap = _fraction(verification["competition_gap_lower_exact"])
            result["gap"] = float(gap)
            result["positive_gap"] = receipt["budget_met"] and gap > 0
        ledger = read_jsonl(case / "verification/frontier.jsonl")
        n = quality["candidate_replay"]["n"]
        zeros = sum(n*n-item["exact"]["positive_edge_count"] if "exact" in item
                    else item["zero_corner_witness"]["zero_edge_count"] for item in ledger)
        result.update(zero_edge_fraction_lower=zeros/(len(ledger)*n*n),
                      zero_edge_fraction_is_lower_bound=any("exact" not in item for item in ledger),
                      positive_competition_leaves=sum(item["competition_lower_integer"] > 0 for item in ledger))
    return result


def run(run_id):
    output, registration = _batch_paths(run_id)
    record, runner = read_json(registration), _runner()
    if (record["status"] != "registered_before_execution" or record["run_id"] != run_id
            or record["output"] != str(output.relative_to(ROOT))
            or record["limits"] != LIMITS or record["exponents"] != list(EXPONENTS)
            or record["source_files"] != _sources(runner)
            or record["test_source_files"] != runner._tests() or _parents() != record["selected_inputs"]
            or record["quality_registration_sha256"] != sha256_file(PARENT)
            or record["quality_audit_sha256"] != sha256_file(QUALITY)):
        raise ValueError("Batch registration changed")
    if [(row["scene_id"], row["exponent"]) for row in record["planned"]] != [
            (scene, exponent) for scene in SCENES for exponent in EXPONENTS]:
        raise ValueError("Batch registration does not cover the fixed grid")
    if (output / "audit.json").exists() or (output / "cases.jsonl").exists():
        raise ValueError("This diagnostic batch has already started")
    _verify_hashes({row["registration"]: row["registration_sha256"] for row in record["planned"]})
    local = _local_probes(record, output)
    rows = []
    with (output / "cases.jsonl").open("x", encoding="utf-8") as handle:
        for planned in record["planned"]:
            public = ROOT / record["selected_inputs"][planned["scene_id"]]["public_input"]
            receipt = runner.run_supervised(public, ROOT / planned["output"],
                                            registration_path=ROOT / planned["registration"],
                                            min_halfwidth=2.**-planned["exponent"], **LIMITS)
            result = {**planned, **summarize_case(ROOT / planned["output"], receipt)}
            result["receipt_sha256"] = sha256_file(ROOT / planned["output"] / "receipt.json")
            result["terminal_sha256"] = receipt["terminal_sha256"]
            rows.append(result)
            handle.write(json.dumps(result, allow_nan=False) + "\n")
            handle.flush()
            print(json.dumps({key: result.get(key) for key in ("scene_id", "exponent", "state", "reason", "nodes", "max_reached_depth", "gap")}), flush=True)
            if result["reason"] not in {"QUALITY_THRESHOLDS_UNFROZEN", "TIMEOUT", "MEMORY_LIMIT",
                                        "NO_FEASIBLE_CANDIDATE", "POSITIVE_DEPTH_NOT_PROVED"} or not result["cleanup_complete"]:
                raise RuntimeError("Stopping diagnostic after a worker or cleanup failure")
    _verify_hashes(record["source_files"])
    _verify_hashes(record["test_source_files"])
    fields = list(dict.fromkeys(key for row in rows for key in row if key != "current_checkpoint_numeric_depth_stats"))
    with (output / "summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(schema_version="tca-depth-audit-v1", status="passed", recorded_at=local_time(),
                 registration_sha256=sha256_file(registration), source_files=record["source_files"],
                 test_source_files=record["test_source_files"], local_probes=local, cases=rows,
                 positive_global_gap_cases=sum(row["positive_gap"] for row in rows),
                 target_halfwidth_reached_cases=sum(row.get("target_halfwidth_reached", False) for row in rows),
                 policy="REVIEW_REMAINING_GATES" if any(row["positive_gap"] for row in rows) else "STOP_BEFORE_PILOT32",
                 cases_ledger_sha256=sha256_file(output / "cases.jsonl"), summary_sha256=sha256_file(output / "summary.csv"),
                 association_solver_runs=len(rows), dev_association_solver_runs=9,
                 calibration_or_test_algorithm_runs=0, truth_read=False, **FLAGS)
    write_json(output / "audit.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--prepare-registration", action="store_true")
    args = parser.parse_args()
    result = prepare(args.run_id) if args.prepare_registration else run(args.run_id)
    print(result["status"], flush=True)


if __name__ == "__main__":
    main()
