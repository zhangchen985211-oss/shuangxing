#!/usr/bin/env python3
"""Register, run, and audit a synthetic-only TCA zero-bound queue probe."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import importlib.metadata
import json
import os
import platform
from pathlib import Path

from dualstar.evaluation.exact_candidate_replay import propose_quaternion, replay_candidate
from dualstar.evaluation.exact_coverage_replay import (
    DyadicPublicScene, replay_leaf_bound, verify_route_checkpoint,
)
from dualstar.runner import _solver_sources
from dualstar.search.session import NumericSearchConfig, search_numeric
from dualstar.utils import canonical_hash, local_time, read_json, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261118_tca_zero_depth_v1"
PUBLIC = ROOT / "runs/artificial_g0_input2/public/solver_input/artificial_permuted.jsonl"
PUBLIC_SHA = "42ccab81758b6c10ed8fffb6d2460bad54830c7be8c883cd35e8b4fc4572abb6"
REGISTRATION = ROOT / "reports/20261118_tca_zero_depth_v1_registration.json"
OUTPUT = ROOT / "runs" / RUN_ID
SPLIT_STEPS = (31, 41)
TOTAL_STEPS = sum(SPLIT_STEPS)
SQRT_BITS = 192
ARMS = {"baseline": 0, "depth_probe": 8}
MODES = ("whole", "resumed")


def _workspace_files() -> dict[str, str]:
    paths = sorted((ROOT / "dualstar_assoc/dualstar").rglob("*.py"))
    paths.extend((Path(__file__).resolve(), ROOT / "scripts/run_tca_supervised.py"))
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def _tests() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256_file(path)
            for path in sorted((ROOT / "dualstar_assoc/tests").glob("test_*.py"))}


def _config(stride: int) -> NumericSearchConfig:
    return NumericSearchConfig(
        max_seconds=60., max_nodes=256, min_halfwidth=2.**-8,
        initial_mapping_limit=1, max_new_mapping_refines=1,
        initial_budget_fraction=.20, refine_depth_stride=5,
        zero_bound_depth_stride=stride, seed=20261118, five_point_subsets=0,
        max_nfev=20, checkpoint_every=8,
    )


def _contract():
    if sha256_file(PUBLIC) != PUBLIC_SHA:
        raise ValueError("Expected the frozen artificial public input")
    files, tests = _workspace_files(), _tests()
    configs = {name: asdict(_config(stride)) for name, stride in ARMS.items()}
    differing_keys = {key for key, value in configs["baseline"].items()
                      if value != configs["depth_probe"][key]}
    if differing_keys != {"zero_bound_depth_stride"}:
        raise ValueError("Only the registered scheduling parameter may differ")
    return {
        "schema_version": "tca-zero-depth-registration-v1",
        "status": "registered_before_execution",
        "run_id": RUN_ID,
        "scope": "One artificial public-input fixture only; compare default queue order with an opt-in periodic deeper-first tie-break on evaluated zero-bound cells. Fixed operation count; no performance claim or dev evaluation.",
        "public_input": str(PUBLIC.relative_to(ROOT)),
        "public_input_sha256": PUBLIC_SHA,
        "declared_role": "artificial_development_only",
        "source_files": files, "source_hash": canonical_hash(files),
        "solver_source_hash": canonical_hash(_solver_sources()),
        "test_source_files": tests, "test_source_hash": canonical_hash(tests),
        "environment": {
            "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "scipy", "opencv-python-headless", "threadpoolctl", "psutil")},
            "thread_env": {key: os.environ.get(key) for key in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        },
        "paired_arms": configs,
        "operation_budget": {
            "total_node_operations_per_session": TOTAL_STEPS,
            "max_total_created_nodes_including_epochs": 256,
            "search_soft_wall_budget_seconds": 60.,
            "search_rss_limit_mib": _config(0).max_rss_mib,
            "checkpoint_interval_steps": 8,
            "exact_replay_sqrt_bits": SQRT_BITS,
            "resume_contract": "Compare uninterrupted 72 steps against a 31-step pause plus 41-step resume for each arm.",
        },
        "predeclared_metrics": ["selected-cell trace identity across resume", "depth probe selections",
                                "created/frontier node counts", "frontier/selection depths and minimum frontier halfwidth",
                                "selected roots", "independent endpoint replay of current and archived trees",
                                "numeric zero-bound and unevaluated leaf counts",
                                "exact candidate upper bound, all-current-leaf competition floor and gap"],
        "acceptance": ["one configuration field differs between paired arms",
                       "each final state has exactly 72 completed node operations",
                       "pause/resume selection trace equals uninterrupted trace for each arm",
                       "every current and archived tree independently replays all roots and closed splits with no pruned/proven nodes",
                       "both strategies select all 24 roots and retain coverage",
                       "the optional policy counts only actual changes; a zero count means no observed effect",
                       "stop before any dev expansion if no useful improvement in the exact global floor or gap",
                       "no dev/calibration/test input, ground truth, pruning, or confirmation"],
        "association_solver_runs": 4,
        "search_entry_calls_including_resume": 6,
        "dev_association_solver_runs": 0,
        "calibration_or_test_algorithm_runs": 0,
        "truth_read": False, "pilot32_started": False,
        "tca_policy": "STOP_BEFORE_PILOT32",
    }


def prepare():
    if not PUBLIC.is_file() or OUTPUT.exists() or REGISTRATION.exists():
        raise ValueError("Expected the fixed artificial input and new run/registration paths")
    registration = {**_contract(), "registered_at": local_time()}
    write_json(REGISTRATION, registration)
    return registration


def _depth_histogram(depths):
    result = {}
    for depth in depths:
        result[str(depth)] = result.get(str(depth), 0) + 1
    return dict(sorted(result.items(), key=lambda row: int(row[0])))


def _fraction_record(value: Fraction) -> dict:
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def _exact_frontier(output: Path, route: dict, config: NumericSearchConfig) -> dict:
    candidate = route["incumbent_candidate"]
    pose = candidate["pose"]
    replay = replay_candidate(PUBLIC, candidate["mapping_ids"], propose_quaternion(pose["R"]), pose["t"],
                              v_floor=config.v_floor, sqrt_bits=SQRT_BITS, expected_input_sha256=PUBLIC_SHA)
    if (not replay["positive_depth_proved"]
            or replay["mapping_columns"] != list(route["incumbent_mapping"])):
        raise ValueError("Exact candidate replay did not retain IDs and prove positive depth")
    write_json(output / "exact_candidate.json", replay)
    frontier = route["current_tree"]["coverage_frontier_ids"]
    nodes = route["checkpoint"]["state"]["nodes"]
    scene = DyadicPublicScene(PUBLIC, expected_input_sha256=PUBLIC_SHA, sqrt_bits=SQRT_BITS)
    methods: dict[str, int] = {}
    costs = []
    with (output / "exact_frontier.jsonl").open("x", encoding="utf-8") as handle:
        for cell in frontier:
            row = replay_leaf_bound(scene, PUBLIC, nodes[cell], route["incumbent_mapping"],
                                    scale_bits=config.scale_bits, v_floor=config.v_floor,
                                    sqrt_bits=SQRT_BITS, expected_input_sha256=PUBLIC_SHA)
            handle.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            methods[row["method"]] = methods.get(row["method"], 0) + 1
            costs.append(row["competition_lower_integer"])
    upper = replay["J_interval"]["upper"]
    gap = Fraction(min(costs), 1 << config.scale_bits) - Fraction(int(upper["numerator"]), int(upper["denominator"]))
    return {
        "minimum_competition_lower_integer": min(costs), "scale_bits": config.scale_bits,
        "candidate_upper_exact": upper, "gap_lower_exact": _fraction_record(gap),
        "positive_gap": gap > 0, "leaf_count": len(costs),
        "positive_leaf_count": sum(cost > 0 for cost in costs), "methods": methods,
        "candidate_replay_sha256": sha256_file(output / "exact_candidate.json"),
        "frontier_replay_sha256": sha256_file(output / "exact_frontier.jsonl"),
    }


def _one_arm(arm: str, mode: str, registration: dict, *, traces: dict) -> dict:
    name = f"{arm}_{mode}"
    task_sha = canonical_hash({"opaque_id": PUBLIC.stem, "input_sha256": PUBLIC_SHA})
    output = OUTPUT / name
    config = NumericSearchConfig(**registration["paired_arms"][arm])
    first = None

    from dualstar.search import session as session_module
    original_step = session_module._Session.step

    def traced_step(instance, node):
        traces[name].append({
            "prior_steps": instance.state["steps"], "cell_id": node["cell_id"], "depth": node["depth"],
            "incumbent_version": node["incumbent_version"],
            "root_id": f"r{node['rotation_chart']}_t{node['translation_axis']}_{node['translation_sign']:+d}",
        })
        return original_step(instance, node)

    session_module._Session.step = traced_step
    try:
        if mode == "whole":
            final = search_numeric(PUBLIC, output, config=config, task_sha256=task_sha,
                                   stop_after_steps=TOTAL_STEPS)
        else:
            first = search_numeric(PUBLIC, output, config=config, task_sha256=task_sha,
                                   stop_after_steps=SPLIT_STEPS[0])
            if first["stop_reason"] != "step_pause":
                raise AssertionError(f"Unexpected first pause reason: {first['stop_reason']}")
            final = search_numeric(PUBLIC, output, config=config, task_sha256=task_sha,
                                   resume=True, stop_after_steps=SPLIT_STEPS[1])
    finally:
        session_module._Session.step = original_step

    checkpoint = read_json(output / "checkpoint.json")
    state = checkpoint["state"]
    if checkpoint["semantic"]["config"] != asdict(config):
        raise AssertionError("Saved config differs from registration arm")
    artifact_names = ["checkpoint.json", "summary.json", "cells.jsonl", "candidates.json"]
    artifact_names += [row["file"] for row in state["archives"]]
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in artifact_names):
        raise ValueError("Invalid route artifact path")
    hashes = {name: sha256_file(output / name) for name in artifact_names}
    route = verify_route_checkpoint(output, expected_input_sha256=PUBLIC_SHA,
                                    expected_source_hash=registration["solver_source_hash"],
                                    expected_artifact_hashes=hashes)
    coverage = route["current_tree"]
    if state["steps"] != TOTAL_STEPS or final["stop_reason"] != "step_pause":
        raise AssertionError("Operation budget or terminal state differs from registration")
    if final["confirmed_match"] or final["pruned_count"] or final["proven_count"]:
        raise AssertionError("Numeric search overclaimed confirmation or removed cells")
    if first is not None and first["confirmed_match"]:
        raise AssertionError("Interrupted first segment overclaimed confirmation")

    nodes = state["nodes"]
    trace = traces[name]
    if [row["prior_steps"] for row in trace] != list(range(TOTAL_STEPS)):
        raise AssertionError("Observed selections do not reconcile with completed steps")
    selected_roots = {row["root_id"] for row in trace}
    if len(selected_roots) != coverage["root_count"]:
        raise AssertionError("Fixed-budget trace did not visit all covered roots")
    frontier = coverage["coverage_frontier_ids"]
    evaluated_zero = sum(nodes[cell]["bound_status"] == "numerical_bound_only"
                         and nodes[cell]["lower_comp_integer"] == 0 for cell in frontier)
    return {
        "arm": arm, "mode": mode, "stride": config.zero_bound_depth_stride, "split_first_summary": first,
        "final_summary": final,
        "selection_trace_sha256": canonical_hash(trace),
        "selection_trace_count": len(trace),
        "selected_depth_histogram": _depth_histogram(row["depth"] for row in trace),
        "frontier_depth_histogram": _depth_histogram(nodes[cell]["depth"] for cell in frontier),
        "frontier_min_max_halfwidth": min(max((hi - lo)/2 for lo, hi in
                                             zip(nodes[cell]["lower"], nodes[cell]["upper"])) for cell in frontier),
        "selected_root_count": len(selected_roots), "selected_root_ids": sorted(selected_roots),
        "registered_root_count": coverage["root_count"], "frontier_zero_bound_count": evaluated_zero,
        "depth_probe_selections": state["zero_bound_depth_probe_count"],
        "coverage_replay": coverage, "archived_tree_replays": route["archived_trees"],
        "all_epoch_tree_count": route["all_epoch_tree_count"], "all_epoch_node_count": route["all_epoch_node_count"],
        "search_artifact_sha256": hashes, "exact_replay": _exact_frontier(output, route, config),
    }


def run():
    registration = read_json(REGISTRATION)
    if (not registration.get("registered_at") or OUTPUT.exists()
            or {key: value for key, value in registration.items() if key != "registered_at"} != _contract()):
        raise ValueError("Registration, input, source/test hashes, or output path mismatch")
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT / "run_meta.json", {
        "status": "running", "recorded_at": local_time(), "registration": str(REGISTRATION.relative_to(ROOT)),
        "registration_sha256": sha256_file(REGISTRATION), "source_hash": registration["source_hash"],
        "input_sha256": registration["public_input_sha256"], "truth_read": False,
    })
    traces = {f"{arm}_{mode}": [] for arm in ARMS for mode in MODES}
    try:
        by_arm = {arm: [_one_arm(arm, mode, registration, traces=traces) for mode in MODES] for arm in ARMS}
        cases = [row for pair in by_arm.values() for row in pair]
        for arm, pair in by_arm.items():
            first, second = pair
            if (first["selection_trace_sha256"] != second["selection_trace_sha256"]
                    or first["depth_probe_selections"] != second["depth_probe_selections"]
                    or first["exact_replay"] != second["exact_replay"]):
                raise AssertionError(f"Pause/resume changed the selected cells, counter or exact evidence for {arm}")
            first["resume_trace_equivalent_to_uninterrupted"] = True
            second["resume_trace_equivalent_to_uninterrupted"] = True
        baseline = by_arm["baseline"][0]
        candidate = by_arm["depth_probe"][0]
        changed = baseline["selection_trace_sha256"] != candidate["selection_trace_sha256"]
        if baseline["depth_probe_selections"] or changed != (candidate["depth_probe_selections"] > 0):
            raise AssertionError("Observed trace difference does not reconcile with depth probe counts")
        base_bound, new_bound = baseline["exact_replay"], candidate["exact_replay"]
        if sha256_file(PUBLIC) != PUBLIC_SHA or _contract()["source_hash"] != registration["source_hash"]:
            raise ValueError("Input or source changed during the comparison")
        audit = {
            "schema_version": "tca-zero-depth-audit-v1", "status": "passed",
            "recorded_at": local_time(), "registration_sha256": sha256_file(REGISTRATION),
            "source_hash": registration["source_hash"], "input_sha256": registration["public_input_sha256"],
            "runs": cases, "paired_settings_equal_except_stride": True,
            "comparison": {
                "baseline_vs_depth_probe_trace_differs": changed,
                "baseline_selected_depth_sum": sum(int(depth)*count for depth, count in baseline["selected_depth_histogram"].items()),
                "depth_probe_selected_depth_sum": sum(int(depth)*count for depth, count in candidate["selected_depth_histogram"].items()),
                "baseline_probe_selections": baseline["depth_probe_selections"],
                "depth_probe_selections": candidate["depth_probe_selections"],
                "baseline_exact_competition_lower_integer": base_bound["minimum_competition_lower_integer"],
                "depth_probe_exact_competition_lower_integer": new_bound["minimum_competition_lower_integer"],
                "baseline_exact_gap_lower": base_bound["gap_lower_exact"],
                "depth_probe_exact_gap_lower": new_bound["gap_lower_exact"],
                "positive_exact_gap_with_depth_probe": new_bound["positive_gap"],
            },
            "root_coverage_complete": all(row["registered_root_count"] == 24 for row in cases),
            "all_trees_replayed": all(row["coverage_replay"]["coverage_tree_verified"] for row in cases),
            "pruned_count": 0, "proven_count": 0, "confirmed_match": False,
            "interval_certified": False, "formal_bound_validity_established": False,
            "truth_read": False, "calibration_or_test_algorithm_runs": 0,
            "association_solver_runs": 4, "search_entry_calls_including_resume": 6, "dev_association_solver_runs": 0,
            "pilot32_started": False, "tca_policy": "STOP_BEFORE_PILOT32",
            "conclusion_scope": "One artificial fixture, 72 search operations per session, exact replay outside the search budget. Queue integrity and resume determinism only; no end-to-end time or dev generalization claim.",
        }
        write_json(OUTPUT / "selection_traces.json", traces)
        audit["selection_traces_sha256"] = sha256_file(OUTPUT / "selection_traces.json")
        write_json(OUTPUT / "audit.json", audit)
        write_json(OUTPUT / "run_meta.json", {
            "status": "completed", "recorded_at": local_time(),
            "registration": str(REGISTRATION.relative_to(ROOT)),
            "registration_sha256": sha256_file(REGISTRATION), "audit_sha256": sha256_file(OUTPUT / "audit.json"),
            "source_hash": registration["source_hash"], "input_sha256": registration["public_input_sha256"],
            "truth_read": False,
        })
        return audit
    except BaseException as exc:
        write_json(OUTPUT / "failure.json", {"status": "failed", "recorded_at": local_time(),
                                               "error_type": type(exc).__name__, "error": str(exc),
                                               "truth_read": False})
        write_json(OUTPUT / "run_meta.json", {"status": "failed", "failure_sha256": sha256_file(OUTPUT / "failure.json")})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    args = parser.parse_args()
    result = prepare() if args.mode == "prepare" else run()
    print(json.dumps({
        "status": result["status"], "registration": str(REGISTRATION.relative_to(ROOT)),
        "registration_sha256": sha256_file(REGISTRATION), "input_sha256": PUBLIC_SHA,
        **({"audit": str((OUTPUT / "audit.json").relative_to(ROOT)), "comparison": result["comparison"]}
           if args.mode == "run" else {}),
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
