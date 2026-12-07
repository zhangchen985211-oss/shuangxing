"""Post-hoc paired audit of wedge pruning on the frozen artificial N5 trace."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

from dualstar.evaluation.f16_cell_replay import rotation_margin, vertex_enclosures
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_local_replay import _ray_in_a
from dualstar.evaluation.f16_search_replay import _pose_graph, checked_exclusions
from dualstar.f16_search_contract import read_vector
from dualstar.utils import canonical_hash, sha256_file
from f16_bound_matching_n5_20261122 import maximum_matching
from f16_bound_search_n5_contract_20261122 import load_n5_trials
from f16_bound_search_n5_replay_20261122 import ReplayN5, replay_n5
from f16_wedge_bracket_20261121 import bracket_wedge


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_wedge_n5_comparison_v1"
TRIAL_NAME = "n5_first_epoch_queue"
PARENT_SEARCH = Path("runs/20261122_f16_nested_bound_search_n5_v1") / TRIAL_NAME / "worker/draft/search.json"
REGISTRATION = Path("reports/20261122_f16_native_wedge_n5_comparison_v1_registration.json")
OUTPUT = Path("runs") / RUN_ID / "analysis.json"
METHOD = "f16-artificial-wedge-bound-posthoc-v1"


def _load_registration(root):
    path = root / REGISTRATION
    value = read_record(path)
    if (value.get("run_id"), value.get("method"), value.get("trial"), value.get("parent_search")) != (
            RUN_ID, METHOD, TRIAL_NAME, PARENT_SEARCH.as_posix()):
        raise ValueError("Unexpected paired wedge registration")
    for relative, expected in value["files"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"Registered source or parent changed: {relative}")
    return value


def _fraction_record(value):
    return [value.numerator, value.denominator]


def _negative_mix(grid_intervals):
    """Find a separating mixture of the two outward upper-dot rows.

    A certificate must be strictly negative on all three generators, even
    when both tangent dot products take their upper bounds. Minimize the
    convex piecewise-linear maximum over [0,1] at endpoints and crossings.
    """
    a, b = (tuple(pair[1] for pair in row) for row in grid_intervals)
    slopes = tuple(x - y for x, y in zip(a, b, strict=True))
    weights = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(3), 2):
        if slopes[i] != slopes[j]:
            weight = Fraction(b[j] - b[i], slopes[i] - slopes[j])
            if 0 < weight < 1:
                weights.add(weight)
    for weight in sorted(weights):
        if all(weight * x + (1 - weight) * y < 0 for x, y in zip(a, b, strict=True)):
            return weight
    return None


def _analyze_probe(trial, state, event):
    _, rotation_id, translation_id = event["action"]
    node = state.node(rotation_id, translation_id)
    q = read_vector(event["bound"]["quaternion_wxyz"], 4)
    margin = rotation_margin(node, q)
    eps_a = Fraction(trial.case.epsilon_rad)
    eps_b = eps_a + margin.halfwidth_upper_rad + margin.center_error_upper_rad

    leaf = state.active[rotation_id].sphere[translation_id]
    inherited = set(leaf.deleted | state.axis)
    separator_rows = checked_exclusions(trial.case, node, state.midpoints, event["bound"])
    separator_edges = {tuple(row["key"][1:]) for row in separator_rows}
    center_witnesses = set(_pose_graph(trial.case, node, state.midpoints, event["pose"]))
    certificates = []
    status_counts = Counter()

    if eps_b >= 1:
        status_counts["unsupported_rotation_radius"] = trial.case.shape[0] * trial.case.shape[1]
    else:
        vertices = vertex_enclosures(node["translation_vertices"], state.midpoints)
        bearings_b = tuple(_ray_in_a(q, b) for b in trial.case.bearing_b[0])
        for i, bearing_a in enumerate(trial.case.bearing_a[0]):
            for j, rotated_bearing in enumerate(bearings_b):
                result = bracket_wedge(bearing_a, rotated_bearing, vertices, eps_a, eps_b)
                status_counts[result["status"]] += 1
                if result["status"] == "disjoint":
                    weight = _negative_mix(result["dot_grid_intervals"])
                    if weight is None:
                        raise ValueError("Outward disjoint decision has no negative mixture certificate")
                    certificates.append({"edge": [i, j], "mix_weight": _fraction_record(weight)})

    wedge_edges = {tuple(certificate["edge"]) for certificate in certificates}
    if wedge_edges & center_witnesses:
        raise ValueError("The widened wedge excluded a finite witness at this pose")

    new_edges = wedge_edges - inherited - separator_edges
    baseline_deleted = inherited | separator_edges
    before = len(maximum_matching(trial.case.shape, state.full_graph - baseline_deleted))
    after = len(maximum_matching(trial.case.shape, state.full_graph - baseline_deleted - wedge_edges))
    if after > before:
        raise ValueError("Adding wedge exclusions increased the matching upper bound")

    covered_by_inherited = wedge_edges & inherited
    covered_by_separator = wedge_edges & separator_edges
    return {
        "action": event["action"],
        "cell_id": f"{rotation_id}:{translation_id}",
        "rotation_depth": len(rotation_id) - 1,
        "epsilon_b_rad": _fraction_record(eps_b),
        "status_counts": dict(sorted(status_counts.items())),
        "wedge_exclusion_certificates": certificates,
        "covered_by_inherited_or_axis": [list(edge) for edge in sorted(covered_by_inherited)],
        "covered_by_current_separator": [list(edge) for edge in sorted(covered_by_separator)],
        "new_edges": [list(edge) for edge in sorted(new_edges)],
        "center_witness_conflicts": [],
        "matching_upper_before": before,
        "matching_upper_after": after,
    }


def evaluate(root=ROOT):
    root = Path(root)
    registration = _load_registration(root)
    trials = load_n5_trials(root)
    trial = trials[TRIAL_NAME]
    if trial.case.mode != "first_epoch" or trial.case.shape != (5, 5) or trial.axis_control:
        raise ValueError("Only the registered first-epoch 5x5 artificial trial is supported")
    parent_path = root / PARENT_SEARCH
    artifact = read_record(parent_path)
    baseline_summary = replay_n5(trial, artifact)
    state = ReplayN5(trial)
    probe_rows = []
    status_counts = Counter()

    for event in artifact["evidence"]["events"]:
        if event["action"][0] == "probe":
            row = _analyze_probe(trial, state, event)
            probe_rows.append(row)
            status_counts.update(row["status_counts"])
        state.step(event)

    replayed_summary = state.summary()
    if canonical_hash(replayed_summary) != canonical_hash(baseline_summary):
        raise ValueError("Source N5 trace did not replay to its saved summary")

    new_edge_count = sum(len(row["new_edges"]) for row in probe_rows)
    improved_probe_count = sum(row["matching_upper_after"] < row["matching_upper_before"]
                               for row in probe_rows)
    if sum(status_counts.values()) != len(probe_rows) * 25:
        raise ValueError("Incomplete paired edge decisions")
    result = {
        "run_id": RUN_ID,
        "status": "PASS_ARTIFICIAL_WEDGE_PAIRED_AUDIT_NO_ADDITIONAL_PRUNING",
        "method": METHOD,
        "scope": "post-hoc artificial N5 first-epoch trace; no Dev, truth, calibration, or test access",
        "trial": TRIAL_NAME,
        "registration_sha256": sha256_file(root / REGISTRATION),
        "parent_search": str(PARENT_SEARCH),
        "parent_search_sha256": sha256_file(parent_path),
        "baseline_summary_sha256": canonical_hash(baseline_summary),
        "baseline_summary": {
            "interval": baseline_summary["interval"],
            "identity": baseline_summary["identity"],
            "counts": baseline_summary["counts"],
            "confirmed_match": baseline_summary["confirmed_match"],
        },
        "paired_results": {
            "probe_count": len(probe_rows),
            "wedge_supported_probe_count": sum(
                "unsupported_rotation_radius" not in row["status_counts"] for row in probe_rows
            ),
            "pair_status_counts": dict(sorted(status_counts.items())),
            "wedge_disjoint_edge_decisions": sum(len(row["wedge_exclusion_certificates"]) for row in probe_rows),
            "probes_with_wedge_disjoint_edges": sum(bool(row["wedge_exclusion_certificates"]) for row in probe_rows),
            "covered_by_inherited_count": sum(len(row["covered_by_inherited_or_axis"]) for row in probe_rows),
            "covered_by_current_separator_count": sum(len(row["covered_by_current_separator"]) for row in probe_rows),
            "new_edge_exclusions": new_edge_count,
            "matching_upper_improved_probes": improved_probe_count,
            "center_witness_conflicts": sum(len(row["center_witness_conflicts"]) for row in probe_rows),
            "baseline_trace_unchanged": True,
        },
        "probe_rows": probe_rows,
        "policy": {
            "observations_read": False,
            "truth_read": False,
            "association_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0,
            "production_source_modified": False,
            "formal_reference_admitted": False,
        },
        "registered_files": registration["files"],
    }
    for name, expected in registration["acceptance"].items():
        metrics = result["policy"] if name == "formal_reference_admitted" else result["paired_results"]
        if metrics[name] != expected:
            raise ValueError(f"Paired wedge comparison differs from its recorded expectation: {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    args = parser.parse_args()
    result = evaluate()
    output = ROOT / OUTPUT
    if {"numpy", "scipy"} & sys.modules.keys() or any(name.startswith("dualstar.baselines")
                                                       for name in sys.modules):
        raise RuntimeError("An audit process imported a numerical proposer")
    if args.mode == "run":
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    elif canonical_hash(read_record(output)) != canonical_hash(result):
        raise ValueError("Saved paired wedge report does not match its read-only replay")
    print(json.dumps({
        "report": str(OUTPUT),
        "status": result["status"],
        "mode": args.mode,
        "report_sha256": sha256_file(output),
        "paired_results": result["paired_results"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
