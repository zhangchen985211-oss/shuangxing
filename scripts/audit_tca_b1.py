#!/usr/bin/env python3
"""Registered public-input numerical checks of B0/B1/combined envelopes.

Direct sample geometry uses SciPy rotations and vector cross products, without
solver pose decoding or tangent bases. Sampling never establishes a certificate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.io.v3_reader import read_scene
from dualstar.runner import _solver_sources
from dualstar.search.assignment import competition_assignment, lower_cost_float, quantize_lower_costs
from dualstar.search.b1 import bisect_bernstein, combined_cost_lower, residual_bernstein
from dualstar.search.pose_charts import PoseCell, root_cells, split_cell
from dualstar.utils import canonical_hash, local_time, prepare_output, read_tasks, sha256_file, write_json


HALFWIDTHS = (1., .5, .25, 2.**-4, 2.**-8, 2.**-12, 0.)
RELATIVE_COST_TOLERANCE = 1e-9
POLYNOMIAL_TOLERANCE = 1e-12


def direct_sample(batch, cell, coordinates, v_floor):
    q = np.ones(4)
    q[np.arange(4) != cell.rotation_chart] = coordinates[:3]
    t = np.zeros(3)
    t[cell.translation_axis] = cell.translation_sign
    t[np.arange(3) != cell.translation_axis] = coordinates[3:]
    dq, dt = float(q @ q), float(t @ t)
    rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t /= np.sqrt(dt)
    a, b = batch.bearing_a, batch.bearing_b
    ea = np.cross(t, a @ rotation.T)
    etb = np.cross(b, t) @ rotation
    residual = np.einsum("kic,kjc->kij", ea, b)
    ga = etb[:, None] - a[:, :, None]*residual[..., None]
    gb = ea[:, :, None] - b[:, None]*residual[..., None]
    variance = batch.sigma_a_rad[:, :, None]**2*np.sum(ga**2, axis=-1)
    variance += batch.sigma_b_rad[:, None, :]**2*np.sum(gb**2, axis=-1)
    return residual, residual*dq*np.sqrt(dt), variance, residual**2/np.maximum(variance, v_floor)


def sample_assignment(costs, incumbent):
    rows, columns = linear_sum_assignment(costs)
    ordinary = float(costs[rows, columns].sum())
    competition = []
    for row, column in enumerate(incumbent):
        banned = costs.copy()
        banned[row, column] = np.inf
        rr, cc = linear_sum_assignment(banned)
        competition.append(float(banned[rr, cc].sum()))
    return ordinary, min(competition)


def verify_assignments(edges, incumbent):
    quantized = quantize_lower_costs(edges)
    result = competition_assignment(quantized, incumbent)
    expected = (assignment_dp(quantized), assignment_dp(quantized, exclude_mapping=incumbent))
    for actual, reference in zip((result.ordinary, result.competing), expected):
        if (not actual.feasible or not actual.dual_verified or actual.integer_cost != reference["integer_cost"]
                or actual.mapping != reference["mapping"]):
            raise AssertionError("Assignment differs from independent integer DP")
    for row, actual in enumerate(result.forbidden_edge_results):
        reference = assignment_dp(quantized, forbidden=((row, incumbent[row]),))
        if actual.integer_cost != reference["integer_cost"] or actual.mapping != reference["mapping"]:
            raise AssertionError("Forbidden-edge assignment differs from independent DP")
    return lower_cost_float(result.ordinary.integer_cost), lower_cost_float(result.competing.integer_cost)


def audit_scene(batch, rng, samples_per_cell, output, v_floor=1e-24):
    batch.require_core()
    incumbent = tuple(range(batch.n_a))
    cells_checked, samples_checked = 0, 0
    all_edge_count, b0_positive, b1_positive, stronger = 0, 0, 0, 0
    minimum_slack, minimum_relative_slack = None, None
    negative_drift_cells, nonpoint_negative_drift_cells = 0, 0
    bound_elapsed, assignment_elapsed = 0., 0.
    ledger_path = output/f"{batch.scene_id}_cells.jsonl"
    with ledger_path.open("w", encoding="utf-8") as ledger:
        for root in root_cells():
            for halfwidth in HALFWIDTHS:
                center = np.zeros(5) if halfwidth == 1. else rng.uniform(-.5, .5, 5)
                cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                                center-halfwidth, center+halfwidth)
                x = None
                row = {"scene_id": batch.scene_id, "input_hash": batch.input_hash, "rotation_chart": cell.rotation_chart,
                       "translation_axis": cell.translation_axis, "translation_sign": cell.translation_sign,
                       "lower": cell.lower.tolist(), "upper": cell.upper.tolist(), "halfwidth": halfwidth}
                try:
                    started = time.monotonic()
                    bounds = combined_cost_lower(batch, cell, v_floor=v_floor)
                    bound_elapsed += time.monotonic()-started
                    patches = residual_bernstein(batch, cell)
                    children = split_cell(cell)
                    if children:
                        dimension = int(np.argmax(cell.widths))
                        for child, patch in zip(children, bisect_bernstein(patches, dimension)):
                            rebuilt = residual_bernstein(batch, child)
                            if not np.allclose(patch, rebuilt, atol=POLYNOMIAL_TOLERANCE, rtol=1e-12):
                                raise AssertionError("de Casteljau child differs from endpoint reconstruction")
                    edges = {"b0": bounds.b0.edge_lower, "b1": bounds.b1.edge_lower,
                             "combined": bounds.edge_lower}
                    started = time.monotonic()
                    assignment_lower = {name: verify_assignments(cost, incumbent) for name, cost in edges.items()}
                    assignment_elapsed += time.monotonic()-started
                    if np.any(bounds.edge_lower < bounds.b0.edge_lower) or np.any(bounds.edge_lower < bounds.b1.edge_lower):
                        raise AssertionError("Combined edge envelope is weaker than a component")
                    for mode in (0, 1):
                        if assignment_lower["combined"][mode] < max(assignment_lower["b0"][mode], assignment_lower["b1"][mode]):
                            raise AssertionError("Combined assignment is weaker than a component")
                    cell_slack, cell_relative_slack = None, None
                    for sample_index in range(samples_per_cell):
                        x = (cell.center if sample_index == 0 else cell.lower if sample_index == 1 else
                             cell.upper if sample_index == 2 else rng.uniform(cell.lower, cell.upper))
                        residual, polynomial, variance, cost = direct_sample(batch, cell, x, v_floor)
                        if (np.any(polynomial < bounds.b1.polynomial_min-POLYNOMIAL_TOLERANCE)
                                or np.any(polynomial > bounds.b1.polynomial_max+POLYNOMIAL_TOLERANCE)):
                            raise AssertionError("Independent polynomial escaped the Bernstein envelope")
                        if np.any(bounds.b1.residual_abs_lower > np.abs(residual)+POLYNOMIAL_TOLERANCE):
                            raise AssertionError("B1 residual lower exceeded independent residual")
                        variance_tol = 256*np.finfo(float).eps*np.maximum(v_floor, bounds.b0.variance_upper)
                        if np.any(bounds.b0.variance_upper+variance_tol < np.maximum(variance, v_floor)):
                            raise AssertionError("Variance upper missed independent variance")
                        if np.any(bounds.observation_lower > cost+RELATIVE_COST_TOLERANCE*np.maximum(1., cost)):
                            raise AssertionError("Combined lower exceeded independent observation cost")
                        sampled = sample_assignment(cost.sum(axis=0), incumbent)
                        slacks = [actual-lower for actual, lower in zip(sampled, assignment_lower["combined"])]
                        relative_slacks = [slack/max(1., abs(actual)) for slack, actual in zip(slacks, sampled)]
                        if min(relative_slacks) < -RELATIVE_COST_TOLERANCE:
                            raise AssertionError("Combined assignment lower exceeded independent sampled assignment")
                        slack, relative_slack = min(slacks), min(relative_slacks)
                        cell_slack = slack if cell_slack is None else min(cell_slack, slack)
                        cell_relative_slack = relative_slack if cell_relative_slack is None else min(cell_relative_slack, relative_slack)
                        samples_checked += 1
                    count = int(bounds.edge_lower.size)
                    positive_b0 = int(np.count_nonzero(edges["b0"]))
                    positive_b1 = int(np.count_nonzero(edges["b1"]))
                    stronger_b1 = int(np.count_nonzero(edges["b1"] > edges["b0"]+RELATIVE_COST_TOLERANCE*np.maximum(1., edges["b0"])))
                    all_edge_count += count
                    b0_positive += positive_b0
                    b1_positive += positive_b1
                    stronger += stronger_b1
                    negative_drift_cells += int(cell_slack < 0.)
                    nonpoint_negative_drift_cells += int(cell_slack < 0. and halfwidth != 0.)
                    minimum_slack = cell_slack if minimum_slack is None else min(minimum_slack, cell_slack)
                    minimum_relative_slack = cell_relative_slack if minimum_relative_slack is None else min(minimum_relative_slack, cell_relative_slack)
                    row.update(status="passed_with_registered_tolerance", edge_count=count,
                               b0_positive_edges=positive_b0, b1_positive_edges=positive_b1,
                               b1_stronger_edges=stronger_b1, assignment_lower=assignment_lower,
                               minimum_sampled_slack=cell_slack, minimum_relative_slack=cell_relative_slack,
                               all_assignments_verified_by_independent_dp=True,
                               interval_certified=False, precision_mode="prototype_float64")
                    ledger.write(json.dumps(row, allow_nan=False)+"\n")
                    cells_checked += 1
                except Exception as exc:
                    row.update(status="failed", error=str(exc), sample_coordinates=x.tolist() if x is not None else None)
                    write_json(output/"counterexample.json", row)
                    raise
    return {"scene_id": batch.scene_id, "input_hash": batch.input_hash,
            "cells_checked": cells_checked, "pose_samples_checked": samples_checked,
            "edge_instances": all_edge_count, "b0_positive_edges": b0_positive,
            "b1_positive_edges": b1_positive, "b1_stronger_edges": stronger,
            "minimum_sampled_slack": minimum_slack, "minimum_relative_slack": minimum_relative_slack,
            "negative_drift_cells_within_tolerance": negative_drift_cells,
            "nonpoint_negative_drift_cells_within_tolerance": nonpoint_negative_drift_cells,
            "combined_bound_time_s": bound_elapsed, "assignment_and_dp_time_s": assignment_elapsed,
            "cell_ledger": str(ledger_path), "cell_ledger_sha256": sha256_file(ledger_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--artificial", action="store_true")
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--samples-per-cell", type=int, default=8)
    args = parser.parse_args()
    if args.samples_per_cell < 3:
        raise ValueError("At least three samples are required for center and opposite corners")
    ids = read_tasks(Path(args.tasks))
    if args.manifest:
        with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
            design = {row["opaque_id"]: row for row in csv.DictReader(handle)}
        if any(scene not in design or design[scene]["split"] != "dev" for scene in ids):
            raise ValueError("Only development scenes may be audited")
    elif not args.artificial:
        raise ValueError("Supply a dev manifest or explicitly declare an artificial input")
    output = prepare_output(Path(args.output))
    sources = _solver_sources()
    rng, started = np.random.default_rng(args.seed), time.monotonic()
    results = []
    with threadpool_limits(limits=1):
        for scene in ids:
            batch = read_scene(Path(args.public_root)/"solver_input"/f"{scene}.jsonl", scene_id=scene)
            result = audit_scene(batch, rng, args.samples_per_cell, output)
            results.append(result)
            print(f"audited {scene}: {result['cells_checked']} cells; {result['pose_samples_checked']} poses", flush=True)
    if sources != _solver_sources():
        raise ValueError("Source changed while auditing")
    report = {"schema_version": "tca-b1-numerical-audit-v1", "status": "passed_with_registered_tolerance",
              "recorded_at": local_time(), "seed": args.seed, "samples_per_cell": args.samples_per_cell,
              "halfwidths": HALFWIDTHS, "relative_cost_tolerance": RELATIVE_COST_TOLERANCE,
              "polynomial_tolerance": POLYNOMIAL_TOLERANCE, "truth_read": False,
              "precision_mode": "prototype_float64", "interval_certified": False,
              "formal_bound_validity_established": False, "bound_status": "numerical_bound_only",
              "task_sha256": sha256_file(Path(args.tasks)), "source_hash": canonical_hash(sources),
              "source_files": sources, "script_sha256": sha256_file(Path(__file__)),
              "assignment_verifier_sha256": sha256_file(Path(assignment_dp.__code__.co_filename)),
              "scene_count": len(results), "cells_checked": sum(r["cells_checked"] for r in results),
              "pose_samples_checked": sum(r["pose_samples_checked"] for r in results),
              "elapsed_s": time.monotonic()-started, "results": results,
              "scope": "Finite numerical checks only; no search, pruning, confirmation, calibration, or test execution."}
    write_json(output/"audit.json", report)
    print(json.dumps({key: report[key] for key in ("status", "scene_count", "cells_checked", "pose_samples_checked", "elapsed_s")}, indent=2))


if __name__ == "__main__":
    main()
