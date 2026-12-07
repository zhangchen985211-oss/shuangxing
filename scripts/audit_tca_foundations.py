#!/usr/bin/env python3
"""Public-input numerical audit of 24 charts, B0, and exact assignment.

Sampling checks numerical consistency; no interval/global certificate can be
issued by this script. Evaluator truth is neither loaded nor required.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.geometry.essential import essential_from_pose
from dualstar.io.v3_reader import read_scene
from dualstar.runner import _solver_sources
from dualstar.search.assignment import competition_assignment, lower_cost_float, quantize_lower_costs
from dualstar.search.b0 import b0_cost_lower
from dualstar.search.pose_charts import PoseCell, decode_pose, encode_pose, root_cells, split_cell
from dualstar.utils import canonical_hash, local_time, prepare_output, read_tasks, sha256_file, write_json


def sampled_cost(batch, rotation, translation, v_floor):
    E = essential_from_pose(rotation, translation)
    a, b = batch.bearing_a, batch.bearing_b
    ea, etb = a @ E.T, b @ E
    residual = np.einsum("kjc,kic->kij", b, ea)
    # Independent tangent-plane projection; no solver tangent-basis call.
    ga = etb[:, None] - a[:, :, None] * residual[..., None]
    gb = ea[:, :, None] - b[:, None] * residual[..., None]
    variance = batch.sigma_a_rad[:, :, None]**2 * np.sum(ga*ga, axis=-1)
    variance += batch.sigma_b_rad[:, None, :]**2 * np.sum(gb*gb, axis=-1)
    return E, residual, variance, residual**2 / np.maximum(variance, v_floor)


def sample_assignment(costs, incumbent):
    rows, columns = linear_sum_assignment(costs)
    ordinary = float(costs[rows, columns].sum())
    alternatives = []
    for row, column in enumerate(incumbent):
        forbidden = costs.copy()
        forbidden[row, column] = np.inf
        rr, cc = linear_sum_assignment(forbidden)
        alternatives.append(float(costs[rr, cc].sum()))
    return ordinary, min(alternatives)


def audit_scene(batch, rng, sample_count, output, v_floor=1e-24):
    batch.require_core()
    roots = root_cells()
    if len(roots) != 24 or len({(c.rotation_chart,c.translation_axis,c.translation_sign) for c in roots}) != 24:
        raise AssertionError("Chart root coverage identities are incorrect")
    incumbent = tuple(range(batch.n_a))  # Deterministic diagnostic map, never read from truth.
    checked = 0
    ledger_path = output / f"{batch.scene_id}_cells.jsonl"
    minimum_slack, samples = None, 0
    with ledger_path.open("w", encoding="utf-8") as ledger:
        for root in roots:
            for halfwidth in (1., .25, 2.**-8, 2.**-12, 0.):
                center = np.zeros(5) if halfwidth == 1. else rng.uniform(-.5,.5,5)
                cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                                center-halfwidth, center+halfwidth)
                row = {"scene_id": batch.scene_id, "rotation_chart": cell.rotation_chart,
                       "translation_axis": cell.translation_axis, "translation_sign": cell.translation_sign,
                       "lower": cell.lower.tolist(), "upper": cell.upper.tolist(), "halfwidth": halfwidth}
                try:
                    bound = b0_cost_lower(batch,cell,v_floor=v_floor)
                    quantized = quantize_lower_costs(bound.edge_lower)
                    assignments = competition_assignment(quantized, incumbent)
                    for actual, expected in [
                        (assignments.ordinary, assignment_dp(quantized)),
                        (assignments.competing, assignment_dp(quantized,exclude_mapping=incumbent)),
                    ]:
                        if (actual.feasible != expected["feasible"] or actual.integer_cost != expected["integer_cost"]
                                or actual.mapping != expected["mapping"] or not actual.dual_verified):
                            raise AssertionError("Integer Hungarian/independent DP mismatch")
                    for i, candidate in enumerate(assignments.forbidden_edge_results):
                        expected = assignment_dp(quantized,forbidden=((i,incumbent[i]),))
                        if candidate.integer_cost != expected["integer_cost"] or candidate.mapping != expected["mapping"]:
                            raise AssertionError("Banned-edge Hungarian/DP mismatch")
                    lower_all = lower_cost_float(assignments.ordinary.integer_cost)
                    lower_comp = lower_cost_float(assignments.competing.integer_cost)
                    cell_slack = None
                    for sample_index in range(sample_count):
                        x = rng.uniform(cell.lower, cell.upper)
                        if sample_index == 0:
                            x = cell.center
                        rotation, translation = decode_pose(cell,x)
                        rc, axis, sign, encoded = encode_pose(rotation,translation)
                        representative = next(c for c in roots if (c.rotation_chart,c.translation_axis,c.translation_sign)==(rc,axis,sign))
                        rr, tt = decode_pose(representative,encoded)
                        if not np.allclose(rr,rotation,atol=1e-12,rtol=0) or not np.allclose(tt,translation,atol=1e-12,rtol=0):
                            raise AssertionError("Pose chart round trip failed")
                        children = split_cell(cell)
                        if children and not any(np.all(x>=child.lower) and np.all(x<=child.upper) for child in children):
                            raise AssertionError("Parent point lost by closed-box split")
                        _, residual, variance, actual = sampled_cost(batch,rotation,translation,v_floor)
                        absolute_tolerance = 5e-10
                        if np.any(bound.residual_abs_lower > np.abs(residual)+absolute_tolerance):
                            raise AssertionError("B0 residual envelope exceeded sampled absolute residual")
                        variance_tolerance = 128*np.finfo(float).eps*np.maximum(v_floor,bound.variance_upper)
                        if np.any(bound.variance_upper+variance_tolerance < np.maximum(variance,v_floor)):
                            raise AssertionError("B0 variance envelope missed sampled variance")
                        tolerance = 1e-8*np.maximum(1.,actual)
                        if np.any(bound.observation_lower > actual+tolerance):
                            raise AssertionError("B0 observation lower exceeded sampled cost")
                        ordinary, competing = sample_assignment(actual.sum(axis=0),incumbent)
                        slack = min(ordinary-lower_all,competing-lower_comp)
                        if slack < -1e-8*max(1.,ordinary,competing):
                            raise AssertionError("Assignment lower exceeded sampled assignment cost")
                        cell_slack = slack if cell_slack is None else min(cell_slack,slack)
                        samples += 1
                    minimum_slack = cell_slack if minimum_slack is None else min(minimum_slack,cell_slack)
                    row.update(status="passed", eta=bound.eta,
                               zero_edge_count=int(np.count_nonzero(bound.edge_lower==0)),
                               edge_count=int(bound.edge_lower.size), lower_all=lower_all,
                               lower_comp=lower_comp, minimum_sampled_slack=cell_slack,
                               assignment_verified_by_independent_dp=True,
                               precision_mode="prototype_float64",interval_certified=False)
                    checked += 1
                    ledger.write(json.dumps(row,allow_nan=False)+"\n")
                except Exception as exc:
                    row.update(status="failed",error=str(exc))
                    write_json(output/"counterexample.json",row)
                    raise
    return {"scene_id":batch.scene_id,"input_hash":batch.input_hash,"cells_checked":checked,
            "pose_samples_checked":samples,"minimum_sampled_assignment_slack":minimum_slack,
            "cell_ledger":str(ledger_path),"cell_ledger_sha256":sha256_file(ledger_path)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root",required=True)
    parser.add_argument("--tasks",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--artificial",action="store_true")
    parser.add_argument("--seed",type=int,default=20261118)
    parser.add_argument("--samples-per-cell",type=int,default=8)
    args=parser.parse_args()
    if args.samples_per_cell<1:
        raise ValueError("samples-per-cell must be positive")
    ids=read_tasks(Path(args.tasks))
    if args.manifest:
        with Path(args.manifest).open(newline="",encoding="utf-8") as h:
            design={r["opaque_id"]:r for r in csv.DictReader(h)}
        if any(s not in design or design[s]["split"]!="dev" for s in ids):
            raise ValueError("Only registered development scenes may be audited")
    elif not args.artificial:
        raise ValueError("Supply a dev manifest or explicitly declare an artificial input")
    output=prepare_output(Path(args.output))
    sources=_solver_sources()
    started=time.monotonic()
    rng=np.random.default_rng(args.seed)
    results=[]
    with threadpool_limits(limits=1):
        for scene in ids:
            batch=read_scene(Path(args.public_root)/"solver_input"/f"{scene}.jsonl")
            result=audit_scene(batch,rng,args.samples_per_cell,output)
            results.append(result)
            print(f"audited {scene}: cells={result['cells_checked']} samples={result['pose_samples_checked']}",flush=True)
    if sources!=_solver_sources():
        raise ValueError("Source changed while auditing")
    report={"schema_version":"tca-foundations-numerical-audit-v1","status":"passed",
            "recorded_at":local_time(),"seed":args.seed,"samples_per_cell":args.samples_per_cell,
            "truth_read":False,"precision_mode":"prototype_float64","bound_status":"numerical_bound_only",
            "interval_certified":False,"formal_bound_validity_established":False,
            "task_sha256":sha256_file(Path(args.tasks)),"source_hash":canonical_hash(sources),
            "source_files":sources,"script_sha256":sha256_file(Path(__file__)),
            "scene_count":len(results),"cells_checked":sum(r["cells_checked"] for r in results),
            "pose_samples_checked":sum(r["pose_samples_checked"] for r in results),
            "elapsed_s":time.monotonic()-started,"results":results,
            "scope":"Finite deterministic numerical checks of charts, B0 and assignment only; no pose search or confirmation."}
    write_json(output/"audit.json",report)
    print(json.dumps({k:report[k] for k in ["status","scene_count","cells_checked","pose_samples_checked","elapsed_s"]},indent=2))


if __name__=="__main__":
    main()
