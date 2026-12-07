"""Numerical proposals for F16; acceptance belongs to independent replay."""

from fractions import Fraction

import numpy as np
from scipy.linalg import qr

from dualstar.baselines.f16_local import fixed_pose_bounds
from dualstar.baselines.f16_search import batch_from_case, partition, propose_cell, propose_pose
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.f16_adaptation_contract import comparison_contract, full_mappings, schedules
from dualstar.f16_search_contract import vector_record
from dualstar.geometry.essential import (
    decompose_essential, project_essential, quaternion_from_rotation, unit_vector,
)


def fitted_poses(case):
    """Fit all small full mapping hypotheses and propose four poses of the best fit."""
    a, b = (unit_vector(rays) for rays in (case.bearing_a, case.bearing_b))
    best = None
    for mapping in full_mappings(case):
        design = np.einsum("kiv,kiu->kivu", b[:, mapping], a).reshape(-1, 9)
        if len(design) < 8:
            continue
        _, singular, right = np.linalg.svd(design, full_matrices=len(design) < 9)
        if singular[7] <= 1e-10 * singular[0]:
            continue
        matrix = project_essential(right[-1].reshape(3, 3))
        # This ranks hypotheses only; it is neither a feasibility test nor a bound.
        score = float(np.linalg.norm(design @ matrix.ravel()))
        if best is None or score < best[0]:
            best = score, mapping, matrix
    if best is None:
        return None, ()
    _, mapping, matrix = best
    return mapping, tuple((quaternion_from_rotation(r), r.T @ t) for r, t in decompose_essential(matrix))


def propose_fit(case, batch, key, pose):
    if pose is None:
        return {"cell_id": key, "unavailable": True}
    q, b = map(vector_record, pose)
    # Build witnesses at exactly the serialized pose, retaining signed depth.
    q_exact, b_exact = (tuple(Fraction(*x) for x in values) for values in (q, b))
    bounds = fixed_pose_bounds(batch, q_exact, b_exact, epsilon_rad=case.epsilon_rad)
    return {"cell_id": key, "quaternion_wxyz": q, "baseline_a": b,
            "witnesses": [{"key": list(edge), "point_a": vector_record(proof.witness.point_a)}
                          for edge, proof in bounds.evidence.items() if proof.witness is not None]}


def _inverse(rows):
    n = len(rows)
    work = [list(row) + [Fraction(i == j) for j in range(n)] for i, row in enumerate(rows)]
    for i in range(n):
        pivot = next((k for k in range(i, n) if work[k][i]), None)
        if pivot is None:
            return None
        work[i], work[pivot] = work[pivot], work[i]
        scale = work[i][i]
        work[i] = [x / scale for x in work[i]]
        for j, row in enumerate(work):
            if j != i and row[i]:
                work[j] = [x - row[i] * y for x, y in zip(row, work[i], strict=True)]
    return [row[n:] for row in work]


def propose_obstruction(case, mapping):
    """Try to exclude one full mapping at every pose, even outside visited cells."""
    rows = []
    for k in case.epochs:
        for i, j in enumerate(mapping):
            u, v = case.bearing_a[k][i], case.bearing_b[k][j]
            scale = sum(map(abs, u)) * sum(map(abs, v))
            rows.append(tuple(Fraction(b * a, scale) for b in v for a in u))
    certificate = None
    if len(rows) >= 9:
        _, _, order = qr(np.asarray(rows, dtype=float).T, mode="economic", pivoting=True)
        selected = sorted(map(int, order[:9]))
        inverse = _inverse([rows[i] for i in selected])
        if inverse is not None and (2 * Fraction(case.epsilon_rad))**2 * sum(
                sum(map(abs, row))**2 for row in inverse) < 2:
            certificate = {"rows": selected, "inverse": [vector_record(row) for row in inverse]}
    return {"mapping": list(mapping), "certificate": certificate}


def propose_adaptation(case, arm, *, cutoff=False):
    """Produce bounded-work evidence. An independent process accepts or rejects it."""
    contract = comparison_contract(case, arm, cutoff=cutoff)
    coverage = partition(case)
    nodes, midpoints = coverage["nodes"], coverage["midpoints"]
    batch = batch_from_case(case)
    pose_ids, cell_ids = schedules(case, coverage, arm)
    poses, cells = [], []
    fitted = dict(zip((f"fit-{i}" for i in range(4)), fitted_poses(case)[1])) if arm != "centers" else {}
    for key in pose_ids:
        if key in nodes:
            poses.append(propose_pose(case, batch, key, nodes[key], midpoints))
        else:
            poses.append(propose_fit(case, batch, key, fitted.get(key)))
    for key in cell_ids:
        row = propose_cell(case, batch, key, nodes[key], midpoints)
        row["exclusions"] = checked_exclusions(case, nodes[key], midpoints, row, reject_unproved=False)
        cells.append(row)
    obstructions = [propose_obstruction(case, mapping)
                    for mapping in full_mappings(case)[:contract["obstruction_budget"]]]
    return {"contract": contract, "coverage": coverage, "poses": poses, "cells": cells,
            "obstructions": obstructions}
