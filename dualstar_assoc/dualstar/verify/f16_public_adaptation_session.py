"""Generate and publish conservative prefixes for the adapted v3 search."""

from itertools import permutations
import os
from time import monotonic_ns

import numpy as np

from dualstar.baselines.f16_adaptation import propose_fit, propose_obstruction
from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_search import partition, propose_cell, propose_pose
from dualstar.evaluation.f16_public_adaptation_replay import replay_adapted_public
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.f16_public_adaptation_contract import FIT_IDS, adaptation_contract, adaptation_schedule, exact_rays
from dualstar.geometry.essential import decompose_essential, project_essential, quaternion_from_rotation, unit_vector
from dualstar.utils import sha256_file
from dualstar.verify.f16_public_session import _propose_anchor


def fitted_branches(case, until):
    """Least algebraic residual is only a ranking of proposed poses."""
    a, b = (unit_vector(np.asarray(side)[list(case.epochs)]) for side in (case.bearing_a, case.bearing_b))
    best, attempts = None, 0
    for mapping in permutations(range(case.shape[0])):
        if monotonic_ns() >= until:
            break
        attempts += 1
        design = np.einsum("kiv,kiu->kivu", b[:, mapping], a).reshape(-1, 9)
        if len(design) < 8:
            continue
        _, s, vt = np.linalg.svd(design, full_matrices=len(design) < 9)
        if s[7] <= 1e-10 * s[0]:
            continue
        matrix = project_essential(vt[-1].reshape(3, 3))
        score = float(np.linalg.norm(design @ matrix.ravel()))
        if best is None or score < best[0]:
            best = score, matrix
    if best is None:
        return attempts, {}
    return attempts, {key: (quaternion_from_rotation(r), r.T @ t)
                      for key, (r, t) in zip(FIT_IDS, decompose_essential(best[1]), strict=True)}


def run_adapted_session(output, case, batch, deadline, search_until, checkpoint):
    contract = adaptation_contract(case)
    coverage = partition(case.policy)
    nodes, midpoints = coverage["nodes"], coverage["midpoints"]
    pose_ids, cell_ids = adaptation_schedule(case, coverage)
    evidence = {"contract": contract, "coverage": coverage, "poses": [], "cells": [],
                "fit_attempts": 0, "obstructions": []}
    timings = {"fit_ranking_ns": 0, "obstruction_proposal_ns": 0}
    output.mkdir(exist_ok=False)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def commit(stage):
        summary = replay_adapted_public(case, evidence)
        path = output / f"{stage}.json"
        _atomic_write(path, {"evidence": evidence, "summary": summary}, fd)
        digest, published = sha256_file(path), monotonic_ns()
        if published >= deadline:
            raise TimeoutError("F16 adapted checkpoint not ready by search deadline")
        checkpoint(stage=stage, sha256=digest, published_ns=published)
        return summary

    try:
        commit("initial")
        branches = {}
        for i, key in enumerate(pose_ids):
            if monotonic_ns() >= search_until:
                break
            if key == FIT_IDS[0]:
                started = monotonic_ns()
                evidence["fit_attempts"], branches = fitted_branches(case, search_until)
                timings["fit_ranking_ns"] = monotonic_ns() - started
            if key in FIT_IDS:
                proposal = branches.get(key) if monotonic_ns() < search_until else None
                pose = propose_fit(case, batch, key, proposal)
            elif key.startswith("anchor-"):
                pose = _propose_anchor(case, batch, key)
            else:
                pose = propose_pose(case, batch, key, nodes[key], midpoints)
            evidence["poses"].append(pose)
            if i == 1:
                commit("anchors")
        commit("poses")
        if len(evidence["poses"]) == len(pose_ids):
            for key in cell_ids:
                if monotonic_ns() >= search_until:
                    break
                row = propose_cell(case, batch, key, nodes[key], midpoints)
                row["exclusions"] = checked_exclusions(case, nodes[key], midpoints, row, reject_unproved=False)
                evidence["cells"].append(row)
        commit("cells")
        if (len(evidence["poses"]) == len(pose_ids) and len(evidence["cells"]) == len(cell_ids)
                and contract["obstruction_budget"]):
            started = monotonic_ns()
            exact = exact_rays(case)
            for mapping in permutations(range(case.shape[0])):
                if monotonic_ns() >= search_until:
                    break
                evidence["obstructions"].append(propose_obstruction(exact, mapping))
            timings["obstruction_proposal_ns"] = monotonic_ns() - started
        summary = commit("final")
        return {"logical_budget_complete": summary["logical_budget_complete"], "timings_ns": timings}
    finally:
        os.close(fd)
