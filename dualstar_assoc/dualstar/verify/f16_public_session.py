"""Propose F16 public evidence and publish independently replayed prefixes."""

import os
from pathlib import Path
from time import monotonic_ns

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_local import fixed_pose_bounds
from dualstar.baselines.f16_search import partition, propose_cell, propose_pose
from dualstar.evaluation.f16_public_replay import replay_public
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.f16_public_contract import PublicCase, anchor_baseline, schedules
from dualstar.f16_search_contract import vector_record
from dualstar.utils import sha256_file


def _propose_anchor(case, batch, key):
    index = int(key[-1])
    q = (1, 0, 0, 0)
    baseline = anchor_baseline(case, index)
    bounds = fixed_pose_bounds(batch, q, baseline, epsilon_rad=case.epsilon_rad,
                              first_epoch=case.mode == "first_epoch")
    points = {edge_key: edge.witness.point_a for edge_key, edge in bounds.evidence.items() if edge.witness}
    points[(case.epochs[0], index, index)] = case.bearing_a[0][index]
    return {
        "cell_id": key, "quaternion_wxyz": vector_record(q), "baseline_a": vector_record(baseline),
        "witnesses": [{"key": list(edge_key), "point_a": vector_record(point)}
                      for edge_key, point in sorted(points.items())],
    }


def run_public_session(output: Path, case: PublicCase, batch, deadline_ns: int, search_until: int, checkpoint) -> dict:
    timings = {"coverage_ns": 0, "pose_ns": 0, "cell_ns": 0, "replay_ns": 0, "publish_ns": 0}
    start = monotonic_ns()
    coverage = partition(case.policy)
    evidence = {"contract": case.contract(), "coverage": coverage, "poses": [], "cells": []}
    timings["coverage_ns"] += monotonic_ns() - start
    nodes, midpoints = coverage["nodes"], coverage["midpoints"]
    pose_ids, cell_ids = schedules(case, coverage)
    output.mkdir(exist_ok=False)
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def commit(stage):
        started = monotonic_ns()
        summary = replay_public(case, evidence)
        replayed = monotonic_ns()
        timings["replay_ns"] += replayed - started
        path = output / f"{stage}.json"
        _atomic_write(path, {"evidence": evidence, "summary": summary}, descriptor)
        digest = sha256_file(path)
        finished = monotonic_ns()
        if finished >= deadline_ns:
            raise TimeoutError("F16 public artifact did not finish before deadline")
        timings["publish_ns"] += finished - replayed
        checkpoint(stage=stage, sha256=digest, published_ns=finished)
        return summary

    try:
        commit("initial")
        for key in pose_ids:
            if monotonic_ns() >= search_until:
                break
            started = monotonic_ns()
            pose = (_propose_anchor(case, batch, key) if key.startswith("anchor-")
                    else propose_pose(case, batch, key, nodes[key], midpoints))
            evidence["poses"].append(pose)
            timings["pose_ns"] += monotonic_ns() - started
            if len(evidence["poses"]) == min(2, len(pose_ids)):
                commit("anchors")
        if pose_ids:
            commit("poses")
        if len(evidence["poses"]) == len(pose_ids):
            for key in cell_ids:
                if monotonic_ns() >= search_until:
                    break
                started = monotonic_ns()
                report = propose_cell(case, batch, key, nodes[key], midpoints)
                report["exclusions"] = checked_exclusions(case, nodes[key], midpoints, report, reject_unproved=False)
                evidence["cells"].append(report)
                timings["cell_ns"] += monotonic_ns() - started
        summary = commit("final")
        return {"timings_ns": timings, "logical_budget_complete": summary["logical_budget_complete"]}
    finally:
        os.close(descriptor)
