"""Connect the F16 search proposer to independent validation and publication."""

import os
from pathlib import Path
from time import perf_counter

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_search import batch_from_case, partition, propose_cell, propose_pose
from dualstar.evaluation.f16_search_replay import checked_exclusions, replay_search
from dualstar.f16_search_contract import SearchCase, make_contract
from dualstar.utils import sha256_file


def run_search_session(output: Path, case: SearchCase) -> dict:
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    evidence = {"contract": make_contract(case), "coverage": partition(case), "poses": [], "cells": []}
    nodes, midpoints, frontier = (evidence["coverage"][k] for k in ("nodes", "midpoints", "frontier_ids"))
    batch = batch_from_case(case)
    prepared = perf_counter()

    pose_ids = sorted(nodes, key=lambda key: (key.count("/"), key))[:case.pose_budget]
    evidence["poses"] = [propose_pose(case, batch, key, nodes[key], midpoints) for key in pose_ids]
    sampled = perf_counter()

    cell_ids = sorted(frontier, key=lambda key: (-key.count("/"), key))[:case.cell_budget]
    reports = [propose_cell(case, batch, key, nodes[key], midpoints) for key in cell_ids]
    proposed = perf_counter()
    rejected = []
    for report in reports:
        key = report["cell_id"]
        accepted = checked_exclusions(case, nodes[key], midpoints, report, reject_unproved=False)
        rejected.extend({"cell_id": key, **proof} for proof in report["exclusions"] if proof not in accepted)
        evidence["cells"].append({**report, "exclusions": accepted})
    checked = perf_counter()

    summary = replay_search(case, evidence)
    replayed = perf_counter()
    path = output / "search.json"
    directory_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _atomic_write(path, {"evidence": evidence, "summary": summary}, directory_fd)
    finally:
        os.close(directory_fd)
    digest = sha256_file(path)
    published = perf_counter()
    return {
        "summary": summary, "search_sha256": digest, "rejected_separator_proposals": rejected,
        "wall_seconds": {
            "setup_and_partition": prepared - start, "pose_proposals": sampled - prepared,
            "cell_proposals": proposed - sampled, "filter_cell_proofs": checked - proposed,
            "independent_replay_and_matching": replayed - checked, "publish_and_hash": published - replayed,
            "total": published - start,
        },
    }
