"""Proof-only replay of the historical static public F16 bridge."""

from functools import cache
from itertools import product

from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.evaluation.f16_search_replay import (
    _expected_coverage, _indexed_proofs, _max_matching, _pose_graph, _records, checked_exclusions,
)
from dualstar.f16_public_contract import anchor_baseline, schedules
from dualstar.f16_search_contract import read_vector
from dualstar.utils import canonical_hash


def _prefix(records, ids, stage):
    if (type(records) is not list or any(type(row) is not dict for row in records)
            or [row.get("cell_id") for row in records] != ids[:len(records)]):
        raise ValueError(f"F16 legacy {stage} evidence is out of order")
    return {row["cell_id"]: row for row in records}


def _anchor_graph(case, key, record):
    _records(record, ("cell_id", "quaternion_wxyz", "baseline_a", "witnesses"))
    q, baseline = read_vector(record["quaternion_wxyz"], 4), read_vector(record["baseline_a"], 3)
    if q != (1, 0, 0, 0) or baseline != anchor_baseline(case, int(key[-1])):
        raise ValueError("F16 legacy anchor is not registered")
    epoch_graphs = {k: set() for k in case.epochs}
    for (k, i, j), point, _ in _indexed_proofs(record["witnesses"], case, "point_a"):
        if not verify_witness(case.bearing_a[k][i], case.bearing_b[k][j], q, baseline,
                              case.epsilon_rad, point):
            raise ValueError("F16 legacy anchor witness does not replay")
        epoch_graphs[k].add((i, j))
    return set.intersection(*epoch_graphs.values())


def replay_legacy(case, evidence):
    _records(evidence, ("contract", "coverage", "poses", "cells"))
    if canonical_hash(evidence["contract"]) != canonical_hash(case.contract()):
        raise ValueError("F16 legacy contract changed")
    coverage = _expected_coverage(case.policy.split_budget)
    if canonical_hash(coverage) != canonical_hash(evidence["coverage"]):
        raise ValueError("F16 legacy coverage changed")
    nodes, midpoints, frontier = (coverage[key] for key in ("nodes", "midpoints", "frontier_ids"))
    pose_ids, cell_ids = schedules(case, coverage)
    poses = _prefix(evidence["poses"], pose_ids, "pose")
    cells = _prefix(evidence["cells"], cell_ids, "cell")
    if cells and len(poses) != len(pose_ids):
        raise ValueError("F16 legacy cells skip the pose stage")
    graphs = {key: _anchor_graph(case, key, row) if key.startswith("anchor-")
              else _pose_graph(case, nodes[key], midpoints, row) for key, row in poses.items()}

    @cache
    def matching(edges):
        return _max_matching(case.shape, edges)

    best_id, best = None, ()
    for key, graph in graphs.items():
        candidate = matching(frozenset(graph))
        if len(candidate) > len(best) or (len(candidate) == len(best) and candidate < best):
            best_id, best = key, candidate
    n_a, n_b = case.shape
    complete = frozenset(product(range(n_a), range(n_b)))
    full = len(best) == n_a == n_b
    active, exclusions = {}, 0
    competing = [0] * len(best) if full else None
    for key in frontier:
        deleted = checked_exclusions(case, nodes[key], midpoints, cells[key]) if key in cells else []
        exclusions += len(deleted)
        graph = complete - {tuple(row["key"][1:]) for row in deleted}
        forbidden = [len(matching(graph - {edge})) for edge in best] if full else None
        if full:
            competing = [max(a, b) for a, b in zip(competing, forbidden, strict=True)]
        active[key] = {"checked": key in cells, "upper": len(matching(graph)),
                       "forbidden_upper": forbidden}
    upper = max(row["upper"] for row in active.values())
    competition, identity = None, "not_applicable"
    if full:
        alternative = None
        for key, graph in graphs.items():
            for index, edge in enumerate(best):
                candidate = matching(frozenset(graph - {edge}))
                if len(candidate) > competing[index]:
                    raise ValueError("F16 legacy competition bound changed")
                if len(candidate) == n_a and alternative is None:
                    alternative = {"pose_id": key, "mapping": case.opaque_pairs(candidate)}
        competition = {"upper": max(competing), "forbidden_edge_upper": competing,
                       "alternative": alternative}
        identity = "ambiguous" if alternative else "excluded" if max(competing) < n_a else "unresolved"
    return {
        "state": "candidate_match" if best else "undetermined", "identity": identity,
        "confirmation_policy": "v3_development_candidate_only", "interval": [len(best), upper],
        "pose_id": best_id, "mapping": case.opaque_pairs(best), "competition": competition,
        "frontier": active, "coverage": {"root_count": 8, "split_count": case.policy.split_budget,
        "node_count": len(nodes), "frontier_count": len(frontier),
        "max_depth": max(key.count("/") for key in frontier)}, "pose_count": len(poses),
        "cell_count": len(cells), "unchecked_cells": len(frontier) - len(cells),
        "local_epoch_exclusions": exclusions,
        "witnessed_edges_by_pose": {key: case.opaque_pairs(sorted(graph)) for key, graph in graphs.items()},
        "logical_budget_complete": len(poses) == len(pose_ids) and len(cells) == len(cell_ids),
    }


def replay_legacy_artifact(case, artifact):
    _records(artifact, ("evidence", "summary"))
    summary = replay_legacy(case, artifact["evidence"])
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("F16 legacy artifact differs from replay")
    return summary
