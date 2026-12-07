"""Independently verify v3 witnesses and full-mapping obstructions."""

from functools import cache
from itertools import permutations, product

from dualstar.evaluation.f16_adaptation_replay import _exclusions, _fit_graph
from dualstar.evaluation.f16_public_replay import _anchor_graph, _prefix
from dualstar.evaluation.f16_search_replay import (
    _expected_coverage, _max_matching, _pose_graph, _records, checked_exclusions,
)
from dualstar.f16_public_adaptation_contract import FIT_IDS, adaptation_contract, adaptation_schedule, exact_rays
from dualstar.utils import canonical_hash


def replay_adapted_public(case, evidence):
    _records(evidence, ("contract", "coverage", "poses", "cells", "fit_attempts", "obstructions"))
    contract = adaptation_contract(case)
    if canonical_hash(evidence["contract"]) != canonical_hash(contract):
        raise ValueError("F16 public adaptation input or policy changed")
    coverage = _expected_coverage(case.policy.split_budget)
    if canonical_hash(coverage) != canonical_hash(evidence["coverage"]):
        raise ValueError("F16 public adaptation coverage does not reconstruct")
    nodes, midpoints, frontier = (coverage[key] for key in ("nodes", "midpoints", "frontier_ids"))
    pose_ids, cell_ids = adaptation_schedule(case, coverage)
    poses = _prefix(evidence["poses"], pose_ids, "adaptation pose")
    cells = _prefix(evidence["cells"], cell_ids, "adaptation cell")
    attempts, records = evidence["fit_attempts"], evidence["obstructions"]
    if (type(attempts) is not int or not 0 <= attempts <= contract["fit_mapping_budget"]
            or (len(poses) <= 10 and attempts != 0)
            or (cells and len(poses) != len(pose_ids))
            or type(records) is not list or len(records) > contract["obstruction_budget"]
            or (records and (len(poses) != len(pose_ids) or len(cells) != len(cell_ids)))):
        raise ValueError("F16 public adaptation evidence skips a stage or exceeds its budget")
    graphs = {}
    for key, row in poses.items():
        if key.startswith("anchor-"):
            graph = _anchor_graph(case, key, row)
        elif key in FIT_IDS:
            if "unavailable" not in row and not attempts:
                raise ValueError("Fitted pose without a mapping attempt")
            graph = _fit_graph(case, row)
        else:
            graph = _pose_graph(case, nodes[key], midpoints, row)
        graphs[key] = frozenset(graph)

    n = case.shape[0]
    total = contract["fit_mapping_budget"]
    survivors = None
    excluded = set()
    if records:
        mappings = tuple(permutations(range(n)))
        excluded = _exclusions(exact_rays(case), records, mappings, len(records))
        survivors = [frozenset(enumerate(mapping)) for mapping in mappings if mapping not in excluded]
        if any(frozenset(enumerate(mapping)) <= graph for mapping in excluded for graph in graphs.values()):
            raise ValueError("All-domain obstruction contradicts a witnessed full mapping")

    @cache
    def matching(graph):
        return _max_matching(case.shape, graph)

    @cache
    def upper(graph):
        size = len(matching(graph))
        if size == n and survivors is not None and not any(edges <= graph for edges in survivors):
            return n - 1
        return size

    best_id, best = None, ()
    for key, graph in graphs.items():
        candidate = matching(graph)
        if (-len(candidate), candidate) < (-len(best), best):
            best_id, best = key, candidate
    full = len(best) == n
    complete = frozenset(product(range(n), repeat=2))
    active, epoch_deletions = {}, 0
    for key in frontier:
        deleted = checked_exclusions(case, nodes[key], midpoints, cells[key]) if key in cells else []
        epoch_deletions += len(deleted)
        graph = complete - {tuple(row["key"][1:]) for row in deleted}
        active[key] = {"checked": key in cells, "upper": upper(graph),
                       "forbidden_upper": [upper(graph - {edge}) for edge in best] if full else None}
    global_upper = max(row["upper"] for row in active.values())
    if global_upper < len(best):
        raise ValueError("F16 public adaptation upper bound contradicts a verified witness")

    competition, identity = None, "not_applicable"
    if full:
        forbidden = [max(row["forbidden_upper"][i] for row in active.values()) for i in range(n)]
        alternative = None
        for key, graph in graphs.items():
            for i, edge in enumerate(best):
                match = matching(graph - {edge})
                if len(match) > forbidden[i]:
                    raise ValueError("F16 public adaptation competition bound contradicts a verified witness")
                if len(match) == n and alternative is None:
                    alternative = {"pose_id": key, "mapping": case.opaque_pairs(match)}
        competition = {"upper": max(forbidden), "forbidden_edge_upper": forbidden, "alternative": alternative}
        identity = "ambiguous" if alternative else "excluded" if max(forbidden) < n else "unresolved"

    return {"state": "candidate_match" if best else "undetermined", "identity": identity,
            "confirmation_policy": "v3_development_candidate_only", "interval": [len(best), global_upper],
            "pose_id": best_id, "mapping": case.opaque_pairs(best), "competition": competition,
            "frontier": active, "frontier_count": len(frontier), "pose_count": len(poses), "cell_count": len(cells),
            "unchecked_cells": len(frontier) - len(cells), "local_epoch_exclusions": epoch_deletions,
            "witnessed_edges_by_pose": {key: case.opaque_pairs(sorted(graph)) for key, graph in graphs.items()},
            "fit_attempts": attempts, "obstruction_attempts": len(records), "obstruction_exclusions": len(excluded),
            "unattempted_obstructions": total - len(records), "retained_full_mappings": total - len(excluded),
            "logical_budget_complete": (len(poses) == len(pose_ids) and len(cells) == len(cell_ids)
                                        and attempts == total and len(records) == contract["obstruction_budget"])}


def replay_adapted_artifact(case, artifact):
    _records(artifact, ("evidence", "summary"))
    summary = replay_adapted_public(case, artifact["evidence"])
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("F16 public adaptation summary differs from independent replay")
    return summary
