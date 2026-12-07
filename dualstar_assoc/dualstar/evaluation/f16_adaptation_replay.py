"""Independent checks for F16 adaptation evidence, with no solver imports."""

from fractions import Fraction
from functools import cache
from itertools import permutations, product

from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.evaluation.f16_search_replay import (
    _expected_coverage, _indexed_proofs, _max_matching, _pose_graph, _records, _scheduled_records,
    checked_exclusions,
)
from dualstar.f16_adaptation_contract import comparison_contract
from dualstar.f16_search_contract import read_vector
from dualstar.utils import canonical_hash


def _fit_graph(case, record):
    if "unavailable" in record:
        _records(record, ("cell_id", "unavailable"))
        if record["unavailable"] is not True:
            raise ValueError("Invalid unavailable pose marker")
        return set()
    _records(record, ("cell_id", "quaternion_wxyz", "baseline_a", "witnesses"))
    q, b = read_vector(record["quaternion_wxyz"], 4), read_vector(record["baseline_a"], 3)
    graphs = {k: set() for k in case.epochs}
    for (k, i, j), point, _ in _indexed_proofs(record["witnesses"], case, "point_a"):
        if not verify_witness(case.bearing_a[k][i], case.bearing_b[k][j], q, b, case.epsilon_rad, point):
            raise ValueError("Fitted point does not replay at the recorded common pose")
        graphs[k].add((i, j))
    return set.intersection(*graphs.values())


def _obstruction(case, mapping, proof):
    """Certify a necessary epipolar condition fails for the entire pose domain.

    A feasible oriented match gives |v_hat^T E u_hat| <= 2*epsilon since
    the exact rays satisfy the epipolar equation, each unit ray changes by at
    most epsilon in Euclidean norm and ||E||_2=1. Scaling the observed rays
    by their L1 norms can only decrease this bound. For nine selected rows A,
    an exact inverse B implies ||vec(E)||^2 <= (2*epsilon)^2 sum_i ||B_i||_1^2.
    A strict right-hand side < 2 contradicts ||E||_F^2=2. No claim is made
    about smaller matchings or about mappings without such a certificate.
    """
    _records(proof, ("rows", "inverse"))
    indices, inverse = proof["rows"], proof["inverse"]
    n = case.shape[0]
    if (type(indices) is not list or len(indices) != 9
            or any(type(x) is not int or not 0 <= x < n * len(case.epochs) for x in indices)
            or indices != sorted(set(indices)) or type(inverse) is not list or len(inverse) != 9):
        raise ValueError("Invalid all-domain obstruction matrix shape or rows")
    inverse = [read_vector(row, 9) for row in inverse]
    for r, index in enumerate(indices):
        k, i = case.epochs[index // n], index % n
        u, v = case.bearing_a[k][i], case.bearing_b[k][mapping[i]]
        denominator = sum(abs(x) for x in u) * sum(abs(y) for y in v)
        coefficients = [Fraction(x * y, denominator) for y in v for x in u]
        for c, column in enumerate(zip(*inverse, strict=True)):
            if sum(a * b for a, b in zip(coefficients, column, strict=True)) != (r == c):
                raise ValueError("All-domain obstruction inverse disagrees with public rays")
    if (2 * Fraction(case.epsilon_rad))**2 * sum(sum(map(abs, row))**2 for row in inverse) >= 2:
        raise ValueError("All-domain obstruction does not give a strict contradiction")


def _exclusions(case, records, all_mappings, budget):
    if type(records) is not list or len(records) != budget:
        raise ValueError("All-domain obstruction attempts do not match the registered prefix")
    excluded = set()
    for record, mapping in zip(records, all_mappings[:budget], strict=True):
        _records(record, ("mapping", "certificate"))
        row = record["mapping"]
        if type(row) is not list or any(type(x) is not int for x in row) or tuple(row) != mapping:
            raise ValueError("All-domain obstruction attempts must be a canonical mapping prefix")
        if record["certificate"] is not None:
            _obstruction(case, mapping, record["certificate"])
            excluded.add(mapping)
    return excluded


def replay_adaptation(case, evidence, arm, *, cutoff=False):
    """Rebuild each cell's conservative upper bound, and a same-pose lower bound."""
    _records(evidence, ("contract", "coverage", "poses", "cells", "obstructions"))
    contract = comparison_contract(case, arm, cutoff=cutoff)
    if canonical_hash(evidence["contract"]) != canonical_hash(contract):
        raise ValueError("F16 adaptation changed its input, source, or budget")
    coverage = _expected_coverage(case.split_budget)
    if canonical_hash(evidence["coverage"]) != canonical_hash(coverage):
        raise ValueError("F16 adaptation coverage does not reconstruct")
    nodes, midpoints, frontier = (coverage[k] for k in ("nodes", "midpoints", "frontier_ids"))
    pose_ids = sorted(nodes, key=lambda key: (key.count("/"), key))[:case.pose_budget]
    if arm != "centers":
        pose_ids = [*pose_ids[:-4], *(f"fit-{i}" for i in range(4))]
    cell_ids = sorted(frontier, key=lambda key: (-key.count("/"), key))[:case.cell_budget]
    poses = _scheduled_records(evidence["poses"], pose_ids, "adaptation pose")
    cells = _scheduled_records(evidence["cells"], cell_ids, "adaptation cell")
    graphs = {key: _pose_graph(case, nodes[key], midpoints, row) if key in nodes else _fit_graph(case, row)
              for key, row in poses.items()}

    n, m = shape = case.shape
    if n != m or not 1 <= n <= 5:
        raise ValueError("Expected a small square F16 comparison")
    complete = frozenset(product(range(n), range(n)))
    all_mappings = tuple(permutations(range(n)))
    map_edges = {mapping: frozenset(enumerate(mapping)) for mapping in all_mappings}
    excluded = _exclusions(case, evidence["obstructions"], all_mappings, contract["obstruction_budget"])
    survivors = sorted(set(all_mappings) - excluded)

    @cache
    def max_matching(graph):
        return _max_matching(shape, graph)

    best, best_pose = (), None
    for key, graph in graphs.items():
        candidate = max_matching(frozenset(graph))
        if (-len(candidate), candidate) < (-len(best), best):
            best, best_pose = candidate, key

    @cache
    def cell_bounds(graph):
        full_options = tuple(mapping for mapping in survivors if map_edges[mapping] <= graph)
        upper = min(len(max_matching(graph)), n if full_options else n - 1)
        alternative_uppers = None
        if len(best) == n:
            alternative_uppers = [
                min(len(max_matching(graph - {edge})), n if any(edge not in map_edges[m] for m in full_options) else n - 1)
                for edge in best
            ]
        return upper, alternative_uppers, full_options

    active, epoch_deletions, possible_full = {}, 0, set()
    for key in frontier:
        deleted = checked_exclusions(case, nodes[key], midpoints, cells[key]) if key in cells else ()
        epoch_deletions += len(deleted)
        # An unchecked cell has the complete edge graph. Only a checked
        # all-pose mapping obstruction can remove a full mapping there.
        graph = complete - {tuple(row["key"][1:]) for row in deleted}
        upper, forbidden, options = cell_bounds(graph)
        possible_full.update(options)
        active[key] = {"bounded": key in cells, "upper": upper, "forbidden_upper": forbidden}
    upper = max(row["upper"] for row in active.values())
    if upper < len(best):
        raise ValueError("F16 adaptation global upper contradicts an accepted witness")
    for graph in graphs.values():
        if any(edges <= graph and mapping not in possible_full for mapping, edges in map_edges.items()):
            raise ValueError("F16 adaptation eliminated a witnessed full mapping")

    competition, identity = None, "not_applicable"
    if len(best) == n:
        forbidden = [max(row["forbidden_upper"][i] for row in active.values()) for i in range(n)]
        alternative = None
        for key, graph in graphs.items():
            for i, edge in enumerate(best):
                match = max_matching(frozenset(graph - {edge}))
                if len(match) > forbidden[i]:
                    raise ValueError("F16 adaptation competition bound contradicts a witnessed alternative")
                if len(match) == n and alternative is None:
                    alternative = {"pose_id": key, "mapping": [list(edge) for edge in match]}
        competition = {"upper": max(forbidden), "forbidden_edge_upper": forbidden, "alternative": alternative}
        identity = "ambiguous" if alternative else "excluded" if max(forbidden) < n else "unresolved"

    return {
        "interval": [len(best), upper], "pose_id": best_pose, "mapping": [list(edge) for edge in best],
        "state": "candidate_match" if best else "undetermined", "identity": identity,
        "confirmation_policy": "artificial_candidate_only", "competition": competition,
        "coverage": {"root_count": 8, "node_count": len(nodes), "splits": len(coverage["split_order"]),
                     "frontier_count": len(frontier), "unchecked_cells": len(frontier) - len(cells)},
        "pose_count": len(poses), "cell_count": len(cells), "local_epoch_exclusions": epoch_deletions,
        "obstruction_attempts": len(evidence["obstructions"]), "obstruction_exclusions": len(excluded),
        "full_mapping_scan_complete": len(evidence["obstructions"]) == len(all_mappings),
        "possible_full_mappings": [list(mapping) for mapping in sorted(possible_full)],
        "frontier": active,
    }
