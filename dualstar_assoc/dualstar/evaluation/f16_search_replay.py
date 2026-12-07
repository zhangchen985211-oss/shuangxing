"""Independent replay for the artificial F16 search; no solver imports."""

from fractions import Fraction
from functools import lru_cache
from itertools import product

from dualstar.evaluation.f16_cell_replay import rotation_margin, verify_cell_exclusion, vertex_enclosures
from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.f16_search_contract import SearchCase, make_contract, read_vector
from dualstar.utils import canonical_hash


_CENTER_TOLERANCE = Fraction(1, 2**36)


def _expected_coverage(split_budget):
    leaves = {f"R{index:02}": (((Fraction(-1), Fraction(1)),) * 3,
                              tuple(a + b for a, b in zip("xyz", signs, strict=True)))
              for index, signs in enumerate(product("-+", repeat=3))}
    nodes, midpoints, split_order = {}, {}, []

    def record(key, box, vertices, children=(), axis=None):
        nodes[key] = {
            "rotation_lower": [[a.numerator, a.denominator] for a, _ in box],
            "rotation_upper": [[b.numerator, b.denominator] for _, b in box],
            "translation_vertices": list(vertices), "children": list(children), "split_axis": axis,
        }

    def midpoint(left, right):
        edge = sorted((left, right))
        key = "m_" + canonical_hash(edge)
        midpoints[key] = edge
        return key

    key = "R07"
    for depth in range(split_budget):
        box, vertices = leaves.pop(key)
        axis = None
        if depth % 2:
            a, b, c = vertices
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            parts = [(box, t) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
            next_index = 3
        else:
            widths = [b - a for a, b in box]
            axis = widths.index(max(widths))
            lo, hi = box[axis]
            mid = lo + widths[axis] / 2
            parts = [(box[:axis] + (bounds,) + box[axis + 1:], vertices)
                     for bounds in ((lo, mid), (mid, hi))]
            next_index = 1 if depth < 6 else 0
        kids = [f"{key}/{index}" for index in range(len(parts))]
        record(key, box, vertices, kids, axis)
        leaves.update(zip(kids, parts, strict=True))
        split_order.append(key)
        key = kids[next_index]
    for key, (box, vertices) in leaves.items():
        record(key, box, vertices)
    return {"nodes": nodes, "midpoints": midpoints, "split_order": split_order, "frontier_ids": sorted(leaves)}


def _records(record, fields):
    if type(record) is not dict or set(record) != set(fields):
        raise ValueError("Unexpected F16 search evidence fields")


def _indexed_proofs(proofs, case, field):
    if type(proofs) is not list:
        raise ValueError("Invalid F16 proof list")
    previous = (-1, -1, -1)
    n_a, n_b = case.shape
    for row in proofs:
        _records(row, ("key", field))
        key = row["key"]
        if (type(key) is not list or len(key) != 3 or any(type(x) is not int for x in key)
                or key[0] not in case.epochs or not 0 <= key[1] < n_a or not 0 <= key[2] < n_b
                or tuple(key) <= previous):
            raise ValueError("Invalid, duplicated or unordered F16 epoch/edge proof")
        previous = tuple(key)
        yield previous, read_vector(row[field], 3), row


def _checked_quaternion(node, record):
    q = read_vector(record["quaternion_wxyz"], 4)
    if rotation_margin(node, q).center_error_upper_rad > _CENTER_TOLERANCE:
        raise ValueError("F16 proposal is not at the registered rotation center")
    return q


def _pose_graph(case, node, midpoints, record):
    _records(record, ("cell_id", "quaternion_wxyz", "baseline_a", "witnesses"))
    q = _checked_quaternion(node, record)
    baseline = read_vector(record["baseline_a"], 3)
    boxes = vertex_enclosures(node["translation_vertices"], midpoints)
    for value, column in zip(baseline, zip(*boxes, strict=True), strict=True):
        if not (sum(x.lower for x in column) - _CENTER_TOLERANCE <= value
                <= sum(x.upper for x in column) + _CENTER_TOLERANCE):
            raise ValueError("F16 proposal is not at the registered spherical center")
    epoch_graphs = {k: set() for k in case.epochs}
    for (k, i, j), point, _ in _indexed_proofs(record["witnesses"], case, "point_a"):
        if not verify_witness(case.bearing_a[k][i], case.bearing_b[k][j], q, baseline, case.epsilon_rad, point):
            raise ValueError("F16 point witness does not replay at its recorded pose")
        epoch_graphs[k].add((i, j))
    return set.intersection(*epoch_graphs.values())


def checked_exclusions(case, node, midpoints, record, *, reject_unproved=True):
    _records(record, ("cell_id", "quaternion_wxyz", "exclusions"))
    q = _checked_quaternion(node, record)
    accepted = []
    for (k, i, j), normal, proof in _indexed_proofs(record["exclusions"], case, "normal_a"):
        if verify_cell_exclusion(case.bearing_a[k][i], case.bearing_b[k][j], q, node, midpoints,
                                 case.epsilon_rad, normal):
            accepted.append(proof)
        elif reject_unproved:
            raise ValueError("F16 cell exclusion has no conservative separation proof")
    return accepted


def _axis_exclusions(case, edges):
    # For a unit baseline, ||E||_F^2=2 and ||E||_2=1. The angular error at
    # either end perturbs each epipolar product by at most epsilon. All nine
    # coordinate products bounded by 2*epsilon would contradict the norm.
    if len(case.epochs) < 9 or 36 * Fraction(case.epsilon_rad)**2 >= 2:
        return set()

    def axis(ray):
        nonzero = [i for i, coordinate in enumerate(ray) if coordinate]
        return nonzero[0] if len(nonzero) == 1 else None

    excluded = set()
    for i, j in edges:
        seen = {(axis(case.bearing_a[k][i]), axis(case.bearing_b[k][j])) for k in case.epochs}
        if all(pair in seen for pair in product(range(3), repeat=2)):
            excluded.add((i, j))
    return excluded


def _max_matching(shape, graph):
    """Integer enumeration with a used-column mask; deterministic on ties."""
    n_a, n_b = shape

    @lru_cache(maxsize=None)
    def visit(i, used):
        if i == n_a:
            return ()
        choices = [visit(i + 1, used)]
        for j in range(n_b):
            if (i, j) in graph and not used & (1 << j):
                choices.append(((i, j),) + visit(i + 1, used | (1 << j)))
        return min(choices, key=lambda matching: (-len(matching), matching))

    return visit(0, 0)


def _scheduled_records(records, cell_ids, stage):
    if (type(records) is not list or any(type(row) is not dict for row in records)
            or [row.get("cell_id") for row in records] != cell_ids):
        raise ValueError(f"F16 {stage} records do not match the registered search budget and order")
    return {row["cell_id"]: row for row in records}


def replay_search(case: SearchCase, evidence: dict) -> dict:
    """Rebuild global bounds and identity state directly from accepted evidence."""
    _records(evidence, ("contract", "coverage", "poses", "cells"))
    if canonical_hash(evidence["contract"]) != canonical_hash(make_contract(case)):
        raise ValueError("F16 input, budget or source version changed")
    coverage = _expected_coverage(case.split_budget)
    if canonical_hash(coverage) != canonical_hash(evidence["coverage"]):
        raise ValueError("F16 search coverage differs from its independent reconstruction")
    nodes, midpoints, frontier = (coverage[k] for k in ("nodes", "midpoints", "frontier_ids"))
    pose_ids = sorted(nodes, key=lambda key: (key.count("/"), key))[:case.pose_budget]
    bounded_ids = sorted(frontier, key=lambda key: (-key.count("/"), key))[:case.cell_budget]
    poses = _scheduled_records(evidence["poses"], pose_ids, "pose")
    cells = _scheduled_records(evidence["cells"], bounded_ids, "cell")

    n_a, n_b = shape = case.shape
    complete = set(product(range(n_a), range(n_b)))
    graphs = {key: _pose_graph(case, nodes[key], midpoints, pose) for key, pose in poses.items()}
    best_id, best = None, ()
    for key, graph in graphs.items():
        match = _max_matching(shape, graph)
        if len(match) > len(best) or (len(match) == len(best) and match < best):
            best_id, best = key, match

    full = len(best) == n_a == n_b
    global_exclusions = _axis_exclusions(case, complete)
    competing_upper = [0] * len(best) if full else None
    active, local_exclusions = {}, 0
    for key in frontier:
        if key in cells:
            deleted = checked_exclusions(case, nodes[key], midpoints, cells[key])
            local_exclusions += len(deleted)
            # Each deleted edge need only fail in one epoch; equivalently,
            # intersect the retained epoch graphs before any matching.
            graph = complete - global_exclusions - {tuple(row["key"][1:]) for row in deleted}
        else:
            graph = complete
        upper = len(_max_matching(shape, graph))
        forbidden = [len(_max_matching(shape, graph - {edge})) for edge in best] if full else None
        if full:
            competing_upper = [max(a, b) for a, b in zip(competing_upper, forbidden, strict=True)]
        active[key] = {"bounded": key in cells, "upper": upper, "forbidden_upper": forbidden}

    upper = max(row["upper"] for row in active.values())
    if upper < len(best):
        raise ValueError("F16 global bounds contradict a replayed witness")
    competition = None
    identity = "not_applicable"
    if full:
        alternative = None
        for key, graph in graphs.items():
            for index, edge in enumerate(best):
                match = _max_matching(shape, graph - {edge})
                if len(match) > competing_upper[index]:
                    raise ValueError("F16 forbidden-edge bound contradicts a replayed witness")
                if len(match) == n_a and alternative is None:
                    alternative = {"pose_cell": key, "mapping": [list(pair) for pair in match]}
        competition = {"upper": max(competing_upper), "forbidden_edge_upper": competing_upper,
                       "alternative": alternative}
        identity = "ambiguous" if alternative else "excluded" if competition["upper"] < n_a else "unresolved"

    return {
        "state": "candidate_match" if best else "undetermined",
        "identity": identity, "confirmation_policy": "artificial_candidate_only",
        "lower": len(best), "upper": upper, "cardinality_gap": upper - len(best),
        "pose_cell": best_id, "mapping": [list(edge) for edge in best],
        "competition": competition, "frontier": active, "splits": len(coverage["split_order"]),
        "poses_checked": len(poses), "cells_checked": len(cells), "cells_unchecked": len(frontier) - len(cells),
        "local_epoch_exclusions": local_exclusions,
        "axis_excluded_edges": [list(edge) for edge in sorted(global_exclusions)],
        "stop_reasons": ["split_budget", *(["pose_budget"] if len(poses) < len(nodes) else []),
                         *(["cell_budget"] if len(cells) < len(frontier) else [])],
    }


def replay_artifact(case: SearchCase, artifact: dict) -> dict:
    _records(artifact, ("evidence", "summary"))
    summary = replay_search(case, artifact["evidence"])
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("Published F16 search result disagrees with independent replay")
    return summary
