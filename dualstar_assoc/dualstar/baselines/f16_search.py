"""Deterministic pose and separator proposals for the artificial F16 search."""

from fractions import Fraction
from functools import cache
from math import cos, hypot, pi, sin

import numpy as np

from dualstar.baselines.f16_coverage import _ledger, _split
from dualstar.baselines.f16_local import fixed_pose_bounds, triangle_upper_bound
from dualstar.f16_search_contract import SearchCase, vector_record
from dualstar.schema import TrackletBatch


def partition(case: SearchCase) -> dict:
    ledger = _ledger({})
    cell_id = "R07"
    for depth in range(case.split_budget):
        _split(ledger, cell_id)
        index = 3 if depth % 2 else int(depth < 6)
        cell_id = ledger["nodes"][cell_id]["children"][index]
    del ledger["contract"]
    return ledger


def batch_from_case(case: SearchCase) -> TrackletBatch:
    a, b = np.array(case.bearing_a, dtype=float), np.array(case.bearing_b, dtype=float)
    epochs = np.arange(len(a))
    times_a, times_b = (np.repeat(epochs[:, None], side.shape[1], axis=1) for side in (a, b))
    return TrackletBatch(
        case.name, epochs, times_a, times_b, np.arange(a.shape[1]), np.arange(b.shape[1]), a, b,
        np.ones(a.shape[:2], dtype=bool), np.ones(b.shape[:2], dtype=bool),
        np.full(a.shape[:2], case.epsilon_rad), np.full(b.shape[:2], case.epsilon_rad),
        "artificial_integer_rays",
    )


def _cell_center(node, midpoints):
    lo, hi = (tuple(Fraction(*x) for x in node[key]) for key in ("rotation_lower", "rotation_upper"))
    center = tuple(float((a + b) / 2) for a, b in zip(lo, hi, strict=True))
    length = hypot(*center)
    scale = sin(pi * length / 2) / length if length else pi / 2
    q = (cos(pi * length / 2), *(scale * x for x in center))
    radius = pi * hypot(*(float((b - a) / 2) for a, b in zip(lo, hi, strict=True)))

    @cache
    def ray(key):
        if key in midpoints:
            x, y = (ray(member) for member in midpoints[key])
            vector = tuple(a + b for a, b in zip(x, y, strict=True))
            return tuple(v / hypot(*vector) for v in vector)
        return tuple((1 if key[1] == "+" else -1) if axis == key[0] else 0 for axis in "xyz")

    vertices = tuple(ray(key) for key in node["translation_vertices"])
    return q, radius, vertices


def propose_pose(case, batch, cell_id, node, midpoints):
    q, _, vertices = _cell_center(node, midpoints)
    baseline = tuple(map(sum, zip(*vertices, strict=True)))
    bounds = fixed_pose_bounds(batch, q, baseline, epsilon_rad=case.epsilon_rad,
                              first_epoch=case.mode == "first_epoch")
    return {
        "cell_id": cell_id, "quaternion_wxyz": vector_record(q), "baseline_a": vector_record(baseline),
        "witnesses": [{"key": list(key), "point_a": vector_record(edge.witness.point_a)}
                      for key, edge in bounds.evidence.items() if edge.witness is not None],
    }


def propose_cell(case, batch, cell_id, node, midpoints):
    q, radius, vertices = _cell_center(node, midpoints)
    evidence = {"cell_id": cell_id, "quaternion_wxyz": vector_record(q), "exclusions": []}
    # The float relaxation only proposes separators. Replay recomputes its
    # own outer bounds for the rotation and for the exact spherical vertices.
    relaxed = case.epsilon_rad + radius
    if relaxed < pi / 2:
        bounds = triangle_upper_bound(batch, q, vertices, epsilon_rad=case.epsilon_rad,
                                      epsilon_b_rad=relaxed, first_epoch=case.mode == "first_epoch")
        evidence["exclusions"] = [
            {"key": list(key), "normal_a": vector_record(edge.exclusion.normal_a)}
            for key, edge in bounds.evidence.items() if edge.exclusion is not None
        ]
    return evidence
