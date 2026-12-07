"""Evaluate a real middle exposure on the endpoint-only rank-two proxy."""

from itertools import permutations
import math

import numpy as np

from dualstar.baselines import g0_v4_k3_joint as joint, g0_v4_rank as rank
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, objective_v2
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

WIDTH = rank.v1.BEAM_WIDTH
PROTECTED = 16


def _middle_rays(rays, n):
    mid = slice(n, 2 * n)
    return CovariantRays(rays.bearing[mid], rays.tangent[mid], rays.covariance[mid])


def _costs(batch, middle, stop):
    n = len(batch.ids_a)
    a, ta = rank._normalize(batch.rays_a.bearing)
    b, tb = rank._normalize(batch.rays_b.bearing)
    middle_a = _middle_rays(middle.a, n)
    middle_b = _middle_rays(middle.b, n)
    for mapping in permutations(range(n)):
        rank.v1._check(stop)
        endpoints = batch.observations(mapping)
        matrix = rank._rank2_matrix(a, ta, b[endpoints.order_b], tb)
        norm = np.linalg.norm(matrix)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid rank-two sorting matrix")
        matrix = matrix * (math.sqrt(2.) / norm)
        j_end = objective_v2(matrix, endpoints).J
        j_mid = objective_v2(matrix, CovariantPairs(middle_a, middle_b, mapping)).J
        if not math.isfinite(j_end + j_mid):
            raise ValueError("Non-finite ranking cost")
        yield j_end, mapping, j_mid


def rank_orders(batch, middle_document, *, deadline):
    """Return the baseline and proposed orders with endpoint and middle costs."""
    if (not isinstance(batch, CandidateBatch) or not math.isfinite(deadline)
            or len(batch.ids_a) not in SUPPORTED_N or len(batch.ids_a) != len(batch.ids_b)
            or batch.exposures != joint.ENDPOINTS):
        raise ValueError("Expected an admitted endpoint batch and finite monotonic deadline")
    if middle_document is None:
        original = sorted((j_end, mapping, None) for j_end, mapping in rank._rankings(batch, "norm_r2", deadline))
        proposed = original
    else:
        middle = joint.attach_middle(batch, middle_document)
        original = sorted(_costs(batch, middle, deadline))
        proposed = original[:PROTECTED] + sorted(original[PROTECTED:], key=lambda row: (row[0] + row[2], row[0], row[1]))
    rank.v1._check(deadline)
    return original, proposed
