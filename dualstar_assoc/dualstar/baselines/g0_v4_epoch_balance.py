"""Used-development shortlist ablation for the two frozen exposures."""

from itertools import permutations
import math

import numpy as np

from dualstar.baselines import g0_v4 as base
from dualstar.baselines.g0_v4_rank import _normalize, _rank2_matrix
from dualstar.geometry.objective_v2 import objective_v2
from dualstar.io.v4_candidate import CandidateBatch, K, SUPPORTED_N

WIDTH = base.BEAM_WIDTH
PROTECTED = 16


def _rankings(batch, stop):
    n = len(batch.ids_a)
    a, ta = _normalize(batch.rays_a.bearing)
    b, tb = _normalize(batch.rays_b.bearing)
    for mapping in permutations(range(n)):
        base._check(stop)
        obs = batch.observations(mapping)
        matrix = _rank2_matrix(a, ta, b[obs.order_b], tb)
        norm = np.linalg.norm(matrix)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid rank-two sorting matrix")
        value = objective_v2(matrix * (math.sqrt(2.) / norm), obs)
        if not math.isfinite(value.J):
            raise ValueError("Non-finite ranking cost")
        first, last = value.whitened[:n], value.whitened[n:]
        yield value.J, mapping, float(first @ first) / n, float(last @ last) / n


def _balance_key(row):
    cost, mapping, first_mean, last_mean = row
    return max(first_mean, last_mean), cost, mapping


def rank_orders(batch, *, deadline):
    """Return the baseline and variant orders from the same rank-two matrices.

    Each row holds (total proxy J, permutation, first mean, last mean).
    The first WIDTH rows of the variant are the fixed 16+16 shortlist.
    """
    if not isinstance(batch, CandidateBatch) or not math.isfinite(deadline):
        raise ValueError("Expected a public CandidateBatch and a finite monotonic deadline")
    n = len(batch.ids_a)
    if (n not in SUPPORTED_N or len(batch.ids_b) != n or len(batch.exposures) != K
            or any(len(rays.bearing) != K * n for rays in (batch.rays_a, batch.rays_b))):
        raise ValueError("Expected two complete epochs of an admitted v4 batch")
    ranked = sorted(_rankings(batch, deadline))  # J, then mapping, as in the frozen norm_r2 sorter.
    balanced = ranked[:PROTECTED] + sorted(ranked[PROTECTED:], key=_balance_key)
    base._check(deadline)
    return ranked, balanced
