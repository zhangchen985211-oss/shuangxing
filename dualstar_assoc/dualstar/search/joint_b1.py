"""Float64 prototype of a same-pose, multi-epoch Bernstein edge bound."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from dualstar.schema import TrackletBatch

from .b0 import b0_cost_lower
from .b1 import residual_bernstein
from .pose_charts import PoseCell


@dataclass(frozen=True)
class JointB1Result:
    pair_observation_lower: NDArray[np.float64]
    pair_edge_lower: NDArray[np.float64]
    baseline_edge_lower: NDArray[np.float64]
    edge_lower: NDArray[np.float64]
    rotation_norm_upper: float
    translation_norm_upper: float
    precision_mode: str = "prototype_float64"
    bound_status: str = "numerical_bound_only"
    interval_certified: bool = False


def _up(value):
    return np.nextafter(value, np.inf)


def _down(value):
    return np.nextafter(value, -np.inf)


def _dist_zero(lower, upper):
    return np.where(lower > 0., np.maximum(0., _down(lower)),
                    np.where(upper < 0., np.maximum(0., _down(-upper)), 0.))


def _norm_square_upper(squares):
    total = 1.
    for square in squares:
        total = _up(total + _up(square))
    return total


def _pair_observation_lower(coefficients, variance_upper, pair, dq_upper, dt_upper, v_floor):
    p, q = pair
    if (type(p) is not int or type(q) is not int or not 0 <= p < q < len(coefficients)
            or any(not math.isfinite(x) for x in (dq_upper, dt_upper, v_floor))
            or min(dq_upper, dt_upper) < 1 or v_floor <= 0):
        raise ValueError("Invalid epoch pair or positive upper bound")
    if (coefficients.ndim != 8 or coefficients.shape[-5:] != (3, 3, 3, 2, 2)
            or coefficients.shape[:3] != variance_upper.shape
            or not np.isfinite(coefficients).all() or not np.isfinite(variance_upper).all()
            or np.any(variance_upper < 0)):
        raise ValueError("Invalid Bernstein net or variance upper envelope")
    left, right = coefficients[p], coefficients[q]
    plus, minus = left + right, left - right
    axes = (-5, -4, -3, -2, -1)
    plus_delta = _dist_zero(_down(plus.min(axis=axes)), _up(plus.max(axis=axes)))
    minus_delta = _dist_zero(_down(minus.min(axis=axes)), _up(minus.max(axis=axes)))
    delta = np.maximum(plus_delta, minus_delta)

    vp = np.maximum(variance_upper[p], v_floor)
    vq = np.maximum(variance_upper[q], v_floor)
    variance_sum = _up(vp + vq)
    denominator = _up(_up(_up(dq_upper * dq_upper) * dt_upper) * variance_sum)
    numerator = np.maximum(0., _down(delta * delta))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = np.maximum(0., _down(numerator / denominator))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite joint lower bound")
    return result


def _edge_envelope(baseline_observation, pair_observation):
    baseline = np.asarray(baseline_observation, dtype=np.float64)
    pairs = np.asarray(pair_observation, dtype=np.float64)
    k, n_a, n_b = baseline.shape
    if pairs.shape != (k, k, n_a, n_b):
        raise ValueError("Pair-bound tensor has the wrong shape")
    with np.errstate(over="ignore", invalid="ignore"):
        base_edge = baseline.sum(axis=0)
        pair_edges = np.broadcast_to(base_edge, pairs.shape).copy()
        result = base_edge.copy()
        for p in range(k):
            for q in range(p + 1, k):
                other = [epoch for epoch in range(k) if epoch not in (p, q)]
                edge = pairs[p, q] + baseline[other].sum(axis=0) if other else pairs[p, q]
                pair_edges[p, q] = pair_edges[q, p] = edge
                result = np.maximum(result, edge)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite aggregated joint edge bound")
    return pair_edges, result


def joint_b1_cost_lower(batch: TrackletBatch, cell: PoseCell, *, v_floor: float = 1e-24) -> JointB1Result:
    """Return an experimental pairwise-epoch edge envelope, without search integration.

    At most one epoch pair contributes to any edge alternative. Remaining epochs
    retain the existing per-epoch lower bound, so overlapping pair constraints
    are never summed. All fields remain explicitly non-certified float64 values.
    """
    if not math.isfinite(v_floor) or v_floor <= 0:
        raise ValueError("v_floor must be finite and positive")
    # B0 computes an unused edge sum as well. Validate the actual variance and
    # single/pair edge envelopes below, including overflows during aggregation.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        b0 = b0_cost_lower(batch, cell, v_floor=v_floor)
    if not np.isfinite(b0.variance_upper).all() or np.any(b0.variance_upper < v_floor):
        raise ValueError("Invalid B0 variance upper envelope")
    coefficients = residual_bernstein(batch, cell)
    if not np.isfinite(coefficients).all():
        raise ValueError("Non-finite residual polynomial coefficients")

    # Reuse the one net for both bounds. Keep the baseline arithmetic identical
    # to frozen B1; the nextafter operations in the joint term do not enclose
    # preceding numerical B0 and Bernstein computations.
    maxima = [max(lo**2, hi**2) for lo, hi in zip(cell.lower, cell.upper, strict=True)]
    dq, dt = sum(maxima[:3]) + 1., sum(maxima[3:]) + 1.
    axes = (-5, -4, -3, -2, -1)
    lo, hi = coefficients.min(axis=axes), coefficients.max(axis=axes)
    baseline_b1 = np.where((lo <= 0.) & (hi >= 0.), 0., np.minimum(np.abs(lo), np.abs(hi))) / (dq * np.sqrt(dt))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        baseline_observation = np.maximum(b0.residual_abs_lower, baseline_b1)**2 / b0.variance_upper
    if not np.isfinite(baseline_observation).all():
        raise ValueError("Non-finite per-epoch baseline lower bound")

    dq_upper = _norm_square_upper([max(lo*lo, hi*hi) for lo, hi in zip(cell.lower[:3], cell.upper[:3], strict=True)])
    dt_upper = _norm_square_upper([max(lo*lo, hi*hi) for lo, hi in zip(cell.lower[3:], cell.upper[3:], strict=True)])
    pairs = np.zeros((batch.k, batch.k, batch.n_a, batch.n_b), dtype=np.float64)
    for p in range(batch.k):
        for q in range(p + 1, batch.k):
            joint = _pair_observation_lower(coefficients, b0.variance_upper, (p, q), dq_upper, dt_upper, v_floor)
            pairs[p, q] = pairs[q, p] = joint
    pair_edges, result = _edge_envelope(baseline_observation, pairs)
    return JointB1Result(pairs, pair_edges, baseline_observation.sum(axis=0), result, dq_upper, dt_upper)
