"""First-order per-observation covariance whitening for v4 candidates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .objective import ObjectiveValue

VERSION = "objective_v2"
V_FLOOR = 1e-24
BASIS_ATOL = 1e-10
COVARIANCE_SYMMETRY_RTOL = 8 * np.finfo(float).eps


def _readonly(array):
    result = np.array(array, copy=True)
    result.flags.writeable = False
    return result


def validated_covariance(value, shape):
    """Reject missing/bad matrices; symmetrize only at round-off scale."""
    cov = np.asarray(value, dtype=float)
    if cov.shape != shape or not np.isfinite(cov).all():
        raise ValueError("Invalid covariance shape or non-finite entry")
    transposed = cov.swapaxes(-1, -2)
    scale = np.max(np.abs(cov), axis=(-1, -2))
    difference = np.max(np.abs(cov - transposed), axis=(-1, -2))
    if np.any(difference > COVARIANCE_SYMMETRY_RTOL * scale):
        raise ValueError("Asymmetric covariance")
    adjusted = difference != 0
    sym = np.where(adjusted[..., None, None], 0.5 * cov + 0.5 * transposed, cov)
    try:
        factor = np.linalg.cholesky(sym)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance is not positive definite") from exc
    if not np.isfinite(factor).all() or np.any(factor.diagonal(axis1=-2, axis2=-1) <= 0):
        raise ValueError("Invalid covariance factor")
    return sym, factor, adjusted


@dataclass(frozen=True, eq=False)
class CovariantRays:
    bearing: NDArray
    tangent: NDArray
    covariance: NDArray
    factor: NDArray = field(init=False)
    symmetrized: NDArray = field(init=False)

    def __post_init__(self):
        b, t = (np.asarray(x, dtype=float) for x in (self.bearing, self.tangent))
        if b.ndim != 2 or b.shape[1] != 3 or not len(b) or t.shape != (len(b), 3, 2):
            raise ValueError("Incompatible bearing or tangent basis shape")
        if not np.isfinite(b).all() or not np.isfinite(t).all():
            raise ValueError("Non-finite bearing or tangent basis")
        if (not np.allclose(np.linalg.norm(b, axis=1), 1., atol=BASIS_ATOL, rtol=0)
                or not np.allclose(t.swapaxes(1, 2) @ t, np.eye(2), atol=BASIS_ATOL, rtol=0)
                or not np.allclose(np.einsum("mij,mi->mj", t, b), 0., atol=BASIS_ATOL, rtol=0)):
            raise ValueError("Expected unit bearings and an orthonormal tangent basis")
        cov, factor, adjusted = validated_covariance(self.covariance, (len(b), 2, 2))
        for key, value in (("bearing", b), ("tangent", t), ("covariance", cov),
                           ("factor", factor), ("symmetrized", adjusted)):
            object.__setattr__(self, key, _readonly(value))


@dataclass(frozen=True, eq=False)
class CovariantPairs:
    a: CovariantRays
    b: CovariantRays
    mapping: tuple[int, ...]
    order_b: NDArray = field(init=False)

    def __post_init__(self):
        mapping = tuple(self.mapping)
        n, m = len(mapping), len(self.a.bearing)
        if (not n or m % n or len(self.b.bearing) != m
                or any(type(x) is not int for x in mapping) or sorted(mapping) != list(range(n))):
            raise ValueError("Expected an epoch-major full permutation of B columns")
        object.__setattr__(self, "mapping", mapping)
        object.__setattr__(self, "order_b", _readonly(np.arange(m).reshape(-1, n)[:, mapping].ravel()))

    @property
    def m(self):
        return len(self.a.bearing)

    @property
    def bearing_a(self):
        return self.a.bearing

    @property
    def bearing_b(self):
        return self.b.bearing[self.order_b]


def residual_components(matrix, observations: CovariantPairs):
    """Compute r, g_A^T Sigma_A g_A + g_B^T Sigma_B g_B, and signed white r.

    The caller supplies the same E scale as v1 (from a unit translation).
    This function never rescales E or replaces invalid covariances with a floor.
    """
    e = np.asarray(matrix, dtype=float)
    if e.shape != (3, 3) or not np.isfinite(e).all():
        raise ValueError("Expected a finite 3x3 essential matrix")
    a, b, order = observations.a, observations.b, observations.order_b
    ua, ub = a.bearing, b.bearing[order]
    ea, etb = ua @ e.T, ub @ e
    r = np.sum(ub * ea, axis=1)
    ga = np.einsum("mji,mj->mi", a.tangent, etb)
    gb = np.einsum("mji,mj->mi", b.tangent[order], ea)
    # Sigma = L L^T, so these squared norms avoid cancellation in g^T Sigma g.
    la = np.einsum("mji,mj->mi", a.factor, ga)
    lb = np.einsum("mji,mj->mi", b.factor[order], gb)
    variance = np.sum(la * la, axis=1) + np.sum(lb * lb, axis=1)
    return r, variance, r / np.sqrt(np.maximum(variance, V_FLOOR))


def objective_v2(matrix, observations: CovariantPairs) -> ObjectiveValue:
    r, v, white = residual_components(matrix, observations)
    cost = float(white @ white)
    return ObjectiveValue(cost, cost / (observations.m - 5) if observations.m > 5 else None, r, v, white)
