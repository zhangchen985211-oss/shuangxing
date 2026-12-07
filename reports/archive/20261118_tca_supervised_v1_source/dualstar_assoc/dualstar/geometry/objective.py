"""The scene-common isotropic, pose-dependent whitened objective_v1.

No robust loss, pixel thresholds or arbitrary E rescaling are applied here.
q = J/(m-5) is only a normalization, not an exact chi-square statistic.
Anisotropic covariance requires another objective version; v1 uses the public
scene-common sigma_rad values even if additional covariance metadata exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import NDArray

from .essential import tangent_basis

if TYPE_CHECKING:
    from dualstar.schema import TrackletBatch

OBJECTIVE_VERSION = "objective_v1"
DEFAULT_V_FLOOR = 1e-24


@dataclass(frozen=True)
class PairedObservations:
    bearing_a: NDArray
    bearing_b: NDArray
    sigma_a_rad: NDArray
    sigma_b_rad: NDArray
    tangent_a: NDArray
    tangent_b: NDArray
    mapping: tuple[int, ...]

    @property
    def m(self) -> int:
        return len(self.bearing_a)


@dataclass(frozen=True)
class ObjectiveValue:
    J: float
    q: float | None
    residuals: NDArray
    variances: NDArray
    whitened: NDArray


def observations_for_mapping(batch: TrackletBatch, mapping: Sequence[int]) -> PairedObservations:
    """Flatten all epochs in (epoch, A-column) order; mapping contains B columns."""
    mapping = tuple(int(value) for value in mapping)
    if batch.n_a != batch.n_b or len(mapping) != batch.n_a or sorted(mapping) != list(range(batch.n_b)):
        raise ValueError("Expected a full permutation of B observation columns")
    if not np.all(batch.valid_a) or not np.all(batch.valid_b):
        raise ValueError("objective_v1 core requires complete observations")
    a = np.asarray(batch.bearing_a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(batch.bearing_b[:, mapping, :], dtype=np.float64).reshape(-1, 3)
    sa = np.asarray(batch.sigma_a_rad, dtype=np.float64).reshape(-1)
    sb = np.asarray(batch.sigma_b_rad[:, mapping], dtype=np.float64).reshape(-1)
    sigmas = np.concatenate([sa, sb])
    if not len(sigmas) or not np.all(np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError("sigma_rad must be finite and positive")
    if not np.all(sigmas == sigmas[0]):
        raise ValueError("SIGMA_POLICY_MISMATCH: objective_v1 requires scene-common sigma")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or not np.allclose(np.linalg.norm(a, axis=1), 1., atol=1e-10, rtol=0) or not np.allclose(np.linalg.norm(b, axis=1), 1., atol=1e-10, rtol=0):
        raise ValueError("Expected finite normalized bearings")
    return PairedObservations(a, b, sa, sb, tangent_basis(a), tangent_basis(b), mapping)


def epipolar_residuals(matrix: NDArray, observations: PairedObservations) -> NDArray:
    return np.einsum("mi,ij,mj->m", observations.bearing_b, matrix, observations.bearing_a)


def residual_components(matrix: NDArray, observations: PairedObservations, *, v_floor: float = DEFAULT_V_FLOOR) -> tuple[NDArray, NDArray, NDArray]:
    if not np.isfinite(v_floor) or v_floor <= 0:
        raise ValueError("v_floor must be finite and positive")
    a, b = observations.bearing_a, observations.bearing_b
    ea = a @ np.asarray(matrix).T
    etb = b @ np.asarray(matrix)
    residual = np.sum(b * ea, axis=1)
    ga = np.einsum("mji,mj->mi", observations.tangent_a, etb)
    gb = np.einsum("mji,mj->mi", observations.tangent_b, ea)
    variance = observations.sigma_a_rad**2 * np.sum(ga*ga, axis=1) + observations.sigma_b_rad**2 * np.sum(gb*gb, axis=1)
    safe = np.maximum(variance, v_floor)
    return residual, variance, residual / np.sqrt(safe)


def whitened_residuals(matrix: NDArray, observations: PairedObservations, *, v_floor: float = DEFAULT_V_FLOOR) -> NDArray:
    return residual_components(matrix, observations, v_floor=v_floor)[2]


def evaluate_objective(matrix: NDArray, observations: PairedObservations, *, v_floor: float = DEFAULT_V_FLOOR) -> ObjectiveValue:
    residual, variance, whitened = residual_components(matrix, observations, v_floor=v_floor)
    cost = float(whitened @ whitened)
    return ObjectiveValue(cost, cost / (observations.m - 5) if observations.m > 5 else None, residual, variance, whitened)


objective_v1 = evaluate_objective
