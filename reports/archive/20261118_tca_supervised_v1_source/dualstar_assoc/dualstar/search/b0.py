"""Float64 B0 edge-cost envelope. This module never produces certificates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dualstar.geometry.essential import tangent_basis
from dualstar.geometry.objective import observations_for_mapping
from dualstar.schema import TrackletBatch

from .pose_charts import PoseCell, cell_eta, center_essential


@dataclass(frozen=True)
class B0Result:
    edge_lower: NDArray[np.float64]
    observation_lower: NDArray[np.float64]
    residual_abs_lower: NDArray[np.float64]
    variance_upper: NDArray[np.float64]
    center_residual: NDArray[np.float64]
    eta: float
    precision_mode: str = "prototype_float64"
    bound_status: str = "numerical_bound_only"
    interval_certified: bool = False


def b0_cost_lower(batch: TrackletBatch, cell: PoseCell, *, v_floor: float = 1e-24) -> B0Result:
    """Compute K×NA×NB observation envelopes and summed edge lower values."""
    if not np.isfinite(v_floor) or v_floor <= 0:
        raise ValueError("v_floor must be finite and positive")
    batch.require_core(k_supported=(1, 2, 3))
    # Reuse the public objective's normalization/noise validation, not any fit cache.
    observations_for_mapping(batch, tuple(range(batch.n_a)))
    E = center_essential(cell)
    a, b = batch.bearing_a, batch.bearing_b
    ta, tb = tangent_basis(a), tangent_basis(b)
    ea = a @ E.T
    etb = b @ E
    residual = np.einsum("kjc,kic->kij", b, ea)
    ga = np.einsum("kicd,kjc->kijd", ta, etb)
    gb = np.einsum("kjcd,kic->kijd", tb, ea)
    eta = cell_eta(cell)
    residual_lower = np.maximum(0., np.abs(residual) - eta)
    gradient_a = np.minimum(1., np.linalg.norm(ga, axis=-1) + eta)
    gradient_b = np.minimum(1., np.linalg.norm(gb, axis=-1) + eta)
    variance_upper = np.maximum(v_floor,
        batch.sigma_a_rad[:, :, None]**2 * gradient_a**2 +
        batch.sigma_b_rad[:, None, :]**2 * gradient_b**2)
    observation_lower = residual_lower**2 / variance_upper
    return B0Result(observation_lower.sum(axis=0), observation_lower, residual_lower,
                    variance_upper, residual, eta)
