"""Float64 Bernstein residual envelopes for TCA; no interval certificate."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.typing import NDArray

from dualstar.geometry.essential import skew
from dualstar.schema import TrackletBatch

from .b0 import B0Result, b0_cost_lower
from .pose_charts import PoseCell, _other_axes


_BERNSTEIN_DEGREES = (2, 2, 2, 1, 1)


@dataclass(frozen=True)
class B1Result:
    polynomial_min: NDArray[np.float64]
    polynomial_max: NDArray[np.float64]
    residual_abs_lower: NDArray[np.float64]
    observation_lower: NDArray[np.float64]
    edge_lower: NDArray[np.float64]
    dq_max: float
    dt_max: float
    precision_mode: str = "prototype_float64"
    bound_status: str = "numerical_bound_only"
    interval_certified: bool = False


@dataclass(frozen=True)
class CombinedBounds:
    b0: B0Result
    b1: B1Result
    observation_lower: NDArray[np.float64]
    edge_lower: NDArray[np.float64]
    precision_mode: str = "prototype_float64"
    interval_certified: bool = False


def _linear3(lower: float, width: float, dimension: int) -> NDArray[np.float64]:
    result = np.zeros((3, 3, 3), dtype=np.float64)
    result[0, 0, 0] = lower
    if width:
        exponent = [0, 0, 0]
        exponent[dimension] = 1
        result[tuple(exponent)] = width
    return result


def _multiply3(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.zeros((3, 3, 3), dtype=np.float64)
    left_support = zip(*np.nonzero(left))
    for left_exp in left_support:
        right_support = zip(*np.nonzero(right))
        for right_exp in right_support:
            exponent = tuple(a + b for a, b in zip(left_exp, right_exp))
            if any(value > 2 for value in exponent):
                raise AssertionError("Rotation polynomial exceeded its fixed tensor degree")
            result[exponent] += left[left_exp] * right[right_exp]
    return result


def _rotation_polynomial(cell: PoseCell) -> NDArray[np.float64]:
    """Return R_tilde coefficients in q-chart variables mapped to [0,1]."""
    q = [None] * 4
    q[cell.rotation_chart] = _linear3(1., 0., 0)
    for dimension, component in enumerate(_other_axes(cell.rotation_chart, 4)):
        q[component] = _linear3(cell.lower[dimension], cell.widths[dimension], dimension)
    w, x, y, z = q
    squares = [_multiply3(value, value) for value in q]
    cross = {
        "wx": _multiply3(w, x), "wy": _multiply3(w, y), "wz": _multiply3(w, z),
        "xy": _multiply3(x, y), "xz": _multiply3(x, z), "yz": _multiply3(y, z),
    }

    def combine(*terms: tuple[float, NDArray[np.float64]]) -> NDArray[np.float64]:
        output = np.zeros((3, 3, 3), dtype=np.float64)
        for scale, value in terms:
            output += scale * value
        return output

    entries = [
        [combine((1, squares[0]), (1, squares[1]), (-1, squares[2]), (-1, squares[3])),
         combine((2, cross["xy"]), (-2, cross["wz"])),
         combine((2, cross["xz"]), (2, cross["wy"]))],
        [combine((2, cross["xy"]), (2, cross["wz"])),
         combine((1, squares[0]), (-1, squares[1]), (1, squares[2]), (-1, squares[3])),
         combine((2, cross["yz"]), (-2, cross["wx"]))],
        [combine((2, cross["xz"]), (-2, cross["wy"])),
         combine((2, cross["yz"]), (2, cross["wx"])),
         combine((1, squares[0]), (-1, squares[1]), (-1, squares[2]), (1, squares[3]))],
    ]
    return np.stack([np.stack(row, axis=-1) for row in entries], axis=-2)


def _translation_coefficients(cell: PoseCell) -> NDArray[np.float64]:
    result = np.zeros((3, 2, 2), dtype=np.float64)
    result[cell.translation_axis, 0, 0] = float(cell.translation_sign)
    for dimension, component in enumerate(_other_axes(cell.translation_axis, 3)):
        result[component, 0, 0] = cell.lower[3 + dimension]
        if cell.widths[3 + dimension]:
            exponent = [0, 0]
            exponent[dimension] = 1
            result[component, exponent[0], exponent[1]] = cell.widths[3 + dimension]
    return result


def _power_to_bernstein(coefficients: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.asarray(coefficients, dtype=np.float64)
    if result.shape[-5:] != (3, 3, 3, 2, 2):
        raise ValueError("Expected power coefficients with tensor degrees (2,2,2,1,1)")
    for offset, degree in enumerate(_BERNSTEIN_DEGREES):
        transform = np.zeros((degree + 1, degree + 1), dtype=np.float64)
        for beta in range(degree + 1):
            for alpha in range(beta + 1):
                transform[beta, alpha] = comb(beta, alpha) / comb(degree, alpha)
        axis = result.ndim - 5 + offset
        result = np.moveaxis(np.tensordot(transform, result, axes=(1, axis)), 0, axis)
    return result


def _polynomial_coefficients(batch: TrackletBatch, cell: PoseCell) -> NDArray[np.float64]:
    """Construct P=b.T [t_bar]_x R_tilde(q_bar) a for all observations."""
    r_tilde = _rotation_polynomial(cell)
    t_coeff = _translation_coefficients(cell)
    a = np.broadcast_to(batch.bearing_a[:, :, None, :],
                        (batch.k, batch.n_a, batch.n_b, 3)).reshape(-1, 3)
    b = np.broadcast_to(batch.bearing_b[:, None, :, :],
                        (batch.k, batch.n_a, batch.n_b, 3)).reshape(-1, 3)
    result = np.zeros((len(a), 3, 3, 3, 2, 2), dtype=np.float64)
    for exponent in np.ndindex(2, 2):
        translation = t_coeff[:, exponent[0], exponent[1]]
        if not np.any(translation):
            continue
        wedge_rotation = np.einsum("ij,xyzjk->xyzik", skew(translation), r_tilde)
        values = np.einsum("mi,xyzij,mj->mxyz", b, wedge_rotation, a, optimize=True)
        result[..., exponent[0], exponent[1]] = values
    return result.reshape(batch.k, batch.n_a, batch.n_b, 3, 3, 3, 2, 2)


def residual_bernstein(batch: TrackletBatch, cell: PoseCell) -> NDArray[np.float64]:
    """Rebuild the 108 Bernstein coefficients per observation from public bearings.

    This function validates the public objective inputs and never accepts a
    solver coefficient cache. Output shape is K x N x N x 3 x 3 x 3 x 2 x 2.
    """
    batch.require_core(k_supported=(1, 2, 3))
    # The lower-level polynomial construction deliberately does no data I/O.
    from dualstar.geometry.objective import observations_for_mapping
    observations_for_mapping(batch, tuple(range(batch.n_a)))
    return _power_to_bernstein(_polynomial_coefficients(batch, cell))


def bisect_bernstein(coefficients, dimension: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Subdivide a tensor Bernstein patch at one half using de Casteljau.

    Children are expressed on their own [0,1]^5 domains. This operation matches
    split_cell along its selected dimension and remains float64 arithmetic.
    """
    source = np.asarray(coefficients, dtype=np.float64)
    if source.shape[-5:] != (3, 3, 3, 2, 2) or not np.all(np.isfinite(source)):
        raise ValueError("Expected finite Bernstein coefficients with degrees (2,2,2,1,1)")
    if type(dimension) is not int or dimension not in range(5):
        raise ValueError("Subdivision dimension must be in [0,4]")
    axis = source.ndim - 5 + dimension
    work = np.moveaxis(source, axis, 0).copy()
    left, right = np.empty_like(work), np.empty_like(work)
    degree = len(work) - 1
    left[0], right[degree] = work[0], work[-1]
    for level in range(1, degree + 1):
        work = 0.5 * work[:-1] + 0.5 * work[1:]
        left[level], right[degree-level] = work[0], work[-1]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def _b1_from_b0(batch: TrackletBatch, cell: PoseCell, b0: B0Result) -> B1Result:
    # Only internal calls may supply b0; public callers cannot mix cells or inputs.
    bernstein = _power_to_bernstein(_polynomial_coefficients(batch, cell))
    polynomial_min, polynomial_max = bernstein.min(axis=(-5, -4, -3, -2, -1)), bernstein.max(axis=(-5, -4, -3, -2, -1))
    residual_abs_lower = np.where(
        (polynomial_min <= 0.) & (polynomial_max >= 0.),
        0., np.minimum(np.abs(polynomial_min), np.abs(polynomial_max)),
    )
    rotation_max = sum(max(cell.lower[i]**2, cell.upper[i]**2)
                       for i in range(3)) + 1.
    translation_max = sum(max(cell.lower[3+i]**2, cell.upper[3+i]**2)
                          for i in range(2)) + 1.
    residual_abs_lower = residual_abs_lower / (rotation_max * np.sqrt(translation_max))
    observation_lower = residual_abs_lower**2 / b0.variance_upper
    return B1Result(polynomial_min, polynomial_max, residual_abs_lower,
                    observation_lower, observation_lower.sum(axis=0),
                    rotation_max, translation_max)


def b1_cost_lower(batch: TrackletBatch, cell: PoseCell, *, v_floor: float = 1e-24) -> B1Result:
    """Compute a Bernstein residual lower envelope with the B0 variance upper bound."""
    return _b1_from_b0(batch, cell, b0_cost_lower(batch, cell, v_floor=v_floor))


def combined_cost_lower(batch: TrackletBatch, cell: PoseCell, *, v_floor: float = 1e-24) -> CombinedBounds:
    """Return B0, B1 and their per-observation maximum using one variance envelope."""
    b0 = b0_cost_lower(batch, cell, v_floor=v_floor)
    b1 = _b1_from_b0(batch, cell, b0)
    observation = np.maximum(b0.residual_abs_lower, b1.residual_abs_lower)**2 / b0.variance_upper
    return CombinedBounds(b0, b1, observation, observation.sum(axis=0))
