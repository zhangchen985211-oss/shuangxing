"""Conservative bridge from an exact F16 product cell to a local separator."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product
from math import factorial, inf, nextafter

from dualstar.evaluation.exact_bound_replay import RationalInterval as Interval, _sqrt_enclosure
from dualstar.evaluation.f16_local_replay import verify_exclusion


def _atan_reciprocal(q: int) -> Interval:
    x = Fraction(1, q)
    terms = [(-1)**k * x**(2*k + 1) / (2*k + 1) for k in range(32)]
    return Interval(sum(terms), sum(terms[:-1]))


# Machin's identity and alternating series bound pi without a floating constant.
_PI = 16 * _atan_reciprocal(5) - 4 * _atan_reciprocal(239)
_BITS = 96
_GRID = 1 << _BITS
_AXES = {axis + sign: tuple((1 if sign == "+" else -1) if coordinate == axis else 0 for coordinate in "xyz")
         for axis, sign in product("xyz", "-+")}


def _rounded(value: Interval) -> Interval:
    lo = (value.lower * _GRID).__floor__()
    hi = (value.upper * _GRID).__ceil__()
    return Interval(Fraction(lo, _GRID), Fraction(hi, _GRID))


def _sqrt(value: Interval) -> Interval:
    return Interval(_sqrt_enclosure(value.lower, bits=_BITS).lower,
                    _sqrt_enclosure(value.upper, bits=_BITS).upper)


def _square(value: Interval) -> Interval:
    lo, hi = value.lower, value.upper
    minimum = 0 if lo <= 0 <= hi else min(lo**2, hi**2)
    return Interval(minimum, max(lo**2, hi**2))


def _series(x: Interval, offset: int) -> Interval:
    # cos(x) (offset 0) and sinc(x) (offset 1) are 1-Lipschitz. From
    # term 1 onward the magnitudes decrease for 0 <= x <= 3.
    if not 0 <= x.lower <= x.upper <= 3:
        raise ValueError("Half angle outside validated Taylor domain")
    center = (x.lower + x.upper) / 2
    radius = (x.upper - x.lower) / 2
    terms = [(-1)**k * center**(2*k) / factorial(2*k + offset) for k in range(22)]
    partial = sum(terms[:-1])
    remainder = abs(terms[-1])
    return _rounded(Interval(partial - remainder - radius, partial + remainder + radius))


@dataclass(frozen=True)
class RotationMargin:
    halfwidth_upper_rad: Fraction
    center_error_upper_rad: Fraction


def rotation_margin(cell: dict, quaternion_wxyz) -> RotationMargin:
    """Bound the distance of any box rotation to the supplied rational pose."""
    lo, hi = (tuple(Fraction(*pair) for pair in cell[key])
              for key in ("rotation_lower", "rotation_upper"))
    if len(lo) != 3 or len(hi) != 3 or not all(-1 <= a <= b <= 1 for a, b in zip(lo, hi, strict=True)):
        raise ValueError("Invalid normalized axis-angle box")
    q = tuple(Fraction(value) for value in quaternion_wxyz)
    if len(q) != 4 or not any(q):
        raise ValueError("Invalid quaternion")
    center = tuple((a + b) / 2 for a, b in zip(lo, hi, strict=True))
    square_radius = sum(((b - a) / 2)**2 for a, b in zip(lo, hi, strict=True))
    halfwidth = _PI.upper * _sqrt_enclosure(square_radius, bits=_BITS).upper

    pi_half = _rounded(_PI * Fraction(1, 2))
    angle = pi_half * _sqrt_enclosure(sum(x*x for x in center), bits=_BITS)
    sin_over_theta = pi_half * _series(angle, 1)
    exact_q = (_series(angle, 0), *(_rounded(sin_over_theta * x) for x in center))
    square_error = min(sum(_square(part - sign * v).upper for part, v in zip(exact_q, q, strict=True))
                       for sign in (-1, 1))
    # Renormalizing q adds at most its distance from the unit center q_c.
    # For unit quaternions, rotation distance <= pi times chord length.
    center_error = 2 * _PI.upper * _sqrt_enclosure(square_error, bits=_BITS).upper
    return RotationMargin(halfwidth, center_error)


def vertex_enclosures(vertex_ids, midpoints: dict) -> tuple[tuple[Interval, ...], ...]:
    """Enclose the exact unit rays from a replayed spherical midpoint graph."""
    @cache
    def unit_ray(vertex):
        if vertex in _AXES:
            return tuple(Interval(value, value) for value in _AXES[vertex])
        left, right = midpoints[vertex]
        summed = tuple(a + b for a, b in zip(unit_ray(left), unit_ray(right), strict=True))
        norm = _sqrt(sum((_square(v) for v in summed), Interval(0, 0)))
        reciprocal = norm.reciprocal_positive()
        return tuple(_rounded(v * reciprocal) for v in summed)

    ids = tuple(vertex_ids)
    if len(ids) != 3 or len(set(ids)) != 3:
        raise ValueError("Expected three distinct spherical vertices")
    return tuple(unit_ray(vertex) for vertex in ids)


def _float_up(value: Fraction) -> float:
    result = float(value)
    return nextafter(result, inf) if Fraction(result) < value else result


def verify_cell_exclusion(bearing_a, bearing_b, quaternion_wxyz, cell: dict, midpoints: dict,
                          epsilon_rad, normal_a) -> bool:
    """Verify one separator for the whole product cell; uncertainty retains the edge.

    Callers supply a cell and its midpoint graph already verified by coverage replay.
    """
    try:
        q = tuple(Fraction(value) for value in quaternion_wxyz)
        epsilon = Fraction(epsilon_rad)
        if not 0 < epsilon < _PI.lower / 2:
            return False
        margin = rotation_margin(cell, q)
        relaxed_exact = epsilon + margin.halfwidth_upper_rad + margin.center_error_upper_rad
        if relaxed_exact >= _PI.lower / 2:
            return False
        relaxed = _float_up(relaxed_exact)
        if Fraction(relaxed) >= _PI.lower / 2:
            return False
        boxes = vertex_enclosures(cell["translation_vertices"], midpoints)
        # A linear form is bounded by the corner extrema. Retain the edge
        # unless every possible exact generator has strictly negative dot.
        corners = tuple(corner for box in boxes for corner in
                        product(*[(part.lower, part.upper) for part in box]))
        return verify_exclusion(bearing_a, bearing_b, q, corners, _float_up(epsilon), normal_a,
                                epsilon_b_rad=relaxed)
    except (ArithmeticError, KeyError, RecursionError, TypeError, ValueError):
        return False
