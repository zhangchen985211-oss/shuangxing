"""Independent rational acceptance checks for local F16 evidence.

No solver, geometry or numpy imports. Pose rotation is rebuilt with Hamilton
products; angles are checked with positive-dot squared sine inequalities.
"""

from __future__ import annotations

from fractions import Fraction
from math import factorial, pi
from numbers import Integral


def _values(value, size):
    result = tuple(Fraction(int(x)) if isinstance(x, Integral) else
                   x if isinstance(x, Fraction) else Fraction(float(x)) for x in value)
    if len(result) != size:
        raise ValueError("wrong vector dimension")
    return result


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def _hamilton(a, b):
    w, x, y, z = a
    s, i, j, k = b
    return (w*s-x*i-y*j-z*k, w*i+x*s+y*k-z*j,
            w*j-x*k+y*s+z*i, w*k+x*j-y*i+z*s)


def _ray_in_a(quaternion, bearing_b):
    q = _values(quaternion, 4)
    denominator = _dot(q, q)
    if not denominator:
        raise ValueError("zero quaternion")
    inverse = (q[0], -q[1], -q[2], -q[3])
    rotated = _hamilton(_hamilton(inverse, (Fraction(0), *_values(bearing_b, 3))), q)
    return tuple(x/denominator for x in rotated[1:])


def _sine_bounds(angle):
    if not 0 < float(angle) < pi/2:
        raise ValueError("unsupported angular threshold")
    x = Fraction(float(angle))
    terms = [(-1)**k * x**(2*k+1) / factorial(2*k+1) for k in range(14)]
    return sum(terms), sum(terms[:-1])


def verify_witness(bearing_a, bearing_b, quaternion_wxyz, baseline_a, epsilon_rad, point_a) -> bool:
    """Replay a finite nonzero local point against the two original bearings."""
    try:
        u = _values(bearing_a, 3)
        v = _ray_in_a(quaternion_wxyz, bearing_b)
        x = _values(point_a, 3)
        b = _values(baseline_a, 3)
        if not _dot(b, b):
            return False
        y = tuple(a+c for a, c in zip(x, b, strict=True))
        lower, _ = _sine_bounds(epsilon_rad)
        for ray, point in ((u, x), (v, y)):
            product = _dot(ray, point)
            norms = _dot(ray, ray) * _dot(point, point)
            if product <= 0 or product**2 <= (1-lower**2) * norms:
                return False
        return True
    except (ValueError, TypeError, OverflowError, ZeroDivisionError):
        return False


def verify_exclusion(bearing_a, bearing_b, quaternion_wxyz, generators_a, epsilon_a_rad,
                     normal_a, *, epsilon_b_rad=None) -> bool:
    """Replay one support separator of an entire projective spherical cell."""
    try:
        u = _values(bearing_a, 3)
        v = _ray_in_a(quaternion_wxyz, bearing_b)
        m = _values(normal_a, 3)
        generators = tuple(_values(g, 3) for g in generators_a)
        if not generators or any(not _dot(g, g) for g in generators):
            return False
        eps_a = float(epsilon_a_rad)
        eps_b = eps_a if epsilon_b_rad is None else float(epsilon_b_rad)
        if eps_b < eps_a:
            return False
        for ray, sign, angle in ((u, -1, eps_a), (v, 1, eps_b)):
            _, sine_upper = _sine_bounds(angle)
            projection = sign * _dot(m, ray)
            norms = _dot(m, m) * _dot(ray, ray)
            if not norms or projection <= 0 or projection**2 < sine_upper**2 * norms:
                return False
        return all(_dot(m, g) < 0 for g in generators)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError):
        return False
