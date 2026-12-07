"""Rational inner/outer classification of two tangent support halfspaces.

An intersection confirms only intersection of the tangent halfspaces, not
feasibility of a finite point. The reference never issues a search certificate.
"""

from fractions import Fraction as F

from dualstar.evaluation.exact_bound_replay import RationalInterval as I, _sqrt_enclosure
from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects


BITS = 192
GRID = 1 << BITS
SIMPLEX = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def interval(value):
    return value if isinstance(value, I) else I(value, value)


def _round_enclosure(value):
    return I(F((value.lower * GRID).__floor__(), GRID),
             F((value.upper * GRID).__ceil__(), GRID))


def _sqrt(value):
    value = interval(value)
    return I(_sqrt_enclosure(value.lower, bits=BITS).lower,
             _sqrt_enclosure(value.upper, bits=BITS).upper)


def _square(value):
    lo, hi = value.lower, value.upper
    ends = (lo * lo, hi * hi)
    return I(0 if lo <= 0 <= hi else min(ends), max(ends))


def _sine(x):
    # Exact rational input, including when x was an input binary64 float.
    # For 0 < x < 1 the terms strictly decrease. Odd and even sums enclose sin.
    term = total = x
    for k in range(1, 22):
        term *= -x * x / (2 * k * (2 * k + 1))
        total += term
    return _round_enclosure(I(total, total - term))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return tuple(a[j] * b[k] - a[k] * b[j] for j, k in ((1, 2), (2, 0), (0, 1)))


def support_bounds(u, v, eps_a, eps_b):
    """Enclose the unit solutions of m·(-û)=sin(eps_a), m·v̂=sin(eps_b)."""
    eps_a, eps_b = F(eps_a), F(eps_b)
    if not 0 < eps_a <= eps_b < 1:
        return (), "outside_audited_angle_domain"
    p0, q0 = tuple(-F(x) for x in u), tuple(F(x) for x in v)
    if len(p0) != 3 or len(q0) != 3 or not any(p0) or not any(q0):
        raise ValueError("Expected two nonzero three-dimensional bearings")
    cross = _cross(p0, q0)
    cross2 = _dot(cross, cross)
    if not cross2:
        return (), "parallel_or_antiparallel_rays"
    p2, q2 = _dot(p0, p0), _dot(q0, q0)
    # Work with the exact squared cross product to avoid cancellation in 1-d².
    inverse_det = p2 * q2 / cross2
    try:
        inv_p = _sqrt(p2).reciprocal_positive()
        inv_q = _sqrt(q2).reciprocal_positive()
        inv_cross = _sqrt(cross2).reciprocal_positive()
    except ArithmeticError:
        return (), "unresolved_normalization"
    p = tuple(x * inv_p for x in p0)
    q = tuple(x * inv_q for x in q0)
    d = _dot(p0, q0) * inv_p * inv_q
    sa, sb = _sine(eps_a), _sine(eps_b)
    a, b = (sa - d * sb) * inverse_det, (sb - d * sa) * inverse_det
    center = tuple(a * x + b * y for x, y in zip(p, q, strict=True))
    h2 = 1 - sum(_square(x) for x in center)
    if h2.upper < 0:
        return (), "no_two_tangent_unit_normals"
    if h2.lower < 0:
        return (), "unresolved_tangency_height"
    h = _sqrt(h2)
    offset = tuple(x * inv_cross * h for x in cross)
    return tuple(tuple(_round_enclosure(x + sign * y) for x, y in zip(center, offset, strict=True))
                 for sign in (-1, 1)), "two_tangent_supports"


def classify_dots(dots):
    """Use nonnegative barycentric weights to bound both feasible sets."""
    inner = wedge_triangle_intersects(tuple(tuple(x.lower for x in row) for row in dots), SIMPLEX)
    outer = wedge_triangle_intersects(tuple(tuple(x.upper for x in row) for row in dots), SIMPLEX)
    if inner and not outer:
        raise ArithmeticError("Inner feasibility must imply outer feasibility")
    return "intersect" if inner else "unresolved" if outer else "disjoint"


def bracket_wedge(u, v, vertices, eps_a, eps_b):
    normals, reason = support_bounds(u, v, eps_a, eps_b)
    if not normals:
        return {"status": "unresolved" if reason.startswith("unresolved_") else "unsupported",
                "reason": reason, "dot_grid_intervals": None}
    generators = tuple(tuple(interval(x) for x in g) for g in vertices)
    if len(generators) != 3 or any(len(g) != 3 for g in generators):
        raise ValueError("Expected three 3D generators")
    dots = tuple(tuple(_round_enclosure(_dot(normal, g)) for g in generators) for normal in normals)
    return {"status": classify_dots(dots), "reason": reason,
            "dot_grid_intervals": [[[int(x.lower * GRID), int(x.upper * GRID)] for x in row]
                                   for row in dots]}
