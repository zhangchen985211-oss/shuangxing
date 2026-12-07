"""Closed-box support certificates on artificial F16 product cells."""

from fractions import Fraction as F
from functools import lru_cache

from dualstar.evaluation.exact_bound_replay import RationalInterval as I
from dualstar.evaluation.f16_cell_replay import (
    _PI, _rounded, _series, _sqrt, _square, rotation_margin, verify_cell_exclusion, vertex_enclosures,
)
from dualstar.f16_search_contract import vector_record


MAX_SPLITS = 64
MAX_DEPTH = 10
ARMS = ("radius", "projection")
ZERO = I(0, 0)


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)))


def _cross(a, b):
    return tuple(a[j] * b[k] - a[k] * b[j] for j, k in ((1, 2), (2, 0), (0, 1)))


def _vector(values):
    result = tuple(map(F, values))
    if len(result) != 3 or not any(result):
        raise ValueError("Expected a nonzero three-dimensional direction")
    return result


def _box(node):
    bounds = tuple(zip(*(tuple(F(*entry) for entry in node[key])
                         for key in ("rotation_lower", "rotation_upper")), strict=True))
    if len(bounds) != 3 or not all(-1 <= lo <= hi <= 1 for lo, hi in bounds):
        raise ValueError("Invalid normalized axis-angle box")
    return bounds


def _decreasing_series(angle, offset):
    # cos(h) and sinc(h) decrease on [0, pi]; evaluate the endpoints outward.
    lo = _series(I(angle.upper, angle.upper), offset).lower
    hi = _series(I(angle.lower, angle.lower), offset).upper
    return I(lo, hi)


@lru_cache(maxsize=512)
def _quaternion_factors(box):
    x = tuple(I(*bounds) for bounds in box)
    h = _rounded(_PI * F(1, 2) * _sqrt(sum(map(_square, x), ZERO)))
    return x, _decreasing_series(h, 0), _rounded(_PI * F(1, 2) * _decreasing_series(h, 1))


@lru_cache(maxsize=512)
def _center_quaternion(box):
    x, w, k = _quaternion_factors(tuple(((a + b) / 2,) * 2 for a, b in box))
    return tuple((v.lower + v.upper) / 2 for v in (w, *(k * a for a in x)))


@lru_cache(maxsize=2048)
def _projection(box, v, m):
    """Outward interval for v·R(x)m, intersecting two equivalent forms."""
    x, w, k = _quaternion_factors(box)
    ordinary = ((2 * _square(w) - 1) * _dot(v, m)
                + 2 * _square(k) * _dot(v, x) * _dot(m, x)
                + 2 * w * k * _dot(_cross(m, v), x))
    # The squared norm of q*(0,m)+(0,v)*q is |m|²+|v|²+2 v·R(x)m.
    ahead = tuple(a + b for a, b in zip(m, v, strict=True))
    behind = tuple(a - b for a, b in zip(m, v, strict=True))
    summed = (-k * _dot(x, ahead),
              *(w * a + k * b for a, b in zip(ahead, _cross(x, behind), strict=True)))
    norm_form = F(1, 2) * (sum(map(_square, summed), ZERO) - _dot(m, m) - _dot(v, v))
    return I(max(ordinary.lower, norm_form.lower), min(ordinary.upper, norm_form.upper))


def projection_interval(node, bearing_b, normal_a):
    return _projection(_box(node), _vector(bearing_b), _vector(normal_a))


def center_box(node):
    centers = tuple((a + b) / 2 for a, b in _box(node))
    return {**node, "rotation_lower": vector_record(centers), "rotation_upper": vector_record(centers)}


def widened_b_angle(node, epsilon_rad):
    margin = rotation_margin(node, _center_quaternion(_box(node)))
    return F(epsilon_rad) + margin.halfwidth_upper_rad + margin.center_error_upper_rad


def _bisect(box):
    axis = max(range(3), key=lambda j: box[j][1] - box[j][0])
    lo, hi = box[axis]
    mid = (lo + hi) / 2
    return tuple(box[:axis] + (segment,) + box[axis + 1:] for segment in ((lo, mid), (mid, hi)))


def evaluate_separator(node, midpoints, bearing_a, bearing_b, normal_a, epsilon_rad, *, arm, split_cap):
    """Delete only if a deterministic cover of the whole closed box certifies the normal."""
    if arm not in ARMS or type(split_cap) is not int or not 0 <= split_cap <= MAX_SPLITS:
        raise ValueError("Invalid artificial support arm or split budget")
    epsilon = F(epsilon_rad)
    if not 0 < epsilon < 1:
        raise ValueError("Artificial support replay requires 0 < epsilon < 1 rad")
    u, v, m = map(_vector, (bearing_a, bearing_b, normal_a))
    root = _box(node)
    m2 = _dot(m, m)
    # sin(epsilon) <= epsilon. The conservative prefilter is common to both arms.
    u2 = m2 * _dot(u, u)
    if -_dot(u, m) <= epsilon * _sqrt(I(u2, u2)).upper:
        return {"status": "retain_a_support_uncertified", "internal_splits": 0, "checked_boxes": 0}
    if any(_dot(vertex, m).upper >= 0 for vertex in vertex_enclosures(node["translation_vertices"], midpoints)):
        return {"status": "retain_sphere_support_uncertified", "internal_splits": 0, "checked_boxes": 0}
    v2 = m2 * _dot(v, v)
    threshold = epsilon * _sqrt(I(v2, v2)).upper

    pending, splits, leaves, checked, depth_max, slack = [(root, 0)], 0, 0, 0, 0, None
    status = "excluded"
    while pending:
        cell, depth = pending.pop()
        checked += 1
        depth_max = max(depth_max, depth)
        impossible = False
        if arm == "projection":
            enclosure = _projection(cell, v, m)
            gap = enclosure.lower - threshold
            accepted = gap > 0
            impossible = enclosure.upper <= threshold
            if accepted:
                slack = gap if slack is None else min(slack, gap)
        else:
            child = {**node, "rotation_lower": vector_record(lo for lo, _ in cell),
                     "rotation_upper": vector_record(hi for _, hi in cell)}
            accepted = verify_cell_exclusion(u, v, _center_quaternion(cell), child, midpoints, epsilon, m)
        if accepted:
            leaves += 1
        elif impossible or splits >= split_cap or depth >= MAX_DEPTH or all(lo == hi for lo, hi in cell):
            status = "retain_rotation_uncertified"
            break
        else:
            splits += 1
            pending.extend((child, depth + 1) for child in reversed(_bisect(cell)))
    row = {"status": status, "internal_splits": splits, "checked_boxes": checked,
           "covered_leaves": leaves, "max_internal_depth": depth_max}
    if status == "excluded":
        if leaves != splits + 1 or checked != 2 * splits + 1:
            raise ValueError("Incomplete internal rotation cover")
        if slack is not None:
            row["strict_projection_slack"] = [slack.numerator, slack.denominator]
    return row
