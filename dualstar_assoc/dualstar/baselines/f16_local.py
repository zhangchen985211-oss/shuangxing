"""Local F16 angular bounds for a supplied rotation and A-frame baseline.

Float arithmetic proposes points and separating normals. Only rational checks
can accept a point or exclude an edge. These primitives do not search poses.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import atan2, isfinite, pi, sin
from numbers import Integral
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from dualstar.baselines.f16 import _matching
from dualstar.schema import TrackletBatch


Vec = tuple[Fraction, Fraction, Fraction]
Edge = tuple[int, int]


@dataclass(frozen=True)
class PointWitness:
    point_a: Vec
    angles_rad: tuple[float, float]
    squared_cosine_margin: tuple[Fraction, Fraction]


@dataclass(frozen=True)
class Exclusion:
    normal_a: Vec
    generator_dots: tuple[Fraction, ...]


@dataclass(frozen=True)
class EdgeBound:
    status: Literal["feasible", "excluded", "unknown"]
    witness: PointWitness | None = None
    exclusion: Exclusion | None = None


@dataclass(frozen=True)
class LocalBound:
    # Indexed by (epoch ID, A column, B column).
    evidence: dict[tuple[int, int, int], EdgeBound]
    possible_edges: tuple[Edge, ...]
    upper_cardinality: int
    witnessed_edges: tuple[Edge, ...] = ()
    lower_cardinality: int | None = None
    witnessed_id_pairs: tuple[Edge, ...] = ()


def _vector(values, size: int = 3) -> tuple[Fraction, ...]:
    values = tuple(values)
    if len(values) != size:
        raise ValueError(f"expected {size} coordinates")
    exact = tuple(Fraction(int(x)) if isinstance(x, Integral) else
                  x if isinstance(x, Fraction) else Fraction(float(x)) for x in values)
    if not any(exact):
        raise ValueError("expected a nonzero vector")
    return exact


def _dot(a, b) -> Fraction:
    return sum((x * y for x, y in zip(a, b, strict=True)), Fraction(0))


def _rotation(quaternion_wxyz) -> tuple[Vec, Vec, Vec]:
    # Exact rotation of the exact-normalized input quaternion; no sqrt is needed.
    w, x, y, z = q = _vector(quaternion_wxyz, 4)
    d = _dot(q, q)
    return (
        (1 - 2*(y*y+z*z)/d, 2*(x*y-w*z)/d, 2*(x*z+w*y)/d),
        (2*(x*y+w*z)/d, 1 - 2*(x*x+z*z)/d, 2*(y*z-w*x)/d),
        (2*(x*z-w*y)/d, 2*(y*z+w*x)/d, 1 - 2*(x*x+y*y)/d),
    )


def _unit_float(a: Vec) -> np.ndarray:
    scale = max(map(abs, a))
    scaled = np.array([float(x / scale) for x in a])
    return scaled / np.linalg.norm(scaled)


def _sin_squared_bounds(angle: float) -> tuple[Fraction, Fraction]:
    value = float(angle)
    if not 0 < value < pi/2:
        raise ValueError("angular threshold must be in (0, pi/2)")
    x = term = total = Fraction(value)
    # The terms decrease on this domain. The final odd index gives a lower
    # sum and the preceding even index gives an upper sum, both positive.
    for n in range(1, 14):
        term *= -x*x / ((2*n)*(2*n+1))
        total += term
    return (total**2, (total-term)**2)


@dataclass(frozen=True)
class _Cones:
    u: Vec
    v: Vec
    eps: tuple[float, float]
    sine2: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]

    def supports(self, normal: Vec) -> bool:
        norm2 = _dot(normal, normal)
        if not norm2:
            return False
        for axis, projection, (_, upper) in zip(
            (self.u, self.v), (-_dot(normal, self.u), _dot(normal, self.v)), self.sine2,
        ):
            if projection <= 0 or projection**2 < norm2 * _dot(axis, axis) * upper:
                return False
        return True

    def verify_point(self, baseline: Vec, x: Vec) -> PointWitness | None:
        # Pair v is R^T times the original B bearing; orthogonality preserves
        # the original B angle exactly. X_B = R (X_A + baseline).
        y = tuple(a + b for a, b in zip(x, baseline, strict=True))
        margins, angles = [], []
        for axis, point, (lower, _) in zip((self.u, self.v), (x, y), self.sine2):
            projection = _dot(axis, point)
            if projection <= 0:  # Also rejects either optical centre.
                return None
            margin = projection**2 / (_dot(axis, axis) * _dot(point, point)) - (1 - lower)
            if margin <= 0:
                return None
            a, p = _unit_float(axis), _unit_float(point)
            angles.append(atan2(np.linalg.norm(np.cross(a, p)), a @ p))
            margins.append(margin)
        return PointWitness(x, tuple(angles), tuple(margins))


def _cone_pair(u, v_b, rotation, angles, sine2) -> _Cones:
    v_b = _vector(v_b)
    return _Cones(_vector(u), tuple(_dot(col, v_b) for col in zip(*rotation)), angles, sine2)


def _support_normals(cones: _Cones) -> tuple[Vec, ...]:
    u, v = _unit_float(cones.u), _unit_float(cones.v)
    n = np.cross(u, v)
    cross_norm = np.linalg.norm(n)
    if cross_norm <= 1e-10:
        return ()
    n /= cross_norm
    # Propose normals just inside the support region so rounding at the
    # theoretical tangencies doesn't decide whether an edge is removed.
    a, b = (sin(angle) + 2**-30 for angle in cones.eps)
    w = b*u + a*v
    w_norm = np.linalg.norm(w)
    s = w_norm / cross_norm
    if w_norm == 0 or s >= 1:
        return ()
    m = s * np.cross(n, w / w_norm)
    offset = np.sqrt(1 - s*s) * n
    candidates = (_vector(m + offset), _vector(m - offset))
    return tuple(normal for normal in candidates if cones.supports(normal))


def _separator(cones: _Cones, generators: tuple[Vec, ...]) -> Exclusion | None:
    normals = _support_normals(cones)

    def check(normal):
        dots = tuple(_dot(normal, g) for g in generators)
        if all(value < 0 for value in dots):
            return Exclusion(normal, dots)
        return None

    for normal in normals:
        if (proof := check(normal)) is not None:
            return proof
    if len(normals) < 2:
        return None
    a, b = normals
    # A disjoint triangle can require a combination of the two supports.
    # Minimize max_i (b_i + t*(a_i-b_i)) on [0,1]: endpoints (above) or
    # pairwise line crossings suffice. Strict negativity is the certificate.
    intercepts = [_dot(b, g) for g in generators]
    slopes = [_dot(a, g) - c for g, c in zip(generators, intercepts, strict=True)]
    for i, j in combinations(range(len(generators)), 2):
        if slopes[i] != slopes[j]:
            t = (intercepts[j] - intercepts[i]) / (slopes[i] - slopes[j])
            if 0 < t < 1:
                normal = tuple(t*x + (1-t)*y for x, y in zip(a, b, strict=True))
                if (proof := check(normal)) is not None and cones.supports(normal):
                    return proof
    return None


def _find_point(cones: _Cones, b: Vec) -> PointWitness | None:
    u, v = _unit_float(cones.u), _unit_float(cones.v)
    scale = max(map(abs, b))
    t = np.array([float(x / scale) for x in b])

    def verify(candidate):
        if np.all(np.isfinite(candidate)) and np.any(candidate):
            return cones.verify_point(b, tuple(scale*c for c in _vector(candidate)))
        return None

    d_a, d_b = np.linalg.lstsq(np.column_stack((u, -v)), -t, rcond=None)[0]
    x_a, x_b = d_a * u, d_b * v - t
    for x in ((x_a + x_b)*0.5, x_a, x_b, -t*0.5):
        if (witness := verify(x)) is not None:
            return witness

    # Maximize common cone slack in progressively larger bounded boxes. A
    # solver status is never proof; only the resulting point is checked.
    cos_a, cos_b = (np.cos(angle) for angle in cones.eps)

    def constraints(options):
        x, slack = options[:3], options[3]
        y = x + t
        return (u @ x - cos_a*np.linalg.norm(x) - slack,
                v @ y - cos_b*np.linalg.norm(y) - slack)

    for radius in (4., 64., 1024., 16384.):
        start = np.clip((x_a + x_b)*0.5, -radius, radius)
        proposal = minimize(lambda options: -options[3], np.r_[start, 0.], method="SLSQP",
                            bounds=[(-radius, radius)]*3 + [(None, None)],
                            constraints={"type": "ineq", "fun": constraints},
                            options={"maxiter": 80, "ftol": 1e-11})
        if (witness := verify(proposal.x[:3])) is not None:
            return witness
    return None


def _angles(epsilon_a_rad, epsilon_b_rad=None):
    a = float(epsilon_a_rad)
    b = a if epsilon_b_rad is None else float(epsilon_b_rad)
    bounds_a = _sin_squared_bounds(a)
    if not isfinite(b) or b < a:
        raise ValueError("B angle must be finite and at least the original threshold")
    if b >= pi/2:
        return (a, b), None
    return (a, b), (bounds_a, bounds_a if a == b else _sin_squared_bounds(b))


def _match_graph(batch: TrackletBatch, rotation, generators, angles, sine2, *,
                 first_epoch: bool, fixed: bool) -> LocalBound:
    if (not batch.k or not batch.n_a or not batch.n_b or
            not np.all(batch.valid_a) or not np.all(batch.valid_b)):
        raise ValueError("local bounds require complete nonempty bearing arrays")
    shape = (batch.n_a, batch.n_b)
    possible = np.ones(shape, dtype=bool)
    witnessed = np.ones(shape, dtype=bool)
    evidence = {}
    for k in range(1 if first_epoch else batch.k):
        for i, j in np.ndindex(shape):
            if sine2 is None:
                evidence[int(batch.epochs[k]), i, j] = EdgeBound("unknown")
                continue
            cones = _cone_pair(batch.bearing_a[k, i], batch.bearing_b[k, j], rotation, angles, sine2)
            exclusion = _separator(cones, generators)
            witness = _find_point(cones, generators[0]) if fixed and exclusion is None else None
            evidence[int(batch.epochs[k]), i, j] = EdgeBound(
                "excluded" if exclusion is not None else "feasible" if witness is not None else "unknown",
                witness, exclusion,
            )
            possible[i, j] &= exclusion is None
            witnessed[i, j] &= witness is not None
    upper, _ = _matching(possible)
    possible_edges = tuple((int(i), int(j)) for i, j in zip(*np.where(possible)))
    if not fixed:
        return LocalBound(evidence, possible_edges, upper)
    lower, mapping = _matching(witnessed)
    pairs = tuple((int(batch.tracklet_ids_a[i]), int(batch.tracklet_ids_b[j]))
                  for i, j in enumerate(mapping) if j >= 0)
    witnessed_edges = tuple((int(i), int(j)) for i, j in zip(*np.where(witnessed)))
    return LocalBound(evidence, possible_edges, upper, witnessed_edges, lower, pairs)


def fixed_pose_bounds(batch: TrackletBatch, quaternion_wxyz, baseline_a, *, epsilon_rad: float,
                      first_epoch: bool = False) -> LocalBound:
    """Bound cardinality at one exact pose; baseline_a is R^T t, not C."""
    angles, sine2 = _angles(epsilon_rad)
    return _match_graph(batch, _rotation(quaternion_wxyz), (_vector(baseline_a),), angles, sine2,
                        first_epoch=first_epoch, fixed=True)


def triangle_upper_bound(batch: TrackletBatch, quaternion_wxyz, vertices_a, *, epsilon_rad: float,
                         epsilon_b_rad: float | None = None, first_epoch: bool = False) -> LocalBound:
    """Bound a closed cell of normalized nonnegative combinations of three rays.

    Different positive vertex scales define the same cell. An optional wider B
    angle is a caller-supplied relaxation, not a computed rotation bound. At
    or above pi/2 on the B side, every candidate edge remains unknown.
    """
    vertices = tuple(_vector(vertex) for vertex in vertices_a)
    if len(vertices) != 3:
        raise ValueError("triangle must have three nonzero generator vectors")
    a, b, c = vertices
    determinant = _dot(a, (b[1]*c[2]-b[2]*c[1], b[2]*c[0]-b[0]*c[2], b[0]*c[1]-b[1]*c[0]))
    if not determinant:
        raise ValueError("triangle generator vectors must be linearly independent")
    angles, sine2 = _angles(epsilon_rad, epsilon_b_rad)
    return _match_graph(batch, _rotation(quaternion_wxyz), vertices, angles, sine2,
                        first_epoch=first_epoch, fixed=False)
