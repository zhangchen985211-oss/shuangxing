"""Independent rational-interval replay of a local experimental joint bound.

Rebuilds both epoch polynomials on the same chart from a public JSONL file.
No search, numerical B0/B1, or solver-side coefficient caches are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from .exact_bound_replay import (
    _DEGREES, _binary_fraction, _cell_fractions, _center_b0, _center_essential,
    _distance_from_zero, _essential_polynomial, _interval, _poly_linear, _read_raw_scene,
    _residual_polynomial, _rotation_tilde, _sqrt_enclosure, RationalInterval,
)


_INDICES = tuple(product(*(range(d + 1) for d in _DEGREES)))
_ZERO = _interval(0)


@dataclass(frozen=True)
class JointCellIdentity:
    """Context of the rational envelope, separate from assignment or coverage."""

    input_sha256: str
    rotation_chart: int
    translation_axis: int
    translation_sign: int
    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]
    v_floor: Fraction
    sqrt_bits: int

    def record(self):
        return {
            'method': 'joint_b1_exact_cell_v2', 'objective': 'objective_v1_normalized_binary64_rays',
            'input_sha256': self.input_sha256, 'rotation_chart': self.rotation_chart,
            'translation_axis': self.translation_axis, 'translation_sign': self.translation_sign,
            'lower_exact': [str(v) for v in self.lower], 'upper_exact': [str(v) for v in self.upper],
            'v_floor_exact': str(self.v_floor), 'sqrt_bits': self.sqrt_bits,
        }


@dataclass(frozen=True)
class ExactJointCell:
    identity: JointCellIdentity
    baseline_edge_lower: tuple[tuple[Fraction, ...], ...]
    edge_lower: tuple[tuple[Fraction, ...], ...]
    precision_mode: str = "independent_binary_rational_interval"
    cell_local_only: bool = True
    interval_certified: bool = False  # No full pose coverage or feasible upper witness replayed.

    @property
    def input_sha256(self):
        return self.identity.input_sha256


def _fraction(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a rational bound value")
    try:
        return Fraction(value)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Expected a finite rational bound value") from exc


def _control_distance(coefficients):
    hull = RationalInterval(min(x.lower for x in coefficients), max(x.upper for x in coefficients))
    return _distance_from_zero(hull)


def pair_observation_lower(coefficients_p, coefficients_q, variance_p, variance_q,
                           rotation_norm_upper, translation_norm_upper, v_floor):
    """Exact rational result for exact Bernstein controls and declared upper bounds."""
    def enclose(x):
        return x if isinstance(x, RationalInterval) else _interval(_fraction(x))

    p, q = tuple(map(enclose, coefficients_p)), tuple(map(enclose, coefficients_q))
    if not p or len(p) != len(q):
        raise ValueError("Paired Bernstein control nets must have the same nonzero size")
    vp, vq, floor = map(_fraction, (variance_p, variance_q, v_floor))
    dq, dt = map(_fraction, (rotation_norm_upper, translation_norm_upper))
    if min(vp, vq) < 0 or floor <= 0 or min(dq, dt) < 1:
        raise ValueError("Invalid nonnegative variance bounds, floor or chart norms")
    vp, vq = max(vp, floor), max(vq, floor)
    plus = _control_distance(tuple(a + b for a, b in zip(p, q, strict=True)))
    minus = _control_distance(tuple(a - b for a, b in zip(p, q, strict=True)))
    delta = max(plus, minus)
    return delta**2 / (dq**2 * dt * (vp + vq))


def edge_envelope(baseline_by_epoch, pair_bounds):
    """Use one pair plus only disjoint remaining epoch bounds, then take max."""
    baseline = tuple(map(_fraction, baseline_by_epoch))
    if not 1 <= len(baseline) <= 3 or any(value < 0 for value in baseline):
        raise ValueError("Expected one to three nonnegative epoch bounds")
    total = sum(baseline, Fraction(0))
    candidates = [total]
    for (p, q), value in pair_bounds.items():
        if type(p) is not int or type(q) is not int or not 0 <= p < q < len(baseline):
            raise ValueError("Invalid epoch pair")
        value = _fraction(value)
        if value < 0:
            raise ValueError("Pair lower bound must be nonnegative")
        candidates.append(value + sum((v for i, v in enumerate(baseline) if i not in (p, q)), Fraction(0)))
    return max(candidates)


def _bernstein_controls(poly):
    """Exact axis-wise conversion on degrees (2,2,2,1,1)."""
    control = {index: poly.get(index, _ZERO) for index in _INDICES}
    for axis, degree in enumerate(_DEGREES):
        new = {}
        for index in _INDICES:
            beta = index[axis]
            origin = control[index[:axis] + (0,) + index[axis + 1:]]
            if beta == 0:
                new[index] = origin
                continue
            linear = control[index[:axis] + (1,) + index[axis + 1:]]
            new[index] = origin + linear * Fraction(beta, degree)
            if beta == 2:
                new[index] += control[index]
        control = new
    return tuple(control[i] for i in _INDICES)


def _cell_essential(chart, axis, sign, lower, upper):
    def chart_vector(size, fixed, value, dimensions):
        free = iter(dimensions)
        vector = []
        for i in range(size):
            if i == fixed:
                vector.append(_poly_linear(Fraction(value), Fraction(0), 0))
            else:
                d = next(free)
                vector.append(_poly_linear(lower[d], upper[d] - lower[d], d))
        return vector

    q = chart_vector(4, chart, 1, range(3))
    t = chart_vector(3, axis, sign, range(3, 5))
    return _essential_polynomial(t, _rotation_tilde(q))


def _cell_polynomial(cell):
    chart, axis, sign, lower, upper = _cell_fractions(cell)
    return _cell_essential(chart, axis, sign, lower, upper), lower, upper


def replay_joint_cell(public_path: Path, cell: dict, *, v_floor=1e-24, sqrt_bits=192,
                      expected_input_sha256=None, expected_identity: JointCellIdentity | None = None) -> ExactJointCell:
    """Verify only the named box, on the exact normalized rays of the byte input.

    Both the per-epoch baseline and joint bound are enclosed in rational arithmetic.
    This is not a verifier for arbitrary float64 bounds, a search tree, or a match.
    """
    floor = _binary_fraction(v_floor, "variance floor")
    if floor <= 0 or type(sqrt_bits) is not int or not 64 <= sqrt_bits <= 4096:
        raise ValueError("Invalid v_floor or square-root enclosure precision")
    chart, axis, sign, lower, upper = _cell_fractions(cell)
    scene = _read_raw_scene(Path(public_path), sqrt_bits=sqrt_bits)
    if expected_input_sha256 is not None and scene["input_sha256"] != expected_input_sha256:
        raise ValueError("Public input hash differs from the expected frozen input")
    identity = JointCellIdentity(scene["input_sha256"], chart, axis, sign, lower, upper, floor, sqrt_bits)
    if expected_identity is not None and expected_identity != identity:
        raise ValueError("Joint replay identity differs from the expected input, cell, floor or precision")
    essential = _cell_essential(chart, axis, sign, lower, upper)
    maxima = [max(a**2, b**2) for a, b in zip(lower, upper, strict=True)]
    dq, dt = 1 + sum(maxima[:3]), 1 + sum(maxima[3:])
    residual_denom = dq * _sqrt_enclosure(dt, bits=sqrt_bits).upper
    h2 = [((b - a) / 2)**2 for a, b in zip(lower, upper, strict=True)]
    eta_upper = min(Fraction(2), 2 * _sqrt_enclosure(sum(h2[:3]), bits=sqrt_bits).upper
                    + _sqrt_enclosure(sum(h2[3:]), bits=sqrt_bits).upper)
    center = None if eta_upper == 2 else _center_essential(essential, lower, upper, sqrt_bits=sqrt_bits)
    baseline, joint = [], []
    epoch_pairs = tuple(combinations(range(scene["k"]), 2))
    for i in range(scene["n"]):
        old_row, new_row = [], []
        for j in range(scene["n"]):
            controls, variances, original = [], [], []
            for k in range(scene["k"]):
                a, b = scene["bearing_a"][k][i], scene["bearing_b"][k][j]
                net = _bernstein_controls(_residual_polynomial(a, b, essential))
                b0, ga, gb = _center_b0(a, b, center, eta_upper, sqrt_bits=sqrt_bits)
                upper_v = max(floor, (scene["sigma_a"][k][i] * ga)**2 + (scene["sigma_b"][k][j] * gb)**2)
                controls.append(net)
                variances.append(upper_v)
                original.append(max(b0, _control_distance(net) / residual_denom)**2 / upper_v)
            pairs = {(p, q): pair_observation_lower(controls[p], controls[q], variances[p], variances[q], dq, dt, floor)
                     for p, q in epoch_pairs}
            old_row.append(sum(original))
            new_row.append(edge_envelope(original, pairs))
        baseline.append(tuple(old_row))
        joint.append(tuple(new_row))
    return ExactJointCell(identity, tuple(baseline), tuple(joint))
