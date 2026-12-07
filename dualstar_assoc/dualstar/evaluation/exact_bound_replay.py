"""Independent rational replay for a single TCA cell lower bound.

This evaluator reads raw public JSONL values and does not import solver/search
code. It proves only a local objective_v1 lower bound for the supplied cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import hashlib
import json
import math
from pathlib import Path

from dualstar.evaluation.assignment_verifier import assignment_dp


_SCENE_KEYS = {"epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s"}
_DEGREES = (2, 2, 2, 1, 1)
_ZERO_EXP = (0, 0, 0, 0, 0)


@dataclass(frozen=True)
class RationalInterval:
    lower: Fraction
    upper: Fraction

    def __post_init__(self):
        lower, upper = Fraction(self.lower), Fraction(self.upper)
        if lower > upper:
            raise ValueError("Interval lower endpoint exceeds upper endpoint")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def __add__(self, other):
        other = _interval(other)
        return RationalInterval(self.lower + other.lower, self.upper + other.upper)

    __radd__ = __add__

    def __neg__(self):
        return RationalInterval(-self.upper, -self.lower)

    def __sub__(self, other):
        return self + -_interval(other)

    def __rsub__(self, other):
        return _interval(other) - self

    def __mul__(self, other):
        other = _interval(other)
        values = (self.lower * other.lower, self.lower * other.upper,
                  self.upper * other.lower, self.upper * other.upper)
        return RationalInterval(min(values), max(values))

    __rmul__ = __mul__

    def reciprocal_positive(self):
        if self.lower <= 0:
            raise ArithmeticError("Interval denominator is not strictly positive")
        return RationalInterval(1 / self.upper, 1 / self.lower)


def _interval(value) -> RationalInterval:
    if isinstance(value, RationalInterval):
        return value
    value = Fraction(value)
    return RationalInterval(value, value)


def _binary_fraction(value, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite JSON number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} is outside the finite binary64 range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return Fraction.from_float(number)


def _sqrt_enclosure(value: Fraction, bits: int = 192) -> RationalInterval:
    """Enclose sqrt(value) using integer arithmetic and a dyadic grid."""
    value = Fraction(value)
    if value < 0 or type(bits) is not int or bits < 1:
        raise ValueError("Expected a nonnegative rational and positive bit count")
    numerator, denominator = value.numerator, value.denominator
    scale = 1 << bits
    scaled_numerator = numerator << (2 * bits)
    root = math.isqrt(scaled_numerator // denominator)
    lower = Fraction(root, scale)
    exact = root * root * denominator == scaled_numerator
    upper = lower if exact else Fraction(root + 1, scale)
    return RationalInterval(lower, upper)


def _read_raw_scene(path: Path, *, sqrt_bits: int) -> dict:
    raw_bytes = Path(path).read_bytes()

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    rows = []
    seen = set()
    for line_number, line in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Empty JSONL line {line_number}")
        row = json.loads(line, parse_constant=reject_constant, object_pairs_hook=unique_object)
        if not isinstance(row, dict) or set(row) != _SCENE_KEYS:
            raise ValueError(f"Unexpected public observation fields on line {line_number}")
        if type(row["epoch"]) is not int or row["epoch"] < 0:
            raise ValueError("Invalid epoch")
        if not isinstance(row["camera"], str) or row["camera"] not in {"A", "B"}:
            raise ValueError("Invalid camera")
        if type(row["tracklet"]) is not int or row["tracklet"] < 0:
            raise ValueError("Invalid tracklet ID")
        key = (row["camera"], row["epoch"], row["tracklet"])
        if key in seen:
            raise ValueError("Duplicate camera/epoch/tracklet row")
        seen.add(key)
        if not isinstance(row["bearing"], list) or len(row["bearing"]) != 3:
            raise ValueError("Bearing must contain exactly three components")
        raw_bearing = tuple(_binary_fraction(value, "bearing") for value in row["bearing"])
        norm2 = sum((value * value for value in raw_bearing), Fraction(0))
        if norm2 <= 0:
            raise ValueError("Zero bearing vector")
        tolerance = Fraction.from_float(1e-8)
        if not (1 - tolerance)**2 <= norm2 <= (1 + tolerance)**2:
            raise ValueError("Raw bearing norm is outside the public input tolerance")
        norm = _sqrt_enclosure(norm2, bits=sqrt_bits)
        normalized = tuple(_interval(value) * norm.reciprocal_positive() for value in raw_bearing)
        sigma = _binary_fraction(row["sigma_rad"], "sigma_rad")
        timestamp = _binary_fraction(row["frame_time_s"], "frame_time_s")
        if sigma <= 0:
            raise ValueError("sigma_rad must be positive")
        rows.append((row["epoch"], row["camera"], row["tracklet"], normalized, sigma, timestamp))
    if not rows:
        raise ValueError("Scene has no observations")

    epochs = sorted({row[0] for row in rows})
    if epochs != list(range(len(epochs))) or len(epochs) not in {2, 3}:
        raise ValueError("Expected contiguous core epochs K in {2,3}")
    ids = {camera: sorted({row[2] for row in rows if row[1] == camera}) for camera in ("A", "B")}
    if (not ids["A"] or len(ids["A"]) != len(ids["B"])
            or len(ids["A"]) not in range(5, 9)):
        raise ValueError("Expected matching core track counts with N in [5,8]")
    by_key = {(camera, epoch, tracklet): (bearing, sigma, timestamp)
              for epoch, camera, tracklet, bearing, sigma, timestamp in rows}
    expected = {(camera, epoch, tracklet) for camera in ("A", "B")
                for epoch in epochs for tracklet in ids[camera]}
    if set(by_key) != expected:
        raise ValueError("Core scene must contain every camera/epoch/tracklet row")

    for camera in ("A", "B"):
        for tracklet in ids[camera]:
            times = [by_key[(camera, epoch, tracklet)][2] for epoch in epochs]
            if any(right <= left for left, right in zip(times, times[1:])):
                raise ValueError("Tracklet observation times must be strictly increasing")

    sigmas = {value[1] for value in by_key.values()}
    if len(sigmas) != 1:
        raise ValueError("objective_v1 requires a scene-common sigma_rad")
    for epoch in epochs:
        times = {camera: [by_key[(camera, epoch, tracklet)][2] for tracklet in ids[camera]]
                 for camera in ("A", "B")}
        tolerance = Fraction.from_float(1e-8)
        if (any(max(values) - min(values) > tolerance for values in times.values())
                or abs(times["A"][0] - times["B"][0]) > tolerance):
            raise ValueError("Core epoch timestamps are not aligned")

    return {
        "input_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "n": len(ids["A"]), "k": len(epochs), "ids_a": ids["A"], "ids_b": ids["B"],
        "bearing_a": [[by_key[("A", epoch, tracklet)][0] for tracklet in ids["A"]]
                      for epoch in epochs],
        "bearing_b": [[by_key[("B", epoch, tracklet)][0] for tracklet in ids["B"]]
                      for epoch in epochs],
        "sigma_a": [[by_key[("A", epoch, tracklet)][1] for tracklet in ids["A"]]
                    for epoch in epochs],
        "sigma_b": [[by_key[("B", epoch, tracklet)][1] for tracklet in ids["B"]]
                    for epoch in epochs],
    }


def _poly_add(left: dict, right: dict) -> dict:
    result = dict(left)
    for exponent, coefficient in right.items():
        result[exponent] = result.get(exponent, _interval(0)) + coefficient
    return {key: value for key, value in result.items()
            if value.lower != 0 or value.upper != 0}


def _poly_scale(poly: dict, scalar) -> dict:
    scalar = _interval(scalar)
    return {key: value * scalar for key, value in poly.items()}


def _poly_mul(left: dict, right: dict) -> dict:
    result = {}
    for exponent_a, value_a in left.items():
        for exponent_b, value_b in right.items():
            exponent = tuple(a + b for a, b in zip(exponent_a, exponent_b))
            if any(value > degree for value, degree in zip(exponent, _DEGREES)):
                raise ArithmeticError("Chart residual exceeded its declared tensor degree")
            result[exponent] = result.get(exponent, _interval(0)) + value_a * value_b
    return {key: value for key, value in result.items()
            if value.lower != 0 or value.upper != 0}


def _poly_linear(lower: Fraction, width: Fraction, dimension: int) -> dict:
    result = {_ZERO_EXP: _interval(lower)}
    if width:
        exponent = [0] * 5
        exponent[dimension] = 1
        result[tuple(exponent)] = _interval(width)
    return result


def _rotation_tilde(q: list[dict]) -> list[list[dict]]:
    # R_tilde = (w^2 - v.v) I + 2 vv^T + 2w [v]_x.
    # This vector identity is independent of the solver's matrix expansion.
    w, vector = q[0], q[1:]
    scalar = _poly_mul(w, w)
    for component in vector:
        scalar = _poly_add(scalar, _poly_scale(_poly_mul(component, component), -1))
    cross = [[{}, _poly_scale(vector[2], -1), vector[1]],
             [vector[2], {}, _poly_scale(vector[0], -1)],
             [_poly_scale(vector[1], -1), vector[0], {}]]
    result = [[{} for _ in range(3)] for _ in range(3)]
    for row in range(3):
        for column in range(3):
            value = _poly_scale(_poly_mul(vector[row], vector[column]), 2)
            value = _poly_add(value, _poly_scale(_poly_mul(w, cross[row][column]), 2))
            result[row][column] = _poly_add(value, scalar) if row == column else value
    return result


def _essential_polynomial(t: list[dict], rotation: list[list[dict]]) -> list[list[dict]]:
    zero = {}
    cross = [
        [zero, _poly_scale(t[2], -1), t[1]],
        [t[2], zero, _poly_scale(t[0], -1)],
        [_poly_scale(t[1], -1), t[0], zero],
    ]
    essential = [[{} for _ in range(3)] for _ in range(3)]
    for row in range(3):
        for column in range(3):
            for inner in range(3):
                if cross[row][inner] and rotation[inner][column]:
                    term = _poly_mul(cross[row][inner], rotation[inner][column])
                    essential[row][column] = _poly_add(essential[row][column], term)
    return essential


def _residual_polynomial(a: tuple, b: tuple, essential: list[list[dict]]) -> dict:
    result = {}
    for row in range(3):
        for column in range(3):
            if not essential[row][column]:
                continue
            result = _poly_add(result, _poly_scale(essential[row][column], b[row] * a[column]))
    return result


def _bernstein_hull(poly: dict) -> RationalInterval:
    lower, upper = None, None
    ranges = [range(degree + 1) for degree in _DEGREES]
    for beta in product(*ranges):
        coefficient = _interval(0)
        for alpha, value in poly.items():
            if any(a > b for a, b in zip(alpha, beta)):
                continue
            weight = Fraction(1)
            for a, b, degree in zip(alpha, beta, _DEGREES):
                weight *= Fraction(math.comb(b, a), math.comb(degree, a))
            coefficient = coefficient + value * weight
        lower = coefficient.lower if lower is None else min(lower, coefficient.lower)
        upper = coefficient.upper if upper is None else max(upper, coefficient.upper)
    return RationalInterval(lower, upper)


def _distance_from_zero(enclosure: RationalInterval) -> Fraction:
    if enclosure.lower <= 0 <= enclosure.upper:
        return Fraction(0)
    return min(abs(enclosure.lower), abs(enclosure.upper))


def _evaluate_polynomial(poly: dict, coordinates: tuple[Fraction, ...]) -> RationalInterval:
    result = _interval(0)
    for exponent, value in poly.items():
        factor = math.prod(coordinate**power for coordinate, power in zip(coordinates, exponent))
        result = result + value * factor
    return result


def _center_essential(essential, lower, upper, *, sqrt_bits):
    # The polynomial uses s in [0,1]^5. Evaluate exactly at s=(1/2,...,1/2).
    center = tuple((left + right) / 2 for left, right in zip(lower, upper))
    dq = 1 + sum(value**2 for value in center[:3])
    dt = 1 + sum(value**2 for value in center[3:])
    reciprocal = (_interval(dq) * _sqrt_enclosure(dt, bits=sqrt_bits)).reciprocal_positive()
    return [[_evaluate_polynomial(poly, (Fraction(1, 2),) * 5) * reciprocal
             for poly in row] for row in essential]


def _center_b0(a, b, essential, eta_upper, *, sqrt_bits):
    if eta_upper == 2:
        return Fraction(0), Fraction(1), Fraction(1)
    ea = [sum((essential[i][j] * a[j] for j in range(3)), _interval(0)) for i in range(3)]
    etb = [sum((essential[i][j] * b[i] for i in range(3)), _interval(0)) for j in range(3)]
    residual = sum((b[i] * ea[i] for i in range(3)), _interval(0))
    residual_abs_lower = _distance_from_zero(residual)

    def gradient_upper(vector):
        norm2_upper = sum(max(value.lower**2, value.upper**2) for value in vector)
        # For exact unit a,b, ||(I-aa^T) E^T b||^2 = ||E^T b||^2 - r^2.
        squared_upper = max(Fraction(0), norm2_upper - residual_abs_lower**2)
        return min(Fraction(1), _sqrt_enclosure(squared_upper, bits=sqrt_bits).upper + eta_upper)

    return (max(Fraction(0), residual_abs_lower - eta_upper),
            gradient_upper(etb), gradient_upper(ea))


def _cell_fractions(cell: dict) -> tuple[int, int, int, tuple[Fraction, ...], tuple[Fraction, ...]]:
    rotation_chart = cell.get("rotation_chart")
    translation_axis = cell.get("translation_axis")
    translation_sign = cell.get("translation_sign")
    if type(rotation_chart) is not int or rotation_chart not in range(4):
        raise ValueError("Invalid rotation chart")
    if type(translation_axis) is not int or translation_axis not in range(3):
        raise ValueError("Invalid translation chart")
    if type(translation_sign) is not int or translation_sign not in (-1, 1):
        raise ValueError("Invalid translation sign")
    lower = tuple(_binary_fraction(value, "cell lower") for value in cell.get("lower", []))
    upper = tuple(_binary_fraction(value, "cell upper") for value in cell.get("upper", []))
    if (len(lower) != 5 or len(upper) != 5 or any(a > b for a, b in zip(lower, upper))
            or any(a < -1 or b > 1 for a, b in zip(lower, upper))):
        raise ValueError("Cell endpoints must be ordered five-vectors inside [-1,1]")
    return rotation_chart, translation_axis, translation_sign, lower, upper


def replay_cell_lower_bound(public_path: Path, cell: dict, *, incumbent: tuple[int, ...] | list[int] | None = None,
                            scale_bits: int = 32, v_floor: float = 1e-24, sqrt_bits: int = 192,
                            expected_input_sha256: str | None = None) -> dict:
    """Rebuild B0/B1 outward bounds and independent DP for one cell.

    All inputs are fixed binary64 values interpreted as exact rationals; bearing
    and pose normalization are real operations enclosed at ``sqrt_bits``.
    No stored bound matrix, assignment or solver cache is used.
    """
    if type(scale_bits) is not int or not 0 <= scale_bits <= 64:
        raise ValueError("scale_bits must be an integer in [0,64]")
    if type(sqrt_bits) is not int or sqrt_bits < 64:
        raise ValueError("sqrt_bits must be an integer of at least 64")
    floor = _binary_fraction(v_floor, "v_floor")
    if floor <= 0:
        raise ValueError("v_floor must be positive")
    scene = _read_raw_scene(Path(public_path), sqrt_bits=sqrt_bits)
    if expected_input_sha256 is not None and scene["input_sha256"] != expected_input_sha256:
        raise ValueError("Public input hash differs from the expected frozen input")
    if incumbent is not None:
        incumbent = tuple(incumbent)
        if (len(incumbent) != scene["n"] or any(type(value) is not int for value in incumbent)
                or sorted(incumbent) != list(range(scene["n"]))):
            raise ValueError("Incumbent must be a complete permutation of B columns")
    rotation_chart, translation_axis, translation_sign, lower, upper = _cell_fractions(cell)
    q: list[dict | None] = [None] * 4
    q[rotation_chart] = _poly_linear(Fraction(1), Fraction(0), 0)
    q_axes = [index for index in range(4) if index != rotation_chart]
    for dimension, component in enumerate(q_axes):
        q[component] = _poly_linear(lower[dimension], upper[dimension] - lower[dimension], dimension)
    rotation = _rotation_tilde(q)

    t: list[dict | None] = [None] * 3
    t[translation_axis] = _poly_linear(Fraction(translation_sign), Fraction(0), 0)
    t_axes = [index for index in range(3) if index != translation_axis]
    for dimension, component in enumerate(t_axes):
        t[component] = _poly_linear(lower[3 + dimension], upper[3 + dimension] - lower[3 + dimension],
                                    3 + dimension)
    essential = _essential_polynomial(t, rotation)

    dq_max = Fraction(1) + sum(max(lower[i] ** 2, upper[i] ** 2) for i in range(3))
    dt_max = Fraction(1) + sum(max(lower[3 + i] ** 2, upper[3 + i] ** 2) for i in range(2))
    sqrt_dt_upper = _sqrt_enclosure(dt_max, bits=sqrt_bits).upper
    residual_denominator = dq_max * sqrt_dt_upper
    halfwidth = tuple((right - left) / 2 for left, right in zip(lower, upper))
    eta_upper = min(Fraction(2),
                    2 * _sqrt_enclosure(sum(value**2 for value in halfwidth[:3]), bits=sqrt_bits).upper
                    + _sqrt_enclosure(sum(value**2 for value in halfwidth[3:]), bits=sqrt_bits).upper)
    center_essential = None if eta_upper == 2 else _center_essential(
        essential, lower, upper, sqrt_bits=sqrt_bits)
    scale = 1 << scale_bits
    matrices = {key: [[Fraction(0) for _ in range(scene["n"])] for _ in range(scene["n"])]
                for key in ("combined", "b0", "b1")}
    bernstein_count = 0
    for epoch in range(scene["k"]):
        for row in range(scene["n"]):
            for column in range(scene["n"]):
                a, b = scene["bearing_a"][epoch][row], scene["bearing_b"][epoch][column]
                polynomial = _residual_polynomial(a, b, essential)
                envelope = _bernstein_hull(polynomial)
                bernstein_count += 108
                b1_lower = _distance_from_zero(envelope) / residual_denominator
                b0_lower, ga_upper, gb_upper = _center_b0(
                    a, b, center_essential, eta_upper, sqrt_bits=sqrt_bits)
                variance_upper = max(
                    floor,
                    scene["sigma_a"][epoch][row]**2 * ga_upper**2
                    + scene["sigma_b"][epoch][column]**2 * gb_upper**2,
                )
                for key, residual_lower in (("combined", max(b0_lower, b1_lower)),
                                            ("b0", b0_lower), ("b1", b1_lower)):
                    matrices[key][row][column] += residual_lower**2 / variance_upper

    # Sum K rational observation bounds before the single downward edge
    # quantization, retaining the strict loss < N / 2**scale_bits per assignment.
    integers = {key: [[int(value * scale) for value in row] for row in matrix]
                for key, matrix in matrices.items()}
    costs = integers["combined"]
    positive_edges = sum(value > 0 for row in costs for value in row)

    ordinary = assignment_dp(costs)
    competition = None
    if incumbent is not None:
        competition = assignment_dp(costs, exclude_mapping=incumbent)
    geometry = {key: cell[key] for key in ("rotation_chart", "translation_axis", "translation_sign", "lower", "upper")}
    return {
        "schema_version": "exact-rational-cell-bound-v1",
        "input_sha256": scene["input_sha256"], "n": scene["n"], "k": scene["k"],
        "cell_id": cell.get("cell_id"), "incumbent_version": cell.get("incumbent_version"),
        "cell": geometry, "incumbent_mapping_columns": incumbent,
        "scale_bits": scale_bits, "sqrt_bits": sqrt_bits,
        "v_floor_binary64": float(v_floor),
        "v_floor_exact": {"numerator": str(floor.numerator), "denominator": str(floor.denominator)},
        "precision_mode": "exact_binary_rational_with_dyadic_sqrt_enclosure",
        "bound_status": "single_cell_exact_interval_lower_bound",
        "interval_certified": False,
        "coverage_closed": False,
        "confirmed_match": False,
        "pruning": False,
        "edge_costs_integer": costs,
        "b0_edge_costs_integer": integers["b0"], "b1_edge_costs_integer": integers["b1"],
        "positive_edge_count": positive_edges,
        "bernstein_coefficients_replayed": bernstein_count,
        "ordinary": ordinary,
        "competition": competition,
        "objective_scope": "objective_v1 on exact real normalization of the fixed binary64 JSON inputs",
        "variance_upper_rule": "B0 outward center projected-gradient norm plus eta, capped by one; floor applied as a maximum",
        "cell_local_only": True,
    }
