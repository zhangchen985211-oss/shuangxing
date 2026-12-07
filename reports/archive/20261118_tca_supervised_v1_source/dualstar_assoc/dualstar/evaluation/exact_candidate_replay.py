"""Independent objective upper bounds and oriented-ray depth replay.

The certified point is the real normalization of the supplied binary64
q_bar/t_bar, never a floating rotation matrix. Squared residuals and tangent
gradient norms are rational after their normalization radicals cancel.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

from dualstar.evaluation.exact_bound_replay import (
    RationalInterval, _binary_fraction, _read_raw_scene, _sqrt_enclosure,
)


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _vector(values, size, label):
    if not isinstance(values, (tuple, list)) or len(values) != size:
        raise ValueError(f"{label} must have {size} components")
    return tuple(_binary_fraction(value, label) for value in values)


def _scaled_direction(values, size, label):
    raw = _vector(values, size, label)
    scale = max(abs(value) for value in raw)
    if scale == 0:
        raise ValueError(f"{label} cannot be zero")
    # Exact positive rescaling preserves the real normalized point and avoids
    # absolute sqrt grids losing tiny or enormous input directions.
    return tuple(value / scale for value in raw)


def _rotation(q):
    w, *v = q
    norm2 = _dot(q, q)
    skew = ((0, -v[2], v[1]), (v[2], 0, -v[0]), (-v[1], v[0], 0))
    return tuple(tuple(((w*w - _dot(v, v)) * (i == j)
                        + 2*v[i]*v[j] + 2*w*skew[i][j]) / norm2
                       for j in range(3)) for i in range(3))


def propose_quaternion(rotation):
    """Convert an old saved R to a binary64 proposal, outside the proof.

    The replay must subsequently certify this quaternion's real normalized
    rotation. No claim equates that exact point with the old floating R.
    """
    if not isinstance(rotation, (list, tuple)) or len(rotation) != 3:
        raise ValueError("Saved rotation must be 3 by 3")
    r = tuple(_vector(row, 3, "Saved rotation") for row in rotation)
    columns = tuple(tuple(r[i][j] for i in range(3)) for j in range(3))
    tolerance = Fraction.from_float(1e-8)
    if (any(abs(_dot(a, b) - (i == j)) > tolerance
            for i, a in enumerate(columns) for j, b in enumerate(columns))
            or abs(_dot(r[0], _cross(r[1], r[2])) - 1) > tolerance):
        raise ValueError("Saved rotation is outside the SO(3) proposal tolerance")
    r = [[float(value) for value in row] for row in r]
    trace = sum(r[i][i] for i in range(3))
    radicands = [1 + trace] + [1 + 2*r[i][i] - trace for i in range(3)]
    chosen = max(range(4), key=lambda i: radicands[i])
    q = [0.] * 4
    q[chosen] = math.sqrt(radicands[chosen]) / 2
    divisor = 4*q[chosen]
    antisymmetric = [r[2][1]-r[1][2], r[0][2]-r[2][0], r[1][0]-r[0][1]]
    if chosen == 0:
        q[1:] = [value / divisor for value in antisymmetric]
    else:
        axis = chosen - 1
        q[0] = antisymmetric[axis] / divisor
        for other in range(3):
            if other != axis:
                q[other + 1] = (r[axis][other] + r[other][axis]) / divisor
    return q


def _dyadic(value, bits):
    scale = 1 << bits
    lower = value.numerator * scale // value.denominator
    upper = -((-value.numerator * scale) // value.denominator)
    return RationalInterval(Fraction(lower, scale), Fraction(upper, scale))


def _directed_float(value, *, upward):
    try:
        result = float(value)
    except OverflowError:
        result = math.inf if value > 0 else -math.inf
    if not math.isfinite(result):
        if value > 0 and not upward:
            return sys.float_info.max
        if value < 0 and upward:
            return -sys.float_info.max
        return None  # Unbounded binary64 representation; rational endpoint remains available.
    represented = Fraction.from_float(result)
    if upward and represented < value:
        result = math.nextafter(result, math.inf)
    if not upward and represented > value:
        result = math.nextafter(result, -math.inf)
    return result if math.isfinite(result) else None


def _fraction_json(value):
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def _pack(interval):
    return {"lower": _fraction_json(interval.lower), "upper": _fraction_json(interval.upper),
            "float_lower": _directed_float(interval.lower, upward=False),
            "float_upper": _directed_float(interval.upper, upward=True)}


def _raw_vectors(path, scene):
    # The shared evaluator parser performs all schema/core-input checks. Bind
    # this second raw-value read to those exact validated bytes before using it.
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != scene["input_sha256"]:
        raise ValueError("Public input changed during exact candidate replay")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    return {(row["epoch"], row["camera"], row["tracklet"]):
            _vector(row["bearing"], 3, "bearing") for row in rows}


def replay_candidate(public_path: Path, mapping_ids, q_bar, t_bar, *,
                     v_floor: float = 1e-24, depth_margin: float = 1e-9,
                     parallax_sine_floor: float = 1e-10, sqrt_bits: int = 192,
                     retry_sqrt_bits: int = 384,
                     expected_input_sha256: str | None = None) -> dict:
    """Enclose objective_v1 and the two-column LS depths of a fixed proposal.

    Near-parallel rays are unresolved by policy, never evidence that a mapping
    is infeasible. A depth interval crossing the strict margin is recomputed
    at the retry precision and remains NUMERICAL_UNCERTAIN if undecidable.
    """
    if (type(sqrt_bits) is not int or sqrt_bits < 64 or type(retry_sqrt_bits) is not int
            or retry_sqrt_bits < sqrt_bits):
        raise ValueError("Expected integer precisions 64 <= sqrt_bits <= retry_sqrt_bits")
    floor = _binary_fraction(v_floor, "v_floor")
    margin = _binary_fraction(depth_margin, "depth_margin")
    parallax_floor = _binary_fraction(parallax_sine_floor, "parallax_sine_floor")
    if floor <= 0 or margin < 0 or not 0 <= parallax_floor < 1:
        raise ValueError("Invalid positive floor, nonnegative depth margin or parallax floor")
    scene = _read_raw_scene(Path(public_path), sqrt_bits=sqrt_bits)
    if expected_input_sha256 is not None and scene["input_sha256"] != expected_input_sha256:
        raise ValueError("Public input hash differs from the expected frozen input")
    if (not isinstance(mapping_ids, (list, tuple)) or len(mapping_ids) != scene["n"]
            or any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                   or any(type(value) is not int for value in pair) for pair in mapping_ids)):
        raise ValueError("Mapping must contain complete explicit integer ID pairs")
    mapping = dict(mapping_ids)
    if (len(mapping) != scene["n"] or sorted(mapping) != scene["ids_a"]
            or sorted(mapping.values()) != scene["ids_b"]):
        raise ValueError("Mapping must be a complete bijection of public A/B IDs")
    raw = _raw_vectors(public_path, scene)
    q = _scaled_direction(q_bar, 4, "q_bar")
    t = _scaled_direction(t_bar, 3, "t_bar")
    rotation, dt = _rotation(q), _dot(t, t)
    J = RationalInterval(0, 0)
    depths, precision_attempts = [], [sqrt_bits]
    for epoch in range(scene["k"]):
        for i, a_id in enumerate(scene["ids_a"]):
            b_id = mapping[a_id]
            j = scene["ids_b"].index(b_id)
            a, b = raw[(epoch, "A", a_id)], raw[(epoch, "B", b_id)]
            alpha, beta = _dot(a, a), _dot(b, b)
            u = tuple(_dot(row, a) for row in rotation)
            ea = _cross(t, u)
            etb = tuple(_dot(tuple(rotation[i][j] for i in range(3)), _cross(b, t))
                        for j in range(3))
            residual2 = _dot(b, ea)**2 / (alpha*beta*dt)
            ga2 = _dot(etb, etb) / (beta*dt) - residual2
            gb2 = _dot(ea, ea) / (alpha*dt) - residual2
            if ga2 < 0 or gb2 < 0:
                raise ArithmeticError("Exact tangent gradient squared is negative")
            variance = scene["sigma_a"][epoch][i]**2 * ga2 + scene["sigma_b"][epoch][j]**2 * gb2
            J = J + _dyadic(residual2 / max(floor, variance), sqrt_bits)
            c = _dot(u, b)
            determinant = alpha*beta - c*c
            sine2 = determinant / (alpha*beta)
            entry = {"epoch": epoch, "a_id": a_id, "b_id": b_id,
                     "parallax_sine_squared": _fraction_json(sine2)}
            if determinant < 0:
                raise ArithmeticError("Exact ray Gram determinant is negative")
            if sine2 <= parallax_floor**2:
                entry.update(status="NUMERICAL_UNCERTAIN", reason="parallel_or_below_parallax_floor",
                             sqrt_bits=None, depth_a=None, depth_b=None)
            else:
                rat, bt = _dot(u, t), _dot(b, t)
                ca = (c*bt - beta*rat) / determinant
                cb = (alpha*bt - c*rat) / determinant
                for bits in dict.fromkeys((sqrt_bits, retry_sqrt_bits)):
                    da = _sqrt_enclosure(alpha/dt, bits=bits) * ca
                    db = _sqrt_enclosure(beta/dt, bits=bits) * cb
                    if da.lower > margin and db.lower > margin:
                        status = "passed"
                    elif da.upper <= margin or db.upper <= margin:
                        status = "failed_positive_depth"
                    else:
                        status = "NUMERICAL_UNCERTAIN"
                    if bits not in precision_attempts:
                        precision_attempts.append(bits)
                    if status != "NUMERICAL_UNCERTAIN":
                        break
                entry.update(status=status, sqrt_bits=bits, depth_a=_pack(da), depth_b=_pack(db))
            depths.append(entry)
    status = ("failed_positive_depth" if any(row["status"] == "failed_positive_depth" for row in depths)
              else "NUMERICAL_UNCERTAIN" if any(row["status"] == "NUMERICAL_UNCERTAIN" for row in depths)
              else "passed")
    # Final binding also catches replacement during the computation.
    if hashlib.sha256(Path(public_path).read_bytes()).hexdigest() != scene["input_sha256"]:
        raise ValueError("Public input changed during exact candidate replay")
    return {
        "schema_version": "exact-rational-candidate-replay-v1", "status": status,
        "input_sha256": scene["input_sha256"], "n": scene["n"], "k": scene["k"],
        "mapping_ids": [[a, mapping[a]] for a in scene["ids_a"]],
        "mapping_columns": [scene["ids_b"].index(mapping[a]) for a in scene["ids_a"]],
        "pose_raw_binary64": {"q_bar": [float(value) for value in q_bar],
                              "t_bar": [float(value) for value in t_bar]},
        "pose_definition": "real normalization of exact binary64 q_bar/t_bar; q order w,x,y,z",
        "precision_mode": "exact_rational_squared_objective_and_outward_dyadic_depth_sqrt",
        "sqrt_bits": sqrt_bits, "retry_sqrt_bits": retry_sqrt_bits,
        "precision_attempts": precision_attempts,
        "v_floor_binary64": float(v_floor), "v_floor_exact": _fraction_json(floor),
        "depth_margin_binary64": float(depth_margin), "depth_margin_exact": _fraction_json(margin),
        "parallax_sine_floor_binary64": float(parallax_sine_floor),
        "parallax_sine_floor_exact": _fraction_json(parallax_floor),
        "J_interval": _pack(J), "objective_upper_bound_proved": True,
        "J_interval_width_max": _fraction_json(Fraction(scene["n"]*scene["k"], 1 << sqrt_bits)),
        "positive_depth_proved": status == "passed",
        "feasible_upper_bound_proved": status == "passed",
        "depths": depths,
        "input_core_checks": "passed", "calibrated_quality_gates_applied": False,
        "interval_certified": False, "coverage_closed": False,
        "confirmed_match": False, "pruning": False,
        "objective_scope": "objective_v1 on exact real normalization of fixed binary64 JSON inputs",
        "scope": "Fixed candidate objective and two-column least-squares ray depths only; full coverage and calibrated rank/condition gates remain separate.",
    }
