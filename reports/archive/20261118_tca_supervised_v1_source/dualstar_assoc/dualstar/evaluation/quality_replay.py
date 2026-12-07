"""Public-input local geometry diagnostics, independent of solver Jacobians.

The five columns use left rotation increments and an orthonormal tangent frame
at the certified translation. Numerical eigensolvers only propose a basis;
all reported spectral enclosures are checked with rational interval arithmetic.
Local full rank says nothing about the uniqueness of a discrete mapping.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
from pathlib import Path

import numpy as np

from dualstar.evaluation.exact_bound_replay import (
    RationalInterval as Interval, _binary_fraction, _read_raw_scene, _sqrt_enclosure,
)
from dualstar.evaluation.exact_candidate_replay import (
    _cross, _dot, _fraction_json, _pack, _raw_vectors, _rotation, _scaled_direction,
    replay_candidate,
)


@dataclass(frozen=True)
class QualityThresholds:
    min_pose_singular_value: float | None = None
    max_pose_condition: float | None = None
    max_depth_condition: float | None = None

    def validate(self):
        for name, value in asdict(self).items():
            if value is not None:
                exact = _binary_fraction(value, name)
                if exact <= 0 or (name.startswith("max_") and exact < 1):
                    raise ValueError(f"Invalid quality threshold: {name}")


class _Arithmetic:
    def __init__(self, bits):
        self.bits = bits
        self.scale = 1 << bits

    def interval(self, value):
        value = value if isinstance(value, Interval) else Interval(value, value)
        lo, hi = value.lower * self.scale, value.upper * self.scale
        return Interval(Fraction(lo.numerator // lo.denominator, self.scale),
                        Fraction(-(-hi.numerator // hi.denominator), self.scale))

    def add(self, left, right):
        return self.interval(self.interval(left) + self.interval(right))

    def sub(self, left, right):
        return self.add(left, -self.interval(right))

    def mul(self, left, right):
        return self.interval(self.interval(left) * self.interval(right))

    def div(self, left, right):
        return self.mul(left, self.interval(right).reciprocal_positive())

    def dot(self, left, right):
        return self.interval(sum((self.mul(a, b) for a, b in zip(left, right)), Interval(0, 0)))

    def cross(self, a, b):
        return tuple(self.sub(self.mul(a[i], b[j]), self.mul(a[j], b[i]))
                     for i, j in ((1, 2), (2, 0), (0, 1)))

    def sqrt(self, value):
        value = self.interval(value)
        if value.upper < 0:
            raise ArithmeticError("Negative squared norm enclosure")
        return Interval(_sqrt_enclosure(max(0, value.lower), self.bits).lower,
                        _sqrt_enclosure(max(0, value.upper), self.bits).upper)


def _jacobian(scene, raw, mapping, q, t, floor, bits):
    op = _Arithmetic(bits)
    rotation = _rotation(q)
    norm_t = op.sqrt(_dot(t, t))
    direction = tuple(op.div(value, norm_t) for value in t)
    axis = min(range(3), key=lambda index: abs(t[index]))
    # e1=(e_axis-t*t_axis)/sqrt(1-t_axis^2), e2=t cross e1.
    normalizer = op.sqrt(1 - t[axis]**2 / _dot(t, t))
    tangent1 = tuple(op.div(op.sub(int(i == axis), op.mul(direction[i], direction[axis])),
                            normalizer) for i in range(3))
    tangent2 = op.cross(direction, tangent1)
    rows, residuals, floor_branches = [], [], []
    for epoch in range(scene["k"]):
        for i, a_id in enumerate(scene["ids_a"]):
            j = scene["ids_b"].index(mapping[a_id])
            a, b = scene["bearing_a"][epoch][i], scene["bearing_b"][epoch][j]
            ar, br = raw[(epoch, "A", a_id)], raw[(epoch, "B", mapping[a_id])]
            ur = tuple(_dot(row, ar) for row in rotation)
            alpha, beta, dt = _dot(ar, ar), _dot(br, br), _dot(t, t)
            r2 = _dot(br, _cross(t, ur))**2 / (alpha * beta * dt)
            bxt = _cross(br, t)
            etb_raw = tuple(_dot(tuple(rotation[k][d] for k in range(3)), bxt) for d in range(3))
            ga2 = _dot(etb_raw, etb_raw) / (beta * dt) - r2
            gb2 = _dot(_cross(t, ur), _cross(t, ur)) / (alpha * dt) - r2
            sa2, sb2 = scene["sigma_a"][epoch][i]**2, scene["sigma_b"][epoch][j]**2
            exact_variance = sa2 * ga2 + sb2 * gb2
            if exact_variance == floor:
                return None, None, {"reason": "variance_floor_nondifferentiable", "epoch": epoch,
                                    "a_id": a_id, "b_id": mapping[a_id]}
            root_variance = op.sqrt(max(floor, exact_variance))
            u = tuple(op.dot(row, a) for row in rotation)
            h, g = op.cross(direction, u), op.cross(b, direction)
            residual = op.dot(b, h)
            z = op.div(residual, root_variance)
            residuals.append(z)
            gradients = []
            for column in range(5):
                if column < 3:
                    du = op.cross(tuple(int(k == column) for k in range(3)), u)
                    dh, dg = op.cross(direction, du), (Interval(0, 0),) * 3
                else:
                    du = (Interval(0, 0),) * 3
                    tangent = (tangent1, tangent2)[column - 3]
                    dh, dg = op.cross(tangent, u), op.cross(b, tangent)
                dr = op.dot(b, dh)
                # V=sa^2*(||b cross t||^2-r^2)+sb^2*(||t cross u||^2-r^2).
                dv = op.add(op.mul(2 * sa2, op.sub(op.dot(g, dg), op.mul(residual, dr))),
                            op.mul(2 * sb2, op.sub(op.dot(h, dh), op.mul(residual, dr))))
                correction = (op.div(op.mul(residual, dv),
                                     op.mul(2 * exact_variance, root_variance))
                              if exact_variance > floor else Interval(0, 0))
                gradients.append(op.sub(op.div(dr, root_variance), correction))
            rows.append(gradients)
            floor_branches.append("above_floor" if exact_variance > floor else "below_floor")
    return rows, residuals, {"tangent_axis": axis, "variance_branches": floor_branches}


def _gershgorin(matrix):
    radii = [sum(max(abs(value.lower), abs(value.upper)) for j, value in enumerate(row) if i != j)
             for i, row in enumerate(matrix)]
    return (min(matrix[i][i].lower - radii[i] for i in range(len(matrix))),
            max(matrix[i][i].upper + radii[i] for i in range(len(matrix))))


def _spectral_enclosure(rows, bits):
    op = _Arithmetic(bits)
    columns = list(zip(*rows))
    gram = [[op.dot(a, b) for b in columns] for a in columns]
    try:
        midpoint = np.array([[float((value.lower + value.upper) / 2) for value in row] for row in gram])
    except OverflowError:
        return None, "spectral_proposal_outside_binary64_range"
    if not np.isfinite(midpoint).all():
        return None, "spectral_proposal_outside_binary64_range"
    try:
        _, vectors = np.linalg.eigh(midpoint)
    except np.linalg.LinAlgError:
        return None, "spectral_proposal_failed"
    if not np.isfinite(vectors).all():
        return None, "nonfinite_spectral_proposal"
    basis = [tuple(Fraction.from_float(float(value)) for value in column) for column in vectors.T]
    basis_gram = [[op.dot(a, b) for b in basis] for a in basis]
    qlo, qhi = _gershgorin(basis_gram)
    if qlo <= 0:
        return None, "spectral_proposal_basis_not_proved_invertible"
    transformed = [[op.dot(a, tuple(op.dot(row, b) for row in gram)) for b in basis] for a in basis]
    blo, bhi = _gershgorin(transformed)
    # For y=Qx, Rayleigh(G,y)=x'Q'GQx / x'Q'Qx. Q need not be exactly orthogonal.
    eigen_lower, eigen_upper = max(Fraction(0), blo / qhi), max(Fraction(0), bhi / qlo)
    singular = Interval(_sqrt_enclosure(eigen_lower, bits).lower,
                        _sqrt_enclosure(eigen_upper, bits).upper)
    condition = (_sqrt_enclosure(eigen_upper / eigen_lower, bits) if eigen_lower > 0 else None)
    diagnostic_error = None
    try:
        values = np.linalg.svd(np.array([[float((v.lower + v.upper) / 2) for v in row] for row in rows]),
                               compute_uv=False).tolist()
    except (np.linalg.LinAlgError, OverflowError) as exc:
        values, diagnostic_error = None, type(exc).__name__
    return {"gram": [[_pack(value) for value in row] for row in gram],
            "squared_singular_value_enclosure": _pack(Interval(eigen_lower, eigen_upper)),
            "singular_value_enclosure": _pack(singular),
            "condition_upper_enclosure": _pack(condition) if condition else None,
            "rank_five_proved": eigen_lower > 0,
            "numerical_singular_values_diagnostic": values,
            "numerical_singular_values_error": diagnostic_error,
            "numerical_rank_is_not_proof": True,
            "basis_gram_gershgorin": _pack(Interval(qlo, qhi)),
            "transformed_gram_gershgorin": _pack(Interval(blo, bhi)),
            "proposal_basis_binary64_columns": [[float(x) for x in column] for column in basis],
            "proof": "rational congruence and Gershgorin bounds; no assumption of exact orthogonality"}, None


def _depth_quality(candidate, bits):
    entries, upper = [], Fraction(1)
    for row in candidate["depths"]:
        value = row["parallax_sine_squared"]
        sine2 = Fraction(int(value["numerator"]), int(value["denominator"]))
        condition = None
        if sine2 > 0:
            sine = _sqrt_enclosure(sine2, bits)
            cosine = _sqrt_enclosure(1 - sine2, bits)
            if sine.lower > 0:
                condition = (Interval(1, 1) + cosine) * sine.reciprocal_positive()
                upper = max(upper, condition.upper)
        entries.append({"epoch": row["epoch"], "a_id": row["a_id"], "b_id": row["b_id"],
                        "rank_two_proved": sine2 > 0, "condition_enclosure": _pack(condition) if condition else None})
    return {"definition": "spectral condition of [R a_unit, -b_unit]; (1+abs(cos(theta)))/sin(theta)",
            "all_rank_two_proved": all(row["rank_two_proved"] for row in entries),
            "maximum_condition_upper": _fraction_json(upper) if all(row["condition_enclosure"] for row in entries) else None,
            "entries": entries}


def _policy_result(spectrum, depths, thresholds):
    thresholds.validate()
    values = asdict(thresholds)
    if any(value is None for value in values.values()):
        return {"status": "QUALITY_THRESHOLDS_UNFROZEN", "passed": False, "thresholds": values,
                "checks": {}, "missing": [key for key, value in values.items() if value is None]}
    checks = {}
    if spectrum and spectrum["rank_five_proved"]:
        bound = spectrum["singular_value_enclosure"]["lower"]
        lower = Fraction(int(bound["numerator"]), int(bound["denominator"]))
        condition = spectrum["condition_upper_enclosure"]["upper"]
        upper = Fraction(int(condition["numerator"]), int(condition["denominator"]))
        checks["pose_rank"] = lower > _binary_fraction(values["min_pose_singular_value"], "threshold")
        checks["pose_condition"] = upper <= _binary_fraction(values["max_pose_condition"], "threshold")
    else:
        checks.update(pose_rank=False, pose_condition=False)
    condition = depths["maximum_condition_upper"]
    checks["depth_condition"] = bool(condition and
        Fraction(int(condition["numerator"]), int(condition["denominator"])) <=
        _binary_fraction(values["max_depth_condition"], "threshold"))
    passed = all(checks.values())
    return {"status": "passed" if passed else "QUALITY_NOT_PROVED", "passed": passed,
            "thresholds": values, "checks": checks, "missing": []}


def replay_quality(public_path: Path, mapping_ids, q_bar, t_bar, *, v_floor=1e-24,
                   sqrt_bits=192, retry_sqrt_bits=384, expected_input_sha256=None,
                   thresholds: QualityThresholds | None = None) -> dict:
    """Rebuild the candidate and its local Jacobian; thresholds default to unset.

    A conservative bound failing a supplied gate means NOT PROVED, not that a
    mapping is impossible. This API never decides confirmation or prunes cells.
    """
    thresholds = thresholds if thresholds is not None else QualityThresholds()
    if not isinstance(thresholds, QualityThresholds):
        raise ValueError("Expected QualityThresholds")
    thresholds.validate()
    candidate = replay_candidate(public_path, mapping_ids, q_bar, t_bar, v_floor=v_floor,
                                 sqrt_bits=sqrt_bits, retry_sqrt_bits=retry_sqrt_bits,
                                 expected_input_sha256=expected_input_sha256)
    q, t = _scaled_direction(q_bar, 4, "q_bar"), _scaled_direction(t_bar, 3, "t_bar")
    floor = _binary_fraction(v_floor, "v_floor")
    spectrum, rows, residuals, metadata, reason = None, None, None, {}, None
    attempts = []
    for bits in dict.fromkeys((sqrt_bits, retry_sqrt_bits)):
        attempts.append(bits)
        scene = _read_raw_scene(Path(public_path), sqrt_bits=bits)
        if scene["input_sha256"] != candidate["input_sha256"]:
            raise ValueError("Public input changed during quality replay")
        raw = _raw_vectors(public_path, scene)
        try:
            rows, residuals, metadata = _jacobian(scene, raw, dict(mapping_ids), q, t, floor, bits)
        except ArithmeticError:
            rows, residuals, spectrum = None, None, None
            reason = "interval_denominator_not_resolved"
            continue
        if rows is None:
            reason = metadata["reason"]
            break
        spectrum, reason = _spectral_enclosure(rows, bits)
        if spectrum and spectrum["rank_five_proved"]:
            current_policy = _policy_result(spectrum, _depth_quality(candidate, bits), thresholds)
            if current_policy["passed"] or current_policy["status"] == "QUALITY_THRESHOLDS_UNFROZEN":
                break
    depths = _depth_quality(candidate, bits)
    policy = _policy_result(spectrum, depths, thresholds)
    if hashlib.sha256(Path(public_path).read_bytes()).hexdigest() != candidate["input_sha256"]:
        raise ValueError("Public input changed during quality replay")
    return {"schema_version": "independent-local-quality-replay-v1",
            "status": "diagnostics_complete" if spectrum and spectrum["rank_five_proved"] else "NUMERICAL_UNCERTAIN",
            "input_sha256": candidate["input_sha256"], "mapping_ids": candidate["mapping_ids"],
            "pose_raw_binary64": candidate["pose_raw_binary64"], "candidate_replay": candidate,
            "objective_version": "objective_v1", "sqrt_bits": bits, "precision_attempts": attempts,
            "jacobian_definition": "dz/d(delta_rotation_left_xyz, delta_translation_orthonormal_tangent_12) at zero",
            "jacobian_intervals": [[_pack(v) for v in row] for row in rows] if rows else None,
            "whitened_residual_intervals": [_pack(v) for v in residuals] if residuals else None,
            "jacobian_metadata": metadata, "pose_spectrum": spectrum, "uncertainty_reason": reason,
            "depth_quality": depths, "quality_policy": policy,
            "calibrated_quality_gates_applied": False,
            "scope": "Local rank and conditioning only; input motion and calibrated confirmation remain separate.",
            "interval_certified": False, "coverage_closed": False, "confirmed_match": False, "pruning": False}
