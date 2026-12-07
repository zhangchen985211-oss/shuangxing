"""Strict rational oracles for the candidate proof, including oriented signs."""

from fractions import Fraction as F
import ast
import inspect
import json
import math

import numpy as np
import pytest

import dualstar.evaluation.exact_candidate_replay as replay_module
from dualstar.evaluation.exact_candidate_replay import propose_quaternion, replay_candidate


Q = [1., .125, -.25, .5]
T = [1., .5, -.25]


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _hamilton(a, b):
    c = _cross(a[1:], b[1:])
    return [a[0]*b[0]-_dot(a[1:], b[1:])] + [
        a[0]*b[i+1]+b[0]*a[i+1]+c[i] for i in range(3)]


def _rotate(q, v):
    conjugate = [q[0], *[-x for x in q[1:]]]
    return [x/_dot(q, q) for x in _hamilton(_hamilton(q, [F(0), *v]), conjugate)[1:]]


def _scene(tmp_path, *, k=2, raw_scale=1., axes=None):
    q = list(map(F, Q))
    t = np.array(T) / np.linalg.norm(T)
    rows, mapping = [], [[7+3*i, 1003+7*(4-i)] for i in range(5)]
    for epoch in range(k):
        for i, (a_id, b_id) in enumerate(mapping):
            point = np.array([-.6+.25*i+.04*epoch, -.4+.1*i-.03*epoch, -4.-.3*i])
            if axes:
                a, b = map(np.asarray, axes)
            else:
                a = point / np.linalg.norm(point)
                b = np.array(list(map(float, _rotate(q, list(map(F, point)))))) + t
                b = b / np.linalg.norm(b)
            for camera, tracklet, bearing in (("A", a_id, a), ("B", b_id, b)):
                rows.append({"epoch": epoch, "camera": camera, "tracklet": tracklet,
                             "bearing": (bearing*raw_scale).tolist(), "sigma_rad": 2.**-10,
                             "frame_time_s": float(epoch)})
    path = tmp_path / "public.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path, mapping, rows


def _fraction(encoded):
    return F(int(encoded["numerator"]), int(encoded["denominator"]))


def _endpoints(encoded):
    return _fraction(encoded["lower"]), _fraction(encoded["upper"])


def _oracle(rows, mapping, q, t, floor):
    raw = {(row["epoch"], row["camera"], row["tracklet"]): list(map(F, row["bearing"])) for row in rows}
    sigma = F(rows[0]["sigma_rad"])
    q, t = list(map(F, q)), list(map(F, t))
    dt = _dot(t, t)
    conjugate = [q[0], *[-v for v in q[1:]]]
    costs, depth_squared = [], []
    for epoch in sorted({row["epoch"] for row in rows}):
        for a_id, b_id in mapping:
            a, b = raw[epoch, "A", a_id], raw[epoch, "B", b_id]
            alpha, beta = _dot(a, a), _dot(b, b)
            u = _rotate(q, a)
            ea = _cross(t, u)
            etb = _rotate(conjugate, _cross(b, t))
            r2 = _dot(b, ea)**2/(alpha*beta*dt)
            # Direct rational tangent projections, independent of ||v||²-r².
            pa = [x - _dot(a, etb)*y/alpha for x, y in zip(etb, a)]
            pb = [x - _dot(b, ea)*y/beta for x, y in zip(ea, b)]
            variance = sigma**2 * (_dot(pa, pa)/(beta*dt) + _dot(pb, pb)/(alpha*dt))
            costs.append(r2/max(F(floor), variance))
            # Eliminate the first variable in the unnormalized 2-column
            # normal equations instead of copying the replay's closed form.
            c = _dot(u, b)
            rhs_a, rhs_b = -_dot(u, t), _dot(b, t)
            mu_b = (rhs_b + c*rhs_a/alpha) / (beta - c*c/alpha)
            mu_a = (rhs_a + c*mu_b)/alpha
            depth_squared.append((mu_a**2*alpha/dt, mu_b**2*beta/dt))
    return costs, depth_squared


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("floor", [1e-24, 1., 1e4])
@pytest.mark.parametrize("raw_scale", [1., 1.+2.**-30])
def test_exact_candidate_encloses_rational_objective_and_positive_depths(tmp_path, k, floor, raw_scale):
    path, mapping, rows = _scene(tmp_path, k=k, raw_scale=raw_scale)
    result = replay_candidate(path, mapping, Q, T, v_floor=floor)
    assert result["status"] == "passed" and result["feasible_upper_bound_proved"]
    assert not any(result[key] for key in ("confirmed_match", "coverage_closed", "interval_certified", "pruning"))
    costs, depths2 = _oracle(rows, mapping, Q, T, floor)
    lower, upper = _endpoints(result["J_interval"])
    assert lower <= sum(costs) <= upper
    assert upper - lower <= F(k*5, 2**192)
    assert F(result["J_interval"]["float_lower"]) <= lower
    assert F(result["J_interval"]["float_upper"]) >= upper
    for entry, values in zip(result["depths"], depths2):
        for key, squared in zip(("depth_a", "depth_b"), values):
            lo, hi = _endpoints(entry[key])
            assert 0 < lo <= hi and lo**2 <= squared <= hi**2


def test_translation_sign_preserves_cost_but_rejects_negative_depths(tmp_path):
    path, mapping, _ = _scene(tmp_path)
    forward = replay_candidate(path, mapping, Q, T)
    reverse = replay_candidate(path, mapping, Q, [-x for x in T])
    assert forward["J_interval"] == reverse["J_interval"]
    assert reverse["status"] == "failed_positive_depth"
    assert not reverse["feasible_upper_bound_proved"]
    assert all(entry["status"] == "failed_positive_depth" for entry in reverse["depths"])
    assert all(_endpoints(entry["depth_a"])[1] < 0 for entry in reverse["depths"])


@pytest.mark.parametrize("scale", [2.**-1070, 2.**1000, -8.])
def test_quaternion_scale_and_positive_translation_scale_preserve_exact_point(tmp_path, scale):
    path, mapping, _ = _scene(tmp_path)
    base = replay_candidate(path, mapping, Q, T)
    scaled = replay_candidate(path, mapping, [scale*x for x in Q], [abs(scale)*x for x in T])
    assert base["J_interval"] == scaled["J_interval"]
    assert base["depths"] == scaled["depths"]


@pytest.mark.parametrize("q,r", [
    ([1., 0., 0., 0.], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ([0., 1., 0., 0.], [[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
    ([0., 0., 1., 0.], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
    ([0., 0., 0., 1.], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
])
def test_saved_rotation_proposals_handle_pi_branches(q, r):
    assert propose_quaternion(r) == q


def test_saved_rotation_proposal_recovers_mixed_rotation_and_rejects_reflection():
    q = list(map(F, Q))
    columns = [_rotate(q, [F(i == j) for i in range(3)]) for j in range(3)]
    rotation = [[float(columns[j][i]) for j in range(3)] for i in range(3)]
    actual = np.array(propose_quaternion(rotation))
    assert np.allclose(actual / np.linalg.norm(actual), np.array(Q) / np.linalg.norm(Q), atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        propose_quaternion([[1., 0, 0], [0, 1., 0], [0, 0, -1.]])


@pytest.mark.parametrize("b", [[1., 0, 0], [-1., 0, 0], [1., 2.**-40, 0]])
def test_parallel_and_tiny_parallax_rays_remain_unresolved(tmp_path, b):
    path, mapping, _ = _scene(tmp_path, axes=([1., 0, 0], b))
    result = replay_candidate(path, mapping, [1., 0, 0, 0], T)
    assert result["status"] == "NUMERICAL_UNCERTAIN"
    assert result["objective_upper_bound_proved"] and not result["feasible_upper_bound_proved"]
    assert all(entry["depth_a"] is None for entry in result["depths"])


def test_strict_depth_margin_accepts_lower_and_rejects_higher_threshold(tmp_path):
    path, mapping, _ = _scene(tmp_path, axes=([0., 1, 0], [1., 0, 0]))
    q, t = [1., 0, 0, 0], [3., -4., 0]
    # LS depths are exactly 4/5 and 3/5. Binary64 .6 lies strictly below 3/5.
    passed = replay_candidate(path, mapping, q, t, depth_margin=.6)
    failed = replay_candidate(path, mapping, q, t, depth_margin=1.)
    assert passed["status"] == "passed" and failed["status"] == "failed_positive_depth"


def test_depth_equal_to_margin_retries_384_and_stays_uncertain(tmp_path):
    # B is a common exact dyadic multiple of (3,4,0), accepted by the raw
    # unit-vector gate. The exact LS depths are 1 and 6/5. A non-dyadic
    # normalization leaves the first interval crossing the strict margin.
    path, mapping, _ = _scene(tmp_path, axes=([1., 0, 0],
                                             [.5999999999999979, .7999999999999972, 0]))
    result = replay_candidate(path, mapping, [1., 0, 0, 0], [-7., 24., 0], depth_margin=1.)
    assert result["status"] == "NUMERICAL_UNCERTAIN"
    assert result["precision_attempts"] == [192, 384]
    assert not result["positive_depth_proved"] and not result["feasible_upper_bound_proved"]
    for row in result["depths"]:
        lo, hi = _endpoints(row["depth_a"])
        assert row["sqrt_bits"] == 384 and lo < 1 < hi
    below = replay_candidate(path, mapping, [1., 0, 0, 0], [-7., 24., 0],
                             depth_margin=math.nextafter(1., 0.))
    assert below["status"] == "passed" and below["precision_attempts"] == [192]


@pytest.mark.parametrize(("z", "expected"), [
    (0., "NUMERICAL_UNCERTAIN"),
    (2.**-200, "passed"),
    (-2.**-200, "failed_positive_depth"),
])
def test_retry_precision_resolves_close_positive_and_negative_depths(tmp_path, z, expected):
    path, mapping, _ = _scene(tmp_path, axes=([1., 0, 0],
                                             [.5999999999999979, .7999999999999972, 0]))
    result = replay_candidate(path, mapping, [1., 0., 0., z], [-7., 24., 0], depth_margin=1.)
    assert result["status"] == expected
    assert result["precision_attempts"] == [192, 384]
    assert all(row["sqrt_bits"] == 384 for row in result["depths"])


def test_pose_metadata_records_the_binary64_values_actually_used(tmp_path):
    path, mapping, _ = _scene(tmp_path)
    q_bar, t_bar = [2**53+1, 2**53, 0, 0], [1, 2**53+1, 0]
    result = replay_candidate(path, mapping, q_bar, t_bar)
    assert result["pose_raw_binary64"]["q_bar"] == [float(value) for value in q_bar]
    assert result["pose_raw_binary64"]["t_bar"] == [float(value) for value in t_bar]


@pytest.mark.parametrize("value", [F(1, 2**1075), F(2**1024), F(-1, 2**1075), -F(2**1024)])
def test_outward_float_endpoints_handle_subnormal_and_overflow_values(value):
    lo = replay_module._directed_float(value, upward=False)
    hi = replay_module._directed_float(value, upward=True)
    assert lo is None or F(lo) <= value
    assert hi is None or F(hi) >= value
    assert lo is None or math.isfinite(lo)
    assert hi is None or math.isfinite(hi)


def test_second_raw_read_must_match_validated_bytes(tmp_path, monkeypatch):
    path, mapping, _ = _scene(tmp_path)
    read = replay_module._read_raw_scene

    def replace_after_validation(public, **kwargs):
        result = read(public, **kwargs)
        path.write_text(path.read_text().replace('"sigma_rad":', '"sigma_rad" :'))
        return result

    monkeypatch.setattr(replay_module, "_read_raw_scene", replace_after_validation)
    with pytest.raises(ValueError, match="Public input changed during"):
        replay_candidate(path, mapping, Q, T)


@pytest.mark.parametrize("kwargs", [
    {"q_bar": [0, 0, 0, 0]}, {"t_bar": [0, 0, 0]}, {"q_bar": [True, 0, 0, 0]},
    {"t_bar": [math.inf, 0, 0]}, {"v_floor": 0}, {"depth_margin": -1},
    {"sqrt_bits": 63}, {"retry_sqrt_bits": 128}, {"parallax_sine_floor": 1},
    {"mapping_ids": [[7, 1003]]*5}, {"expected_input_sha256": "changed"},
])
def test_candidate_replay_rejects_malformed_or_changed_inputs(tmp_path, kwargs):
    path, mapping, _ = _scene(tmp_path)
    options = dict(mapping_ids=mapping, q_bar=Q, t_bar=T)
    options.update(kwargs)
    with pytest.raises(ValueError):
        replay_candidate(path, **options)


def test_objective_zero_variance_uses_floor(tmp_path):
    path, mapping, _ = _scene(tmp_path, axes=([0., 1., 0], [0., 0, 1.]))
    result = replay_candidate(path, mapping, [1., 0, 0, 0], [1., 0, 0], v_floor=4.)
    # r²=1, both projected gradients zero, 10 terms of 1/4.
    assert _endpoints(result["J_interval"]) == (F(5, 2), F(5, 2))
    assert result["status"] == "failed_positive_depth"


def test_candidate_verifier_does_not_import_solver_or_floating_geometry():
    imports = [node.module for node in ast.walk(ast.parse(inspect.getsource(replay_module)))
               if isinstance(node, ast.ImportFrom) and node.module.startswith("dualstar")]
    assert imports == ["dualstar.evaluation.exact_bound_replay"]
