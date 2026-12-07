"""Artificial geometry tests; these tests never read dataset truth."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import (
    decompose_essential,
    essential_from_pose,
    essential_from_quaternion,
    quaternion_from_rotation,
    rotation_from_quaternion,
    skew,
    tangent_basis,
    unit_vector,
)
from dualstar.geometry.objective import (
    epipolar_residuals,
    evaluate_objective,
    observations_for_mapping,
    whitened_residuals,
)
from dualstar.geometry.refinement import (
    _as_cv_essential_roots,
    _five_point_matrix,
    _parameter_pose,
    _sha_seed,
    check_positive_depth,
    design_matrix,
    fit_mapping,
    local_residual_jacobian,
    pose_seeds,
    refine_pose,
    virtual_camera_for_bearings,
)
from dualstar.schema import TrackletBatch


def make_synthetic_batch(n=5, k=2, *, view="forward", permutation=None, seed=43):
    """Disjoint, nonmatching ID namespaces and independently moved 3D points."""
    rng = np.random.default_rng(seed)
    R = Rotation.from_rotvec([0.15, -0.21, 0.08]).as_matrix()
    t = unit_vector([0.7, -0.3, 0.3])
    if permutation is None:
        permutation = tuple(rng.permutation(n))
    permutation = tuple(int(i) for i in permutation)
    points = rng.uniform(-2., 2., size=(k, n, 3))
    points[:, :, 2] = rng.uniform(3., 8., size=(k, n))
    a = unit_vector(points)
    b_ordered = unit_vector(points @ R.T + t)
    if view == "negative_z":
        qa = Rotation.from_rotvec([3.05, 0.05, 0.1]).as_matrix()
        qb = Rotation.from_rotvec([2.97, -0.1, 0.1]).as_matrix()
    elif view == "near_zero_z":
        qa = Rotation.from_rotvec([0.0, np.pi/2, 0.0]).as_matrix()
        qb = Rotation.from_rotvec([np.pi/2, 0., 0.]).as_matrix()
    else:
        qa, qb = np.eye(3), np.eye(3)
    a = a @ qa.T
    b_ordered = b_ordered @ qb.T
    R = qb @ R @ qa.T
    t = qb @ t
    b = np.empty_like(b_ordered)
    b[:, permutation, :] = b_ordered
    times = np.broadcast_to(np.arange(k, dtype=float)[:, None], (k, n)).copy()
    batch = TrackletBatch(
        scene_id="artificial", epochs=np.arange(k),
        times_a_s=times, times_b_s=times.copy(),
        tracklet_ids_a=np.arange(n) * 7 + 3,
        tracklet_ids_b=np.arange(n) * 11 + 1001,
        bearing_a=a, bearing_b=b,
        valid_a=np.ones((k, n), dtype=bool), valid_b=np.ones((k, n), dtype=bool),
        sigma_a_rad=np.full((k, n), 1e-3), sigma_b_rad=np.full((k, n), 1e-3),
        input_hash="artificial-public-input-hash",
    )
    return batch, R, t, permutation


def test_essential_uses_xb_equals_R_xa_plus_t_and_fixed_scale():
    batch, R, t, mapping = make_synthetic_batch()
    E = essential_from_pose(R, t * 12)
    np.testing.assert_allclose(E, skew(t) @ R, atol=1e-14)
    np.testing.assert_allclose(np.linalg.svd(E, compute_uv=False), [1, 1, 0], atol=1e-14)
    assert np.linalg.norm(E) == pytest.approx(np.sqrt(2), abs=1e-14)
    observations = observations_for_mapping(batch, mapping)
    np.testing.assert_allclose(epipolar_residuals(E, observations), 0, atol=1e-14)


def test_quaternion_is_wxyz_unit_and_sign_invariant():
    q = unit_vector([1, 2, 3])
    q = np.r_[0.6, q * 0.8]
    R = rotation_from_quaternion(q)
    np.testing.assert_allclose(rotation_from_quaternion(-3 * q), R, atol=1e-14)
    np.testing.assert_allclose(quaternion_from_rotation(R), q, atol=1e-14)
    np.testing.assert_allclose(essential_from_quaternion(-3*q, [0, 0, 4]), skew([0, 0, 1]) @ R, atol=1e-14)
    with pytest.raises(ValueError):
        rotation_from_quaternion(np.zeros(4))


@pytest.mark.parametrize("bearing", [[0., 0., -1.], [1., 0., 0.], [1., 1., 1.], [0., -1., 0.]])
def test_tangent_basis_deterministic_and_oriented(bearing):
    u = unit_vector(bearing)
    T = tangent_basis(u)
    np.testing.assert_array_equal(tangent_basis(u), T)
    np.testing.assert_allclose(T.T @ T, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(T.T @ u, 0., atol=1e-14)
    np.testing.assert_allclose(np.cross(T[:, 0], T[:, 1]), u, atol=1e-14)
    axis = np.eye(3)[np.argmin(np.abs(u))]
    np.testing.assert_allclose(T[:, 0], unit_vector(axis - u*(axis @ u)), atol=1e-14)


def test_design_matrix_column_major_matches_all_epoch_residuals():
    batch, _, _, mapping = make_synthetic_batch(k=3)
    observations = observations_for_mapping(batch, mapping)
    E = np.arange(9, dtype=float).reshape(3, 3) - 1.5
    A = design_matrix(observations)
    np.testing.assert_allclose(A @ E.ravel(order="F"), epipolar_residuals(E, observations), atol=1e-14)
    np.testing.assert_allclose(A[0], np.kron(observations.bearing_a[0], observations.bearing_b[0]), atol=1e-14)
    assert not np.allclose(A @ E.ravel(order="C"), epipolar_residuals(E, observations))


def test_objective_exact_pose_and_independent_variance_formula():
    batch, R, t, mapping = make_synthetic_batch(k=3)
    observations = observations_for_mapping(batch, mapping)
    exact = evaluate_objective(essential_from_pose(R, t), observations)
    assert exact.J < 1e-20
    perturbed = essential_from_pose(Rotation.from_rotvec([0.02, -0.01, 0.03]).as_matrix() @ R, t)
    value = evaluate_objective(perturbed, observations)
    expected = []
    for a, b, sa, sb in zip(observations.bearing_a, observations.bearing_b, observations.sigma_a_rad, observations.sigma_b_rad):
        residual = b @ perturbed @ a
        ga = tangent_basis(a).T @ perturbed.T @ b
        gb = tangent_basis(b).T @ perturbed @ a
        variance = sa*sa*(ga @ ga) + sb*sb*(gb @ gb)
        expected.append(residual*residual/max(variance, 1e-24))
    assert value.J == pytest.approx(sum(expected), rel=1e-12)
    assert value.q == pytest.approx(value.J/(batch.k * batch.n_a - 5))
    assert evaluate_objective(-perturbed, observations).J == pytest.approx(value.J)


def test_objective_rejects_heterogeneous_sigma_and_uses_floor():
    batch, R, t, mapping = make_synthetic_batch()
    noise = batch.sigma_b_rad.copy()
    noise[-1, -1] *= 2
    with pytest.raises(ValueError, match="SIGMA_POLICY_MISMATCH"):
        observations_for_mapping(replace(batch, sigma_b_rad=noise), mapping)
    observations = observations_for_mapping(batch, mapping)
    E = essential_from_pose(R, t)
    value = evaluate_objective(E, observations, v_floor=100.)
    np.testing.assert_allclose(value.whitened, value.residuals / 10, atol=1e-15)


@pytest.mark.parametrize("view", ["forward", "negative_z", "near_zero_z"])
def test_positive_depth_sign_and_four_essential_branches(view):
    batch, R, t, mapping = make_synthetic_batch(view=view)
    observations = observations_for_mapping(batch, mapping)
    E = essential_from_pose(R, t)
    branches = decompose_essential(E)
    assert len(branches) == 4
    positives = [check_positive_depth(r, tt, observations)[0] for r, tt in branches]
    assert sum(positives) == 1
    assert check_positive_depth(R, t, observations)[0]
    assert not check_positive_depth(R, -t, observations)[0]
    for r, tt in branches:
        candidate_E = essential_from_pose(r, tt)
        assert min(np.linalg.norm(candidate_E-E), np.linalg.norm(candidate_E+E)) < 1e-12


@pytest.mark.parametrize("view", ["negative_z", "near_zero_z"])
def test_five_point_virtual_camera_preserves_oriented_rays(view):
    pytest.importorskip("cv2")
    batch, R, t, mapping = make_synthetic_batch(view=view)
    observations = observations_for_mapping(batch, mapping)
    a, b = observations.bearing_a[:5], observations.bearing_b[:5]
    if view == "negative_z":
        assert np.all(a[:, 2] < 0) and np.all(b[:, 2] < 0)
    roots, diagnostics = _five_point_matrix(a, b, seed=20261117)
    assert roots and diagnostics["status"] == "ok"
    for label, rays in (("Q_A", a), ("Q_B", b)):
        Q = np.asarray(diagnostics[label])
        np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-14)
        assert np.linalg.det(Q) == pytest.approx(1.)
        assert np.min((rays @ Q.T)[:, 2]) > 1e-7
    E = essential_from_pose(R, t)
    # An exact nondegenerate five-tuple contains the generating essential root.
    assert min(min(np.linalg.norm(root-E), np.linalg.norm(root+E)) for root in roots) < 1e-6
    feasible = []
    for root in roots:
        for r, tt in decompose_essential(root):
            if check_positive_depth(r, tt, observations)[0]:
                feasible.append((r, tt))
    assert feasible


def test_no_safe_hemisphere_skips_seed_and_multiple_roots_are_all_parsed():
    assert virtual_camera_for_bearings(np.array([[1., 0., 0.], [-1., 0., 0.]])) is None
    first, second = np.eye(3), 2*np.eye(3)
    roots = _as_cv_essential_roots(np.vstack([first, second]))
    assert len(roots) == 2
    np.testing.assert_array_equal(roots[1], second)
    assert len(_as_cv_essential_roots(np.hstack([first, second]))) == 2
    assert _as_cv_essential_roots(None) == []


def test_seed_table_stable_for_hash_mapping_and_global_seed():
    batch, _, _, mapping = make_synthetic_batch()
    observations = observations_for_mapping(batch, mapping)
    first, diag_a = pose_seeds(observations, input_hash=batch.input_hash, five_point_subsets=2)
    second, diag_b = pose_seeds(observations, input_hash=batch.input_hash, five_point_subsets=2)
    assert diag_a == diag_b
    assert len(first) == len(second)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    assert _sha_seed("a", mapping, 7, "shared_mapping_fit_v1", "subsets") != _sha_seed("b", mapping, 7, "shared_mapping_fit_v1", "subsets")
    # Both translation signs must survive deduplication for each rotation.
    linear = [entry for entry in first if entry[2] == "linear"]
    assert len(linear) == 4


@pytest.mark.parametrize("delta", [np.zeros(5), np.array([0.21, -0.31, 0.25, 0.17, -0.11])])
@pytest.mark.parametrize("v_floor", [1e-24, 1e4])
def test_analytic_jacobian_against_centered_finite_differences(delta, v_floor):
    batch, R, t, mapping = make_synthetic_batch(view="near_zero_z")
    observations = observations_for_mapping(batch, mapping)
    z, jacobian = local_residual_jacobian(observations, R, t, delta, v_floor=v_floor)
    basis = tangent_basis(t)
    numerical = np.empty_like(jacobian)
    for column in range(5):
        plus, minus = delta.copy(), delta.copy()
        plus[column] += 1e-6
        minus[column] -= 1e-6
        rp, tp = _parameter_pose(R, t, plus, basis)
        rm, tm = _parameter_pose(R, t, minus, basis)
        numerical[:, column] = (whitened_residuals(essential_from_pose(rp, tp), observations, v_floor=v_floor) - whitened_residuals(essential_from_pose(rm, tm), observations, v_floor=v_floor)) / 2e-6
    np.testing.assert_allclose(jacobian, numerical, atol=3e-6, rtol=2e-6)


def test_mapping_fit_uses_all_epochs_and_returns_feasible_pose():
    batch, R, t, mapping = make_synthetic_batch(view="negative_z")
    observations = observations_for_mapping(batch, mapping)
    feasible, _, diagnostics = fit_mapping(observations, input_hash=batch.input_hash, five_point_subsets=1, max_nfev=80)
    assert feasible is not None and feasible.feasible
    assert feasible.objective.J < 1e-15
    assert diagnostics["completed"]
    assert diagnostics["nfev_total"] > 0
    assert diagnostics["fits"] == len(diagnostics["fit_attempts"])
    assert len(feasible.objective.whitened) == batch.k * batch.n_a
    assert np.linalg.det(feasible.rotation) == pytest.approx(1.)
    assert np.linalg.norm(feasible.translation) == pytest.approx(1.)


def test_timeout_keeps_best_feasible_local_evaluation(monkeypatch):
    import dualstar.geometry.refinement as refinement
    batch, R, t, mapping = make_synthetic_batch()
    observations = observations_for_mapping(batch, mapping)
    offset = np.array([0.01, -0.02, 0.03])
    R_start = Rotation.from_rotvec(offset).as_matrix() @ R

    def interrupted(fun, initial, **kwargs):
        fun(initial)
        fun(np.r_[-offset, 0., 0.])
        raise TimeoutError("deadline reached in artificial optimizer")

    monkeypatch.setattr(refinement, "least_squares", interrupted)
    result = refine_pose(observations, R_start, t)
    assert result.feasible and not result.success
    assert result.objective.J < 1e-18
    assert result.nfev == 2
    assert result.diagnostics["stopped_by_deadline"]


def test_zero_parallax_reports_unstable_depth_without_infinite_json_values():
    batch, _, _, mapping = make_synthetic_batch(permutation=range(5))
    batch = replace(batch, bearing_b=batch.bearing_a.copy())
    observations = observations_for_mapping(batch, range(5))
    feasible, _, _, diagnostics = check_positive_depth(np.eye(3), np.array([1., 0., 0.]), observations)
    assert not feasible
    assert diagnostics["depth_ill_conditioned"]
    assert diagnostics["depth_condition_max"] is None
    assert diagnostics["depth_rank_min"] == 1
