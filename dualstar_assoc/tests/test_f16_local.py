from __future__ import annotations

import ast
import inspect
import itertools
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from dualstar.baselines import f16_local as local
from dualstar.evaluation import f16_local_replay as replay
from dualstar.schema import TrackletBatch


Q = (1., 0., 0., 0.)
EPS = .01


def batch_from_rays(u, v, *, k=1):
    a, b = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if a.ndim == 2:
        a = np.tile(a, (k, 1, 1))
        b = np.tile(b, (k, 1, 1))
    epochs, n_a, _ = a.shape
    n_b = b.shape[1]
    return TrackletBatch(
        scene_id="artificial_f16_local", epochs=np.arange(epochs),
        times_a_s=np.zeros((epochs, n_a)), times_b_s=np.zeros((epochs, n_b)),
        tracklet_ids_a=7*np.arange(n_a)+11, tracklet_ids_b=13*np.arange(n_b)+1001,
        bearing_a=a, bearing_b=b, valid_a=np.ones((epochs, n_a), bool),
        valid_b=np.ones((epochs, n_b), bool), sigma_a_rad=np.full((epochs, n_a), EPS/3),
        sigma_b_rad=np.full((epochs, n_b), EPS/3), input_hash="artificial-only",
    )


def exhaustive_cardinality(edges, n_a, n_b):
    edges = set(edges)
    best = 0
    for assignment in itertools.product(range(-1, n_b), repeat=n_a):
        used = [j for j in assignment if j >= 0]
        if len(set(used)) == len(used) and all(j < 0 or (i, j) in edges for i, j in enumerate(assignment)):
            best = max(best, len(used))
    return best


def check_evidence(batch, bound, q, generators, *, epsilon=EPS, epsilon_b=None, fixed=False):
    for (epoch, i, j), edge in bound.evidence.items():
        k = list(batch.epochs).index(epoch)
        if edge.status == "excluded":
            assert edge.witness is None
            proof = edge.exclusion
            assert proof is not None
            assert all(x < 0 for x in proof.generator_dots)
            assert replay.verify_exclusion(batch.bearing_a[k, i], batch.bearing_b[k, j], q,
                                           generators, epsilon, proof.normal_a, epsilon_b_rad=epsilon_b)
        elif edge.status == "feasible":
            assert fixed
            assert edge.exclusion is None
            point = edge.witness
            assert point is not None
            assert all(margin > 0 for margin in point.squared_cosine_margin)
            assert replay.verify_witness(batch.bearing_a[k, i], batch.bearing_b[k, j], q,
                                         generators[0], epsilon, point.point_a)
        else:
            assert edge.status == "unknown"
            assert edge.witness is edge.exclusion is None


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("scale", [2.**-50, 1., 2.**50])
def test_fixed_pose_translation_sign_depth_and_scale(sign, scale):
    # X_A=(0,0,+/-2), C=(1,0,0), b=-C.
    batch = batch_from_rays([[0, 0, 2*sign]], [[-1, 0, 2*sign]])
    b = np.array([-scale, 0., 0.])
    bound = local.fixed_pose_bounds(batch, Q, b, epsilon_rad=EPS)
    assert bound.lower_cardinality == bound.upper_cardinality == 1
    assert bound.witnessed_id_pairs == ((11, 1001),)
    check_evidence(batch, bound, Q, (b,), fixed=True)
    reversed_bound = local.fixed_pose_bounds(batch, Q, -b, epsilon_rad=EPS)
    assert reversed_bound.lower_cardinality == reversed_bound.upper_cardinality == 0
    check_evidence(batch, reversed_bound, Q, (-b,), fixed=True)


@pytest.mark.parametrize("quaternion,rotation", [
    ((1, 0, 0, 1), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ((0, 1, 0, 0), [[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
    ((1, 1, 1, 1), [[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
])
def test_exact_quaternion_pose_preserves_original_oriented_bearing(quaternion, rotation):
    u, v = [[0, 0, 2]], np.array([[-1, 0, 2]]) @ np.array(rotation).T
    batch = batch_from_rays(u, v)
    b = [-1, 0, 0]
    for q in (quaternion, tuple(-3*x for x in quaternion)):
        bound = local.fixed_pose_bounds(batch, q, b, epsilon_rad=EPS)
        assert bound.lower_cardinality == bound.upper_cardinality == 1
        check_evidence(batch, bound, q, (b,), fixed=True)


@pytest.mark.parametrize("v,b,expected", [
    ([0, 0, 1], [-1, 0, 0], "feasible"),
    ([0, 0, -1], [0, 0, -1], "feasible"),
    ([0, 0, -1], [0, 0, 1], "unknown"),
    ([1e-12, 0, 1], [-1, 0, 0], "feasible"),
])
def test_parallel_and_antiparallel_do_not_drop_unproved_edges(v, b, expected):
    batch = batch_from_rays([[0, 0, 1]], [v])
    bound = local.fixed_pose_bounds(batch, Q, b, epsilon_rad=EPS)
    assert bound.evidence[0, 0, 0].status == expected
    assert bound.upper_cardinality == 1
    check_evidence(batch, bound, Q, (b,), fixed=True)


@pytest.mark.parametrize("offset,accepted", [(.009, True), (.011, False)])
def test_independent_witness_replay_checks_each_original_angle(offset, accepted):
    point = (np.tan(offset), 0., 1.)
    assert replay.verify_witness([0, 0, 1], point, Q, [1, 0, 0], EPS, point) is False
    second_ray = [point[0]+1, 0, 1]
    assert replay.verify_witness([0, 0, 1], second_ray, Q, [1, 0, 0], EPS, point) == accepted


@pytest.mark.parametrize("point", [[0, 0, 0], [1, 0, 0], [0, 0, -1], [np.nan, 0, 1]])
def test_zero_camera_centres_backward_or_nonfinite_points_are_not_witnesses(point):
    assert not replay.verify_witness([0, 0, 1], [-1, 0, 1], Q, [-1, 0, 0], EPS, point)


def test_unknown_is_preserved_when_point_optimizer_fails(monkeypatch):
    batch = batch_from_rays([[0, 0, 1]], [[0, 0, 1]])
    monkeypatch.setattr(local, "_find_point", lambda *args: None)
    bound = local.fixed_pose_bounds(batch, Q, [-1, 0, 0], epsilon_rad=EPS)
    assert bound.lower_cardinality == 0
    assert bound.upper_cardinality == 1
    assert bound.evidence[0, 0, 0].status == "unknown"


def test_triangle_wedge_crosses_interior_with_no_feasible_vertex():
    batch = batch_from_rays([[0, 0, 2]], [[-1, 0, 2]])
    vertices = [[-1, -1, 0], [-1, 1, 0], [0, 0, 1]]
    q = Q
    # The midpoint of the first edge, not a vertex, is the true baseline.
    for vertex in vertices:
        fixed = local.fixed_pose_bounds(batch, q, vertex, epsilon_rad=EPS)
        assert fixed.upper_cardinality == 0
    bound = local.triangle_upper_bound(batch, q, vertices, epsilon_rad=EPS)
    assert bound.upper_cardinality == 1
    assert bound.possible_edges == ((0, 0),)
    assert bound.lower_cardinality is None


def test_random_constructed_feasible_points_are_never_removed_from_cell_upper_graph():
    rng = np.random.default_rng(20261118)
    for _ in range(96):
        point = rng.normal(size=3)
        point[2] += 2.5
        baseline = rng.normal(size=3)
        while np.linalg.norm(baseline) < .25:
            baseline = rng.normal(size=3)
        other = point + baseline
        assert np.linalg.norm(other) > .25

        def noisy_ray(direction):
            direction = direction / np.linalg.norm(direction)
            tangent = rng.normal(size=3)
            tangent -= tangent @ direction * direction
            tangent /= np.linalg.norm(tangent)
            theta = rng.uniform(0, EPS*.9)
            return np.cos(theta)*direction + np.sin(theta)*tangent

        u, v = noisy_ray(point), noisy_ray(other)
        batch = batch_from_rays([u], [v])
        # The exact feasible translation is a corner of each generated cell.
        tangent_a = rng.normal(size=3)
        tangent_a -= tangent_a @ (baseline/np.linalg.norm(baseline)) * (baseline/np.linalg.norm(baseline))
        tangent_a /= np.linalg.norm(tangent_a)
        tangent_b = np.cross(baseline, tangent_a)
        vertices = (baseline,
                    baseline + .2*np.linalg.norm(baseline)*tangent_a,
                    baseline + .2*np.linalg.norm(baseline)*tangent_b)
        bound = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS)
        assert bound.upper_cardinality == 1
        assert bound.possible_edges == ((0, 0),)
        check_evidence(batch, bound, Q, vertices)


def test_two_supports_can_jointly_exclude_triangle():
    batch = batch_from_rays([[0, 0, 2]], [[-1, 0, 2]])
    vertices = [[1, -1, 0], [1, 1, 0], [0, 0, 1]]
    bound = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS)
    assert bound.upper_cardinality == 0
    check_evidence(batch, bound, Q, vertices)
    # Neither proposed wedge normal excludes the two opposite-y vertices.
    cones = local._cone_pair(batch.bearing_a[0, 0], batch.bearing_b[0, 0], local._rotation(Q),
                             *local._angles(EPS))
    generators = tuple(local._vector(vertex) for vertex in vertices)
    for normal in local._support_normals(cones):
        assert not all(local._dot(normal, g) < 0 for g in generators)


@pytest.mark.parametrize("epsilon_b", [.01, .1, 1.4])
def test_wider_b_angle_never_excludes_a_constructed_feasible_edge(epsilon_b):
    batch = batch_from_rays([[0, 0, 2]], [[-1, 0, 2]])
    vertices = [[-1, -1, 0], [-1, 1, 0], [0, 0, 1]]
    bound = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS, epsilon_b_rad=epsilon_b)
    assert bound.upper_cardinality == 1
    check_evidence(batch, bound, Q, vertices, epsilon_b=epsilon_b)


def test_narrower_b_angle_cannot_discard_an_original_feasible_cell():
    u, v = [0, 0, 1], [-.15, 0, 1]
    batch = batch_from_rays([u], [v])
    vertices = [[1, -.001, -.001], [1, .001, -.001], [1, 0, .002]]
    epsilon = .1
    # The valid baseline is the mean of all three generators.
    assert replay.verify_witness(u, v, Q, [1, 0, 0], epsilon, [-9, 0, 100])
    assert local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=epsilon).upper_cardinality == 1
    normal = [-1, 0, -.12]
    assert replay.verify_exclusion(u, v, Q, vertices, .01, normal)
    assert not replay.verify_exclusion(u, v, Q, vertices, epsilon, normal, epsilon_b_rad=.01)
    with pytest.raises(ValueError, match="at least the original threshold"):
        local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=epsilon, epsilon_b_rad=.01)


@pytest.mark.parametrize("epsilon_b", [np.pi/2, 2., 4.])
def test_b_relaxation_at_or_above_right_angle_keeps_all_edges_unknown(epsilon_b):
    u, v = [0, 0, 2], [-1, 0, 2]
    batch = batch_from_rays([u]*2, [v]*3, k=2)
    vertices = [[1, -1, 0], [1, 1, 0], [0, 0, 1]]
    tight = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS)
    assert tight.upper_cardinality == 0
    wide = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS, epsilon_b_rad=epsilon_b)
    assert wide.upper_cardinality == 2
    assert len(wide.possible_edges) == 6
    assert len(wide.evidence) == 12
    assert all(edge.status == "unknown" for edge in wide.evidence.values())
    check_evidence(batch, wide, Q, vertices, epsilon_b=epsilon_b)
    proof = tight.evidence[0, 0, 0].exclusion
    assert not replay.verify_exclusion(u, v, Q, vertices, EPS, proof.normal_a, epsilon_b_rad=epsilon_b)


@pytest.mark.parametrize("first_epoch", [False, True])
@pytest.mark.parametrize("n", range(1, 6))
def test_small_graph_partial_matching_cardinality_and_all_epoch_intersection(n, first_epoch):
    rng = np.random.default_rng(888+n)
    x = rng.uniform(-2, 2, (2, n, 3))
    x[:, :, 2] += 4
    b = [-1, 0, 0]
    permutation = np.roll(np.arange(n), 1)
    v = np.empty_like(x)
    v[:, permutation] = x + b
    batch = batch_from_rays(x, v)
    batch = replace(batch, epochs=np.array([7, 19]))
    fixed = local.fixed_pose_bounds(batch, Q, b, epsilon_rad=EPS, first_epoch=first_epoch)
    assert fixed.lower_cardinality == fixed.upper_cardinality == n
    check_evidence(batch, fixed, Q, (b,), fixed=True)
    assert fixed.lower_cardinality == exhaustive_cardinality(fixed.witnessed_edges, n, n)
    assert fixed.upper_cardinality == exhaustive_cardinality(fixed.possible_edges, n, n)
    vertices = [[-1, -.1, -.1], [-1, .1, -.1], [-1, 0, .1]]
    cell = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS, first_epoch=first_epoch)
    assert cell.upper_cardinality == n
    check_evidence(batch, cell, Q, vertices)
    assert cell.upper_cardinality == exhaustive_cardinality(cell.possible_edges, n, n)
    # A changed later epoch can remove edges only in the all-epoch mode.
    wrong = replace(batch, bearing_b=np.stack([v[0], -v[1]]))
    first = local.triangle_upper_bound(wrong, Q, vertices, epsilon_rad=EPS, first_epoch=True)
    all_epochs = local.triangle_upper_bound(wrong, Q, vertices, epsilon_rad=EPS)
    assert set(all_epochs.possible_edges) <= set(first.possible_edges)
    assert all_epochs.upper_cardinality <= first.upper_cardinality


def test_rectangular_partial_matching_and_shared_vertices_do_not_overcount():
    batch = batch_from_rays([[0, 0, 2]]*3, [[-1, 0, 2]]*2)
    fixed = local.fixed_pose_bounds(batch, Q, [-1, 0, 0], epsilon_rad=EPS)
    assert len(fixed.witnessed_edges) == 6
    assert fixed.lower_cardinality == fixed.upper_cardinality == 2
    assert fixed.lower_cardinality == exhaustive_cardinality(fixed.witnessed_edges, 3, 2)


@pytest.mark.parametrize("epsilon", [0., -.1, np.pi/2, np.nan, np.inf])
def test_reject_invalid_angular_contract(epsilon):
    batch = batch_from_rays([[0, 0, 2]], [[-1, 0, 2]])
    with pytest.raises(ValueError):
        local.fixed_pose_bounds(batch, Q, [-1, 0, 0], epsilon_rad=epsilon)


@pytest.mark.parametrize("vertices", [[], [[1, 0, 0]]*3, np.eye(3)*np.nan, [[0, 0, 0]]*3])
def test_reject_bad_spherical_triangles(vertices):
    batch = batch_from_rays([[0, 0, 2]], [[-1, 0, 2]])
    with pytest.raises((ValueError, OverflowError)):
        local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS)


def test_exclusion_replay_rejects_reversed_and_unproved_normals():
    batch = batch_from_rays([[0, 0, 2]], [[-1, 0, 2]])
    vertices = [[1, -1, 0], [1, 1, 0], [0, 0, 1]]
    result = local.triangle_upper_bound(batch, Q, vertices, epsilon_rad=EPS)
    normal = result.evidence[0, 0, 0].exclusion.normal_a
    assert not replay.verify_exclusion([0, 0, 2], [-1, 0, 2], Q, vertices, EPS, [-x for x in normal])
    assert not replay.verify_exclusion([0, 0, 2], [-1, 0, 2], Q, vertices, EPS, [0, 0, 0])
    assert not replay.verify_exclusion([0, 0, 2], [-1, 0, 2], Q, [[-1, 0, 0]], EPS, normal)

    # The normal supports both cones, but a generator with zero dot product
    # touches the separating plane and prevents a strict cell exclusion.
    touching_normal = [-1, 0, -.25]
    assert replay.verify_exclusion([0, 0, 2], [-1, 0, 2], Q, vertices, EPS, touching_normal)
    touching = [*vertices[:2], [1, 0, -4]]
    assert not replay.verify_exclusion([0, 0, 2], [-1, 0, 2], Q, touching, EPS, touching_normal)


def test_replay_imports_are_independent_of_solver_and_float_geometry():
    tree = ast.parse(inspect.getsource(replay))
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert modules <= {"__future__", "fractions", "math", "numbers"}
    assert not any(isinstance(node, ast.Import) for node in ast.walk(tree))
