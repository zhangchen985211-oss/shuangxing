"""Conservative contact and degeneracy controls for the existing local F16 bound."""

from fractions import Fraction as F
from math import pi

import numpy as np
import pytest

from audit_f16_wedge_boundary_20261121 import EPS_A, Q, U, V, negative_face_certificate, narrow_cell
from dualstar.baselines import f16_local as local
from dualstar.evaluation.f16_local_replay import verify_exclusion
from dualstar.schema import TrackletBatch
from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects


def make_batch(v):
    return TrackletBatch(scene_id="artificial_f16_wedge_guards", epochs=np.array([0]),
                         times_a_s=np.zeros((1, 1)), times_b_s=np.zeros((1, 1)),
                         tracklet_ids_a=np.array([10]), tracklet_ids_b=np.array([20]),
                         bearing_a=np.array([[U]], dtype=float), bearing_b=np.array([[v]], dtype=float),
                         valid_a=np.ones((1, 1), dtype=bool), valid_b=np.ones((1, 1), dtype=bool),
                         sigma_a_rad=np.full((1, 1), EPS_A), sigma_b_rad=np.full((1, 1), EPS_A),
                         input_hash="artificial-only")


@pytest.mark.parametrize("eps_b", [.01, .03])
def test_exact_contact_with_both_proposed_supports_is_not_exclusion(eps_b):
    cones = local._cone_pair(U, V, local._rotation(Q), *local._angles(EPS_A, eps_b))
    a, b = local._support_normals(cones)
    contact = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    off_contact = ((1, 0, 0), (1, F(1, 128), 1))
    for normal in (a, b):
        assert sum(x*y for x, y in zip(normal, contact, strict=True)) == 0
        assert verify_exclusion(U, V, Q, off_contact, EPS_A, normal, epsilon_b_rad=eps_b)
        assert not verify_exclusion(U, V, Q, (*off_contact, contact), EPS_A, normal, epsilon_b_rad=eps_b)
    # This is exact contact with the certified proposal halfspaces, not a
    # claim that the generator lies on the transcendental paper boundary.
    bound = local.triangle_upper_bound(make_batch(V), Q, (*off_contact, contact),
                                       epsilon_rad=EPS_A, epsilon_b_rad=eps_b)
    assert not wedge_triangle_intersects((a, b), (*off_contact, (1, 0, -1)))
    assert wedge_triangle_intersects((a, b), (*off_contact, contact))
    assert bound.upper_cardinality == 1
    assert bound.evidence[0, 0, 0].status == "unknown"


@pytest.mark.parametrize("v,eps_b", [((0, 0, 1), .01), ((2**-45, 0, 1), .01),
                                     ((2**-45, 0, -1), .01), ((.001, 0, 1), .03), (V, pi/2)])
def test_degenerate_or_unsupported_wedge_falls_back_to_unknown(v, eps_b):
    bound = local.triangle_upper_bound(make_batch(v), Q, narrow_cell(F(1, 4)),
                                       epsilon_rad=EPS_A, epsilon_b_rad=eps_b)
    assert bound.upper_cardinality == 1
    edge = bound.evidence[0, 0, 0]
    assert edge.status == "unknown" and edge.exclusion is None


@pytest.mark.parametrize("eps_b,y", [(.01, F(30014512, 10**9)), (.03, F(634561535, 10**10))])
def test_analytic_strict_exclusion_rejects_inside_or_mismatched_geometry(eps_b, y):
    assert negative_face_certificate(eps_b, narrow_cell(y)) > 0
    assert negative_face_certificate(eps_b, narrow_cell(F(1, 100))) is None
    assert negative_face_certificate(eps_b, ((1, y, 0),)) is None


def test_exact_wedge_triangle_vertex_enumeration_includes_all_contacts():
    triangle = ((1, -1, 0), (1, 1, 0), (1, 0, 1))
    left, right = (-F(1, 4), 1, 0), (-F(1, 4), -1, 0)
    assert wedge_triangle_intersects((left,), triangle)
    assert wedge_triangle_intersects((right,), triangle)
    assert not wedge_triangle_intersects((left, right), triangle)
    assert wedge_triangle_intersects(((0, 1, 0), (0, -1, 0)), triangle)
    assert wedge_triangle_intersects((), triangle)


def test_fixed_seed_separator_matches_independent_exact_intersection_oracle():
    rng = np.random.default_rng(20261121)
    counts = {"intersects": 0, "disjoint": 0}
    checked = 0
    for _ in range(1200):
        u = rng.integers(-5, 6, size=3)
        v = rng.integers(-5, 6, size=3)
        if not np.any(u) or not np.any(v) or np.linalg.norm(np.cross(u, v)) < 1:
            continue
        eps_a = float(rng.choice([.01, .04, .1, .2]))
        eps_b = eps_a + float(rng.choice([0., .01, .05, .2]))
        if eps_b >= pi/2:
            continue
        cones = local._cone_pair(u, v, local._rotation(Q), *local._angles(eps_a, eps_b))
        normals = local._support_normals(cones)
        if len(normals) != 2:
            continue
        generators = None
        for _attempt in range(30):
            candidate = tuple(tuple(map(int, rng.integers(-8, 9, size=3))) for _ in range(3))
            if any(not any(row) for row in candidate):
                continue
            a, b, c = candidate
            det = (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]))
            if det:
                generators = candidate
                break
        if generators is None:
            continue
        intersects = wedge_triangle_intersects(normals, generators)
        certificate = local._separator(cones, tuple(tuple(F(x) for x in g) for g in generators))
        assert (certificate is None) is intersects
        if certificate:
            assert all(dot < 0 for dot in certificate.generator_dots)
            assert verify_exclusion(u, v, Q, generators, eps_a, certificate.normal_a, epsilon_b_rad=eps_b)
        counts["intersects" if intersects else "disjoint"] += 1
        checked += 1
    assert checked >= 800
    assert min(counts.values()) >= 100
    print(f"F16 certified rational halfspaces: checked={checked}, intersects={counts['intersects']}, "
          f"disjoint_and_replayed={counts['disjoint']}")
