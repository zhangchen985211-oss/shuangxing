"""Gate B.1, with truth kept in the synthetic fixture/verifier, not the solver."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations, product
import json
import math
from time import sleep

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.baselines import v4_partial_unknown as pilot
from dualstar.baselines.v4_partial_fixed import OriginalRay
from dualstar.geometry.essential import (
    essential_from_pose, quaternion_from_rotation, rotation_from_quaternion, tangent_basis, unit_vector,
)
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, objective_v2
from dualstar.io.v4_reader import ExposurePair

EXPOSURES = (ExposurePair(44., 12, 9, 44., 44.), ExposurePair(76., 34, 30, 76., 76.))
R = Rotation.from_rotvec([.07, -.11, .15]).as_matrix()
T = unit_vector([.95, -.14, .22])
P = np.array([[[-1.3, -.9, 4.2], [.7, -.4, 8.2], [.5, 1.3, 5.1]],
              [[-.6, -.5, 6.4], [1.7, .15, 4.1], [-.8, 1.8, 7.4]]])
IDS_A, IDS_B = (17, 10, 5), (37, 22, 35)
COV = 2e-8 * np.array([[2., .3], [.3, 1.]])


def track(points, side):
    return tuple(OriginalRay(getattr(p, f"frame_{side}"), getattr(p, f"time_{side}_s"), tuple(b),
                             tuple(map(tuple, COV * (k + 1))))
                 for k, (p, b) in enumerate(zip(EXPOSURES, unit_vector(points), strict=True)))


def _points_to_tracks(points, ids, side):
    return {i: track(points[:, j], side) for j, i in enumerate(ids)}


def positive_case(*, reverse=False, duplicate=False):
    noise = 1e-6 * np.array([[[.7, .2, -.1], [1, .7, .3], [-.6, -.2, .4]],
                              [[-.1, .4, -.8], [.1, -.6, .6], [-.4, .05, .5]]])
    bp = P @ R.T + T + noise
    a = _points_to_tracks(P, IDS_A, "a")
    b = _points_to_tracks(bp, IDS_B, "b")
    a[90] = track([[3., -.8, 4.], [2.2, .9, 4.]], "a")
    b[6] = track([[-2., -.2, 4.], [-1.1, -1.5, 4.]], "b")
    b[80] = track([[.7, -2.3, 4.], [-.7, .2, 3.2]], "b")
    if duplicate:
        b[80] = b[IDS_B[0]]
    edges = tuple(sorted(zip(IDS_A, IDS_B)))
    if reverse:
        def change_side(rows, side):
            return tuple(replace(row, frame=getattr(p, f"frame_{side}"), time_s=getattr(p, f"time_{side}_s"))
                         for p, row in zip(EXPOSURES, rows))
        a, b = ({i: change_side(rows, "a") for i, rows in b.items()},
                {i: change_side(rows, "b") for i, rows in a.items()})
        return a, b, tuple(sorted((j, i) for i, j in edges)), R.T, -R.T @ T
    return a, b, edges, R, T


def competing_pose_case():
    R2 = Rotation.from_rotvec([-.13, -.06, -.16]).as_matrix()
    t2 = unit_vector([-.76, .49, .33])
    a = _points_to_tracks(P, IDS_A, "a")
    b = _points_to_tracks(P @ R.T + T, IDS_B, "b")
    b.update(_points_to_tracks(1.5 * P @ R2.T + t2, (21, 39, 24), "b"))
    return a, b


def extension_case():
    a, b, expected, _, _ = positive_case()
    p = np.array([[.1, 1.1, 9.], [-1.7, -1.5, 3.7]])
    a[71] = track(p, "a")
    b[57] = track(p @ R.T + T + 3e-4 * np.array([[.2, -.4, .7], [-.3, .6, -.2]]), "b")
    return a, b, (*expected, (71, 57))


def _original_pairs(a, b, edges):
    def stack(tracks, ids):
        rows = [tracks[i][k] for k in range(2) for i in ids]
        bearings = [r.bearing for r in rows]
        return CovariantRays(bearings, tangent_basis(bearings), [r.covariance for r in rows])
    ai, bi = zip(*edges)
    return CovariantPairs(stack(a, ai), stack(b, bi), tuple(range(len(edges))))


def _least_squares_depth(R, t, observations):
    depths = []
    for a, b in zip(observations.bearing_a, observations.bearing_b):
        solution, _, rank, _ = np.linalg.lstsq(np.column_stack((R @ a, -b)), -t, rcond=None)
        if rank < 2:
            return False
        depths.extend(solution)
    return all(z > 1e-9 for z in depths)


def _finite_difference(R, t, obs):
    h = 1e-6

    def residual(delta):
        E = essential_from_pose(Rotation.from_rotvec(delta[:3]).as_matrix() @ R, t + tangent_basis(t) @ delta[3:])
        return np.sum(obs.bearing_b * (obs.bearing_a @ E.T), axis=1)

    return np.column_stack([(residual(d) - residual(-d)) / (2 * h) for d in h * np.eye(5)])


def _oracle_at_pose(a, b, R, t):
    # No Gate A graph builder or assignment solver in this verifier.
    edges = {}
    E = essential_from_pose(R, t)
    R = rotation_from_quaternion(quaternion_from_rotation(R))
    t = unit_vector(t)
    for i, j in product(a, b):
        pairs = _original_pairs(a, b, ((i, j),))
        if _least_squares_depth(R, t, pairs):
            edges[i, j] = Fraction.from_float(objective_v2(E, pairs).J)
    feasible = {}
    for k in range(min(len(a), len(b)) + 1):
        for mapping in combinations(sorted(edges), k):
            ai, bi = set(i for i, _ in mapping), set(j for _, j in mapping)
            if len(ai) == len(bi) == k:
                feasible[mapping] = sum(edges[e] for e in mapping) + Fraction(9, 2) * (len(a) + len(b) - 2 * k)
    best = min(feasible.values())
    return best, {m for m, v in feasible.items() if v == best}


def verify_witness(a, b, row):
    r, t = (np.array(row["pose"][name]) for name in ("R", "t"))
    R = rotation_from_quaternion(quaternion_from_rotation(r))
    t = unit_vector(t)
    edges = tuple(map(tuple, row["edges"]))
    observations = _original_pairs(a, b, edges)
    assert observations.m == row["support"]["m"] == 2 * len(edges) >= 6
    assert _least_squares_depth(R, t, observations)
    assert min(np.linalg.norm(np.cross(observations.bearing_a @ R.T, observations.bearing_b), axis=1)) >= 1e-4
    singular = np.linalg.svd(_finite_difference(R, t, observations), compute_uv=False)
    assert singular == pytest.approx(row["support"]["jacobian_singular_values"], abs=1e-9)
    assert singular[-1] / math.sqrt(observations.m) >= 1e-6 and singular[-1] / singular[0] >= 1e-6
    optimum, mappings = _oracle_at_pose(a, b, r, row["pose"]["t"])
    assert row["J_part"] == pytest.approx(float(optimum), abs=1e-10)
    # Canonicalization and summation take slightly different BLAS paths in the
    # independent replay. Compare real minimizers and the numerical sum.
    assert edges in mappings
    assert float(Fraction(*row["J_part_exact_binary64_sum"])) == row["J_part"]
    J = objective_v2(essential_from_pose(r, row["pose"]["t"]), observations).J
    assert J + (len(a) + len(b) - 2 * len(edges)) * 4.5 == pytest.approx(row["J_part"], abs=1e-10)
    return edges, r, t


def _verify_ledger(a, b, result):
    # Recompute the selected subsets from the public rows. This validates the
    # proposal accounting without trusting the solver's row-selection helper.
    seen = set()
    assert result["seeds_started"] == len(result["ledger"])
    assert result["seeds_completed"] == sum(x["complete"] for x in result["ledger"])
    assert result["seeds_started"] <= min(512, result["seeds_total"])
    for row in result["ledger"]:
        edges = tuple(map(tuple, row["edges"]))
        assert edges not in seen and len(edges) == len({i for i, _ in edges}) == len({j for _, j in edges}) == 3
        seen.add(edges)
        assert row["m"] == 6 and row["roots_started"] <= min(10, row["roots_returned"])
        assert row["branches_started"] <= 4 * row["roots_started"]
        if row["five_point_attempted"]:
            obs = _original_pairs(a, b, edges)
            design = np.array([np.kron(u, v) for u, v in zip(obs.bearing_a, obs.bearing_b)])

            def ratio(rows):
                s = np.linalg.svd(design[list(rows)], compute_uv=False)
                return float(s[-1] / s[0])

            selected = tuple(row["five_rows"])
            options = tuple(combinations(range(6), 5))
            assert selected in options and ratio(selected) == pytest.approx(max(map(ratio, options)), abs=1e-15)
            assert ratio(selected) == pytest.approx(row["five_design_ratio"], abs=1e-15)


def _assert_candidate_only(result):
    assert result["state"] == "candidate_only"
    assert not result["pose_domain_covered"] and not result["identity_excluded"]
    assert 1 <= len(result["candidates"]) <= 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("reverse", [False, True])
def test_recovers_unequal_tracks_without_truth_as_input(reverse):
    a, b, expected, expected_r, expected_t = positive_case(reverse=reverse)
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    _assert_candidate_only(result)
    assert result["termination"] == "SEED_SPACE_EXHAUSTED"
    assert result["seeds_completed"] == result["seeds_started"] == result["seeds_total"]
    _verify_ledger(a, b, result)
    edges, R, t = verify_witness(a, b, result["candidates"][0])
    assert edges == expected
    assert np.rad2deg(Rotation.from_matrix(R @ expected_r.T).magnitude()) < .5
    assert np.rad2deg(np.arccos(np.clip(t @ expected_t, -1, 1))) < 1
    for rival in result["candidates"][1:]:
        verify_witness(a, b, rival)


def test_joint_assignment_can_extend_beyond_the_three_edge_pose_seed():
    a, b, expected = extension_case()
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    _assert_candidate_only(result)
    assert result["termination"] == "SEED_LIMIT"
    assert (result["seeds_completed"], result["seeds_total"]) == (512, 1200)
    best = result["candidates"][0]
    assert len(best["origin"]["seed_edges"]) == 3
    assert verify_witness(a, b, best)[0] == expected and best["support"]["m"] == 8
    for rival in result["candidates"][1:]:
        verify_witness(a, b, rival)


def test_same_pose_duplicate_identity_is_not_unique():
    a, b, expected, *_ = positive_case(duplicate=True)
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    _assert_candidate_only(result)
    assert result["observed_ambiguity"]
    winners = [verify_witness(a, b, row) for row in result["candidates"]]
    assert {w[0] for w in winners} == {expected, tuple(sorted((i, 80 if j == IDS_B[0] else j) for i, j in expected))}
    assert np.allclose(winners[0][1], winners[1][1], atol=1e-6)
    assert np.allclose(winners[0][2], winners[1][2], atol=1e-6)


def test_different_poses_give_different_competing_identities():
    a, b = competing_pose_case()
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    _assert_candidate_only(result)
    assert result["observed_ambiguity"]
    first, second = (verify_witness(a, b, row) for row in result["candidates"])
    assert first[0] != second[0]
    assert set((first[0], second[0])) == {tuple(sorted(zip(IDS_A, IDS_B))), tuple(sorted(zip(IDS_A, (21, 39, 24))))}
    assert Rotation.from_matrix(first[1] @ second[1].T).magnitude() > .1


def test_replay_is_stable_under_id_map_and_original_row_permutation():
    a, b, *_ = positive_case()
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    shuffle = lambda tracks: {i: rows[::-1] for i, rows in reversed(list(tracks.items()))}
    assert result == pilot.solve_partial_unknown_synthetic(EXPOSURES, shuffle(a), shuffle(b))


@pytest.mark.parametrize("case", ["repeat", "near_collinear", "repeated_epochs"])
def test_redundant_or_near_collinear_observations_do_not_support_pose(case):
    if case == "repeat":
        points = np.broadcast_to(P[0, 0], P.shape)
    elif case == "near_collinear":
        points = np.array([0., 0., 6.]) + np.arange(6).reshape(2, 3, 1) * np.array([.14, .05, .1])
        points = points + 1e-9 * P
    else:
        points = np.stack((P[0], P[0]))
    a = _points_to_tracks(points, IDS_A, "a")
    b = _points_to_tracks(points @ R.T + T, IDS_B, "b")
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    assert result["state"] == "undetermined" and result["structural_m_max"] == 6
    reason = "WEAK_FIVE_POINT_DESIGN" if case == "repeated_epochs" else "WEAK_BEARING_SPAN"
    assert result["rejections"] == {reason: 6}
    assert result["seeds_completed"] == 6 and not result["candidates"]
    assert all(row["roots_started"] == 0 for row in result["ledger"])


def test_short_support_does_not_rescue_missing_tracks():
    a, b, *_ = positive_case()
    a[5], a[90] = a[5][:1], a[90][:1]
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    assert result["state"] == "undetermined" and result["termination"] == "STRUCTURAL_SUPPORT_INSUFFICIENT"
    assert result["structural_m_max"] == 4 and not result["ledger"]
    assert result["rejected_a"] == [{"track_id": i, "issues": [{"frame": 34, "reason": "MISSING_OBSERVATION"}]}
                                    for i in (5, 90)]


@pytest.mark.parametrize("case,reason", [("far", "WEAK_PARALLAX"), ("stationary", "WEAK_POSE_JACOBIAN")])
def test_post_pose_geometry_checks_reject_otherwise_positive_depth(case, reason):
    points = 1e6 * P if case == "far" else np.stack((P[0], P[0]))
    a = _points_to_tracks(points, IDS_A, "a")
    b = _points_to_tracks(points @ R.T + T, IDS_B, "b")
    observations = _original_pairs(a, b, tuple(zip(IDS_A, IDS_B)))
    assert _least_squares_depth(R, T, observations)
    assert pilot._pose_support(R, T, observations)[0] == reason


def test_over_limit_and_seed_limit_are_not_closed_search():
    a, b, *_ = positive_case()
    a = dict.fromkeys(range(9), next(iter(a.values())))
    b = dict.fromkeys(range(8), next(iter(b.values())))
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    assert result["termination"] == "TRACK_COUNT_UNSUPPORTED" and not result["ledger"]
    del a[8]
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    assert result["termination"] == "SEED_LIMIT" and result["seeds_total"] == 18_816
    assert result["seeds_completed"] == pilot.MAX_SEEDS == 512
    assert not result["pose_domain_covered"] and not result["identity_excluded"] and not result["candidates"]


def test_elapsed_deadline_no_witness():
    a, b, *_ = positive_case()
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b, deadline=pilot.monotonic() - 1.)
    assert result["termination"] == "WALL_TIMEOUT" and result["state"] == "undetermined"
    assert not result["ledger"] and not result["candidates"]


def test_actual_monotonic_deadline_is_checked_after_a_slow_seed(monkeypatch):
    a, b, *_ = positive_case()
    original = pilot._five_point_matrix
    called = []

    def slow_seed(*args, **kwargs):
        called.append(True)
        sleep(.12)
        return original(*args, **kwargs)

    monkeypatch.setattr(pilot, "_five_point_matrix", slow_seed)
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b, deadline=pilot.monotonic() + .1)
    assert result["termination"] == "WALL_TIMEOUT" and result["state"] == "undetermined"
    assert called == [True] and not result["candidates"] and not result["ledger"][-1]["complete"]


def test_pose_proposal_uses_no_fixed_pose_or_partial_witness_fallback(monkeypatch):
    a, b, *_ = positive_case()
    monkeypatch.setattr(pilot, "_five_point_matrix", lambda *_, **__: ([], {"status": "no_root"}))
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b)
    assert result["state"] == "undetermined" and result["termination"] == "SEED_SPACE_EXHAUSTED"
    assert result["rejections"].get("five_point:no_root", 0) > 0
    assert not result["candidates"] and not result["pose_domain_covered"]


@pytest.mark.parametrize("stage", ["inside_five_point", "after_first_completed_witness"])
def test_mid_search_expiry_never_publishes_partial_witness(stage, monkeypatch):
    a, b, *_ = positive_case()
    clock = [0.]
    monkeypatch.setattr(pilot, "monotonic", lambda: clock[0])
    original_roots = pilot._five_point_matrix
    original_keep = pilot._keep

    def roots(*args, **kwargs):
        result = original_roots(*args, **kwargs)
        clock[0] = 2.
        return result

    def keep(*args, **kwargs):
        original_keep(*args, **kwargs)
        clock[0] = 2.

    if stage == "inside_five_point":
        monkeypatch.setattr(pilot, "_five_point_matrix", roots)
    else:
        monkeypatch.setattr(pilot, "_keep", keep)
    result = pilot.solve_partial_unknown_synthetic(EXPOSURES, a, b, deadline=1.)
    assert result["termination"] == "WALL_TIMEOUT"
    assert result["seeds_started"] == result["seeds_completed"] + 1
    if stage == "inside_five_point":
        assert result["state"] == "undetermined" and not result["candidates"]
        assert result["ledger"][-1]["branches_started"] == 0
    else:
        _assert_candidate_only(result)
        assert len(result["candidates"]) == 1
        verify_witness(a, b, result["candidates"][0])
