"""Gate A acceptance using only artificial pairs of original exposures."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations, permutations, product
from math import inf, nextafter

import numpy as np
import pytest

from dualstar.baselines.v4_partial_fixed import OriginalRay, TrackIssue, build_fixed_pose_graph
from dualstar.geometry.essential import (
    essential_from_pose, quaternion_from_rotation, rotation_from_quaternion, tangent_basis, unit_vector,
)
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays, objective_v2
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_reader import ExposurePair
from dualstar.search.partial_assignment import solve_partial_assignment


EXPOSURES = (ExposurePair(44., 12, 9, 44., 44.01), ExposurePair(76., 34, 30, 76., 76.02))
R, T = np.eye(3), np.array([1., 0., 0.])
P = np.array([[-.2, .1, 4.], [-.1, .2, 5.]])
COV = np.array([[2., .3], [.3, 1.]]) * 1e-4


def _direct_subsets(costs, pa, pb):
    """Enumerate subgraphs and compute J directly, with no dummy assignments."""
    values = {}
    as_fraction = lambda c: Fraction.from_float(float(c))
    for n in range(min(len(pa), len(pb)) + 1):
        for edges in combinations(sorted(costs), n):
            aa, bb = set(a for a, _ in edges), set(b for _, b in edges)
            if len(aa) == len(bb) == n:
                terms = ([costs[e] for e in edges] + [pa[i] for i in pa.keys() - aa]
                         + [pb[j] for j in pb.keys() - bb])
                values[edges] = sum(map(as_fraction, terms), Fraction(0))
    optimum = min(values.values())
    return optimum, {edges for edges, cost in values.items() if cost == optimum}


def _check_oracle(result, optimum, mappings):
    assert result.feasible and result.J == optimum
    assert result.edges in mappings
    assert result.tied == (len(mappings) > 1)
    assert result.association_state == ("candidate_only" if result.edges else "undetermined")
    if result.tied:
        assert result.alternative_edges in mappings - {result.edges}
    else:
        assert result.alternative_edges is None


@pytest.mark.parametrize("flip", [False, True])
def test_rectangle_conflict_isolates_and_padding_do_not_create_ties(flip):
    pa = {1: 4, 3: 4, 5: 4, 7: 5}
    pb = {2: 4, 4: 4, 6: 2}
    # Greedy A1-B2 first would lose the optimum; A7 and B6 are isolated.
    costs = {(1, 2): 0, (1, 4): 1, (3, 2): 2, (3, 4): 9, (5, 2): 3}
    expected = ((1, 4), (3, 2))
    if flip:
        pa, pb = pb, pa
        costs = {(b, a): c for (a, b), c in costs.items()}
        expected = tuple(sorted((b, a) for a, b in expected))
    result = solve_partial_assignment(costs, pa, pb)
    _check_oracle(result, *_direct_subsets(costs, pa, pb))
    assert (result.J, result.edges, result.tied) == (14, expected, False)


@pytest.mark.parametrize("cost,selected,tied", [
    (nextafter(5., 0.), ((1, 2),), False),
    (5., (), True),
    (nextafter(5., inf), (), False),
])
def test_edge_switches_at_sum_of_penalties_without_quantization(cost, selected, tied):
    result = solve_partial_assignment({(1, 2): cost}, {1: 2.}, {2: 3.})
    assert result.edges == selected and result.tied is tied
    assert result.J == Fraction.from_float(min(cost, 5.))
    assert result.alternative_edges == (((1, 2),) if tied else None)
    assert result.association_state == ("candidate_only" if selected else "undetermined")


@pytest.mark.parametrize("pa,pb", [({}, {}), ({1: 3}, {}), ({}, {1: 7}), ({1: 0, 2: 0}, {1: 4, 2: 0})])
def test_empty_graph(pa, pb):
    result = solve_partial_assignment({}, pa, pb)
    _check_oracle(result, *_direct_subsets({}, pa, pb))
    assert result.J == sum(pa.values()) + sum(pb.values())
    assert result.edges == () and result.association_state == "undetermined"


@pytest.mark.parametrize("costs,pa,pb,chosen,other", [
    ({(1, 3): 1, (1, 9): 1}, {1: 2}, {3: 4, 9: 4}, ((1, 3),), ((1, 9),)),
    ({(1, 3): 0, (2, 9): 2}, {1: 1, 2: 1}, {3: 1, 9: 1}, ((1, 3),), ((1, 3), (2, 9))),
])
def test_real_ties_include_strict_supersets_and_permute_stably(costs, pa, pb, chosen, other):
    result = solve_partial_assignment(costs, pa, pb)
    assert result.tied and result.edges == chosen and result.alternative_edges == other
    permuted = [dict(reversed(list(x.items()))) for x in (costs, pa, pb)]
    assert solve_partial_assignment(*permuted) == result


@pytest.mark.parametrize("na,nb", [(2, 3), (3, 2)])
def test_all_small_rectangular_graph_cost_patterns_against_direct_subsets(na, nb):
    ids_a, ids_b = tuple(range(na)), tuple(range(10, 10 + nb))
    pa = {i: val for i, val in zip(ids_a, (0., .25, .5))}
    pb = {i: val for i, val in zip(ids_b, (.25, 0., .5))}
    all_edges = tuple(product(ids_a, ids_b))
    for values in product((None, 0., .25), repeat=len(all_edges)):
        costs = {e: c for e, c in zip(all_edges, values) if c is not None}
        result = solve_partial_assignment(costs, pa, pb)
        _check_oracle(result, *_direct_subsets(costs, pa, pb))


def test_binary64_extremes_do_not_hide_ties_or_overflow_objective():
    smallest = nextafter(0., 1.)
    largest = nextafter(inf, 0.)
    pa, pb = {1: smallest, 2: largest}, {3: 0., 4: largest}
    costs = {(1, 3): 0.}
    result = solve_partial_assignment(costs, pa, pb)
    assert result.edges == ((1, 3),) and not result.tied
    assert result.J == 2 * Fraction.from_float(largest)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1., True, None])
def test_invalid_penalty_or_edge_cost_is_rejected(value):
    for costs, pa, pb in (({}, {1: value}, {}), ({}, {}, {2: value}), ({(1, 2): value}, {1: 0}, {2: 0})):
        with pytest.raises(ValueError):
            solve_partial_assignment(costs, pa, pb)


def test_invalid_graph_and_infeasible_full_control():
    with pytest.raises(ValueError, match="complete"):
        solve_partial_assignment({(1, 2): 0}, {1: 1}, {9: 1})
    for pa, pb, costs in (({1: 1}, {}, {}), ({1: 1}, {2: 1}, {}),
                          ({1: 1, 2: 1}, {3: 1, 4: 1}, {(1, 3): 0, (2, 3): 0})):
        result = solve_partial_assignment(costs, pa, pb, require_full=True)
        assert not result.feasible and result.J is None and result.edges == () and not result.tied
        assert result.association_state == "undetermined"


def _track(points, side, covariance=COV):
    return tuple(OriginalRay(getattr(pair, f"frame_{side}"), getattr(pair, f"time_{side}_s"),
                             bearing, covariance * (1 + k))
                 for k, (pair, bearing) in enumerate(zip(EXPOSURES, unit_vector(points), strict=True)))


@pytest.mark.parametrize("flip", [False, True])
def test_fixed_pose_integration_keeps_complete_isolates_and_unequal_counts(flip):
    a = {1: _track(P, "a"), 3: _track(P + [2., 0., 0.], "a")}
    b = {2: _track(P + T, "b"), 4: _track(P - [4., 0., 0.], "b"), 6: _track(P - [3., 0., 0.], "b")}
    t = T
    if flip:
        def reframe(tracks, side):
            return {i: tuple(replace(ray, frame=getattr(p, f"frame_{side}"), time_s=getattr(p, f"time_{side}_s"))
                             for ray, p in zip(rows, EXPOSURES)) for i, rows in tracks.items()}
        a, b, t = reframe(b, "a"), reframe(a, "b"), -T
    graph = build_fixed_pose_graph(EXPOSURES, a, b, R, t)
    assert graph.exposures == EXPOSURES and graph.ids_a == tuple(a) and graph.ids_b == tuple(b)
    assert not graph.rejected_a and not graph.rejected_b  # A complete track can have no admissible edges.
    expected_edge = (2, 1) if flip else (1, 2)
    assert graph.costs.keys() == {expected_edge}
    assert graph.rejected_edges.keys() == set(product(a, b)) - {expected_edge}
    pa, pb = dict.fromkeys(a, 2), dict.fromkeys(b, 1)
    _check_oracle(graph.solve(pa, pb), *_direct_subsets(graph.costs, pa, pb))
    with pytest.raises(ValueError, match="including isolated"):
        graph.solve({min(a): 2}, pb)


def test_exposure_provenance_and_invalid_tracks_are_audited_not_charged():
    good = _track(P, "a")
    a = {
        1: good,
        3: good[:1],
        5: (replace(good[0], bearing=[0., 0., 0.]), good[1]),
        7: (good[0], good[0], good[1]),
        9: (good[0], replace(good[1], frame=35)),
        11: (good[0], replace(good[1], frame=-1)),
    }
    target = _track(P + T, "b")
    b = {
        2: target,
        4: (target[0], replace(target[1], covariance=[[1., 2.], [2., 1.]])),
        6: (target[0], replace(target[1], time_s=76.)),  # Target time, not original B time.
        8: _track(np.stack([P[0] + T, P[1] - T]), "b"),  # Wrong depth sign in epoch 2, both rays forward.
        10: _track(np.stack([P[0] + T, P[1]]), "b"),  # Parallel only in the second epoch.
    }
    graph = build_fixed_pose_graph(EXPOSURES, a, b, R, T)
    assert graph.ids_a == (1,) and graph.ids_b == (2, 8, 10)
    assert graph.rejected_a == {
        3: (TrackIssue(34, "MISSING_OBSERVATION"),),
        5: (TrackIssue(12, "INVALID_BEARING"),),
        7: (TrackIssue(12, "DUPLICATE_OBSERVATION"),),
        9: (TrackIssue(35, "UNSELECTED_FRAME"), TrackIssue(34, "MISSING_OBSERVATION")),
        11: (TrackIssue(None, "INVALID_FRAME"), TrackIssue(34, "MISSING_OBSERVATION")),
    }
    assert graph.rejected_b == {4: (TrackIssue(30, "INVALID_COVARIANCE"),),
                                6: (TrackIssue(30, "EXPOSURE_TIME_MISMATCH"),)}
    assert graph.costs.keys() == {(1, 2)}
    for key in ((1, 8), (1, 10)):
        assert (graph.rejected_edges[key].reason, graph.rejected_edges[key].epochs) == ("NONPOSITIVE_OR_UNSTABLE_DEPTH", (1,))
    result = graph.solve({1: 2}, {2: 3, 8: 5, 10: 7})
    assert result.edges == ((1, 2),) and result.J == 12 + Fraction.from_float(graph.costs[1, 2])
    shuffled = lambda tracks: {i: rows[::-1] for i, rows in reversed(list(tracks.items()))}
    assert build_fixed_pose_graph(EXPOSURES, shuffled(a), shuffled(b), R, T) == graph


@pytest.mark.parametrize("exposures", [EXPOSURES[:1], EXPOSURES[::-1],
    (EXPOSURES[0], replace(EXPOSURES[1], frame_b=9)),
    (EXPOSURES[0], replace(EXPOSURES[1], time_b_s=76.1)),
    (EXPOSURES[0], replace(EXPOSURES[1], time_a_s=78.)),
])
def test_invalid_original_exposure_pair_is_rejected(exposures):
    with pytest.raises(ValueError):
        build_fixed_pose_graph(exposures, {}, {}, R, T)


@pytest.mark.parametrize("rotation,translation", [(np.diag([1, 1, -1]), T), (R, [0., 0., 0.]),
                                                (R, [np.inf, 0., 0.]), (R, [[1., 0., 0.]])])
def test_bad_pose_cannot_turn_into_empty_assignment(rotation, translation):
    with pytest.raises(ValueError):
        build_fixed_pose_graph(EXPOSURES, {}, {}, rotation, translation)


def _stack_epoch_major(tracks):
    flat = [tracks[i][k] for k in range(2) for i in sorted(tracks)]
    bearings = [m.bearing for m in flat]
    return CovariantRays(bearings, tangent_basis(bearings), [m.covariance for m in flat])


@pytest.mark.parametrize("case", ["dense_unique", "dense_tied", "sparse_unique"])
def test_forced_bijection_matches_exhaustive_original_objective_and_all_optimal_mappings(case):
    rotation = rotation_from_quaternion([.98, .08, -.11, .12])
    translation = np.array([1., .03, -.07])
    points = [P + offset for offset in ([0., .22, 0.], [.08, -.43, .13], [.04, .58, .18])]
    if case == "dense_tied":
        points[1] = points[0]
    elif case == "sparse_unique":
        rotation, translation = R, T
        points = [P + [x, y, 0.] for x, y in [(-2., .22), (0., -.43), (2., .58)]]
    a = {1 + i: _track(p, "a") for i, p in enumerate(points)}
    # Add nonzero whitened residuals even for the intended best mapping.
    b = {i + 10: _track(points[j] @ rotation.T + translation + [0., (i + 1) * .003, 0.], "b",
                         COV * (i + 1)) for i, j in enumerate([1, 2, 0])}
    graph = build_fixed_pose_graph(EXPOSURES, a, b, rotation, translation)
    pa, pb = dict.fromkeys(a, 0.), dict.fromkeys(b, 0.)
    forced = graph.solve(pa, pb, require_full=True)
    assert graph.solve(pa, pb).edges == ()  # With zero penalties and all positive costs, only full control matches.
    E = essential_from_pose(rotation, translation)
    rays_a, rays_b = _stack_epoch_major(a), _stack_epoch_major(b)
    reference_R = rotation_from_quaternion(quaternion_from_rotation(rotation))
    reference_t = unit_vector(translation)
    original, additive = {}, {}
    for perm in permutations(range(len(b))):
        edges = tuple((i, graph.ids_b[j]) for i, j in zip(graph.ids_a, perm))
        observations = CovariantPairs(rays_a, rays_b, perm)
        feasible, *_ = check_positive_depth(reference_R, reference_t, observations)
        assert feasible == all(edge in graph.costs for edge in edges)
        if feasible:
            original[edges] = objective_v2(E, observations).J
            additive[edges] = sum(Fraction.from_float(graph.costs[edge]) for edge in edges)
            assert float(additive[edges]) == pytest.approx(original[edges], rel=5e-14, abs=1e-16)
    assert len(original) == (1 if case == "sparse_unique" else 6)
    best = min(original.values())
    # One dot product vs one per edge: compare floating-point values at round-off scale.
    expected = {edges for edges, J in original.items() if J == pytest.approx(best, rel=5e-14, abs=1e-16)}
    assert len(expected) == (2 if case == "dense_tied" else 1)
    assert expected == {edges for edges, J in additive.items() if J == min(additive.values())}
    _check_oracle(forced, min(additive.values()), expected)
    assert float(forced.J) == pytest.approx(best, rel=5e-14, abs=1e-16)

    # The production solver returns one representative and a tie witness, not
    # a list of all optima. Probe membership independently for each permutation.
    observed = set()
    for edges in original:
        probe = solve_partial_assignment({e: graph.costs[e] for e in edges}, pa, pb, require_full=True)
        assert probe.feasible and probe.edges == edges and not probe.tied
        if probe.J == forced.J:
            observed.add(edges)
    assert observed == expected
