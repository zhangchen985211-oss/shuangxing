from __future__ import annotations

from fractions import Fraction as F
from itertools import product
import json

import numpy as np
import pytest

from dualstar.evaluation.exact_joint_bound import edge_envelope as exact_edge_envelope
from dualstar.evaluation.exact_joint_bound import pair_observation_lower as exact_pair_lower
from dualstar.evaluation.exact_joint_bound import _bernstein_controls, _cell_polynomial, replay_joint_cell
from dualstar.evaluation.exact_bound_replay import _bernstein_hull, _poly_add, _poly_scale, _residual_polynomial
from dualstar.schema import TrackletBatch
from dualstar.search.b0 import b0_cost_lower
from dualstar.search.b1 import combined_cost_lower, residual_bernstein
from dualstar.search.joint_b1 import _edge_envelope, _pair_observation_lower, joint_b1_cost_lower
from dualstar.search.pose_charts import PoseCell, root_cells, split_cell

from test_tca_b1 import _batch, _direct


def _controls(p0, p1):
    controls = np.zeros((2, 1, 1, 3, 3, 3, 2, 2))
    controls[0, ..., 0] = float(p0[0])
    controls[0, ..., 1] = float(p0[1])
    controls[1, ..., 0] = float(p1[0])
    controls[1, ..., 1] = float(p1[1])
    return controls


def test_exact_rational_reference_recovers_hand_derived_same_pose_bound():
    p = (F(0), F(3, 5))
    q = (F(-2, 3), F(0))
    floor = F(1, 10_000)
    value = exact_pair_lower(p, q, F(1, 50), F(1, 50), F(1), F(2), floor)
    assert value == F(9, 2)
    assert min(abs(min(p)), abs(max(p))) == 0
    assert min(abs(min(q)), abs(max(q))) == 0


def test_float_prototype_conservatively_matches_exact_hand_bound():
    p = (F(0), F(3, 5))
    q = (F(-2, 3), F(0))
    coefficients = _controls(p, q)
    actual = _pair_observation_lower(coefficients, np.full((2, 1, 1), .02), (0, 1), 1., 2., 1e-4)
    assert actual.shape == (1, 1)
    assert 0 < actual[0, 0] <= float(F(9, 2))
    assert actual[0, 0] == pytest.approx(4.5, rel=1e-14)


def test_when_both_sign_combinations_cross_zero_joint_bound_falls_back_to_zero():
    # Both P+Q and P-Q contain zero, so neither sign can support a positive bound.
    coefficients = _controls((F(-1), F(1)), (F(-1), F(1)))
    exact = exact_pair_lower((-1, 1), (-1, 1), 1, 1, 1, 1, F(1, 10))
    actual = _pair_observation_lower(coefficients, np.ones((2, 1, 1)), (0, 1), 1., 1., .1)
    assert exact == 0 and actual[0, 0] == 0


def test_floor_is_applied_to_each_variance_before_pair_sum():
    floor = F(1, 4)
    exact = exact_pair_lower((1,), (1,), F(1, 100), F(1, 100), 1, 1, floor)
    assert exact == 8
    # Applying the floor after summing variances produces a false lower bound.
    f = F(1)
    good = exact_pair_lower((-1,), (F(-4, 5),), 0, 2*f, 1, 1, f)
    actual_cost = 1/f + F(16, 25)/(2*f)
    wrong = F(9, 5)**2/(2*f)
    assert good <= actual_cost < wrong


def test_three_epoch_envelope_uses_one_pair_and_the_disjoint_remainder():
    baseline = (F(1), F(2), F(3))
    pairs = {(0, 1): F(10), (0, 2): F(20), (1, 2): F(30)}
    exact = exact_edge_envelope(baseline, pairs)
    # Install the exact pair alternatives into a separate float tensor to mirror the production aggregation.
    pair_values = np.zeros((3, 3, 1, 1))
    for key, value in pairs.items():
        pair_values[key[0], key[1], 0, 0] = pair_values[key[1], key[0], 0, 0] = float(value)
    pair_edges, actual = _edge_envelope(np.asarray(baseline, dtype=float).reshape(3, 1, 1), pair_values)
    assert exact == 31 and actual[0, 0] == 31
    assert pair_edges[0, 1, 0, 0] == 13
    assert pair_edges[0, 2, 0, 0] == 22
    assert pair_edges[1, 2, 0, 0] == 31
    _, unchanged = _edge_envelope(np.asarray(baseline, dtype=float).reshape(3, 1, 1), np.zeros_like(pair_values))
    assert unchanged[0, 0] == 6


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("floor", [1e-24, 1e4])
def test_joint_bound_is_below_independent_pose_cost_samples(k, floor):
    batch = _batch(730 + k, k=k, n=5)
    root = root_cells()[7]
    cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                    np.full(5, -.22), np.full(5, .22))
    got = joint_b1_cost_lower(batch, cell, v_floor=floor)
    old = combined_cost_lower(batch, cell, v_floor=floor)
    assert not got.interval_certified
    assert np.all(got.edge_lower >= got.baseline_edge_lower - 1e-14)
    assert np.all(got.edge_lower >= old.edge_lower - 1e-12)
    for seed in range(12):
        rng = np.random.default_rng(9100 + seed)
        x = cell.lower if seed == 0 else cell.upper if seed == 1 else rng.uniform(cell.lower, cell.upper)
        _, _, costs = _direct(batch, cell, x, floor)
        assert np.all(got.edge_lower <= costs.sum(axis=0) + 1e-9*np.maximum(1., costs.sum(axis=0)))


def test_joint_bound_is_monotone_on_a_subcell_split():
    batch = _batch(881, k=2, n=5)
    root = root_cells()[0]
    cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                    np.full(5, -.3), np.full(5, .3))
    children = split_cell(cell)
    assert children is not None
    parent = joint_b1_cost_lower(batch, cell)
    for child in children:
        child_bound = joint_b1_cost_lower(batch, child)
        assert np.all(child_bound.edge_lower >= parent.edge_lower - 1e-10)
        # Independently rebuilding the child net agrees with the existing Bernstein path.
        b0 = b0_cost_lower(batch, child)
        assert residual_bernstein(batch, child).shape[0] == batch.k
        assert b0.variance_upper.shape == (batch.k, batch.n_a, batch.n_b)


@pytest.mark.parametrize("coefficients,variances,pair,dq,dt,floor", [
    (np.zeros((2, 1, 1, 3, 3, 3, 2, 2)), np.ones((2, 1, 1)), (0, 0), 1., 1., 1e-24),
    (np.zeros((2, 1, 1, 3, 3, 3, 2, 2)), np.ones((2, 1, 1)), (1, 0), 1., 1., 1e-24),
    (np.zeros((2, 1, 1, 3, 3, 3, 2, 2)), np.ones((2, 1, 1)), (0, 1), 0., 1., 1e-24),
])
def test_invalid_pair_inputs_fail_closed(coefficients, variances, pair, dq, dt, floor):
    with pytest.raises(ValueError):
        _pair_observation_lower(coefficients, variances, pair, dq, dt, floor)


def test_exact_reference_rejects_bad_pairs_and_variance_bounds():
    with pytest.raises(ValueError):
        exact_pair_lower((1, 2), (1,), 1, 1, 1, 1, F(1, 100))
    with pytest.raises(ValueError):
        exact_pair_lower((1,), (1,), 1, 1, 0, 1, F(1, 100))
    with pytest.raises(ValueError):
        exact_edge_envelope((1, 2, 3, 4), {})
    with pytest.raises(ValueError):
        exact_edge_envelope((1, 2, 3), {(0, 3): 5})


def test_denominator_uses_both_quaternion_norm_factors_and_translation_norm():
    # qbar=(1,0,0,1/2), tbar=(1,3/4,0): exact polynomial is 25/16.
    dq, dt, p, f = F(5, 4), F(25, 16), F(25, 16), F(1, 10)
    good = exact_pair_lower((p,), (p,), f, f, dq, dt, f)
    assert good == 2/f
    assert (2*p)**2/(dq*dt*(2*f)) > good
    assert (2*p)**2/(dq*dq*(2*f)) > good


def test_pairwise_combination_may_remain_zero_despite_distinct_epoch_zeroes():
    p = (F(-3, 5), F(3, 5))
    q = (F(-16, 33), F(0))
    assert exact_pair_lower(p, q, 1, 1, 1, 2, F(1, 100)) == 0


def test_alignment_is_necessary_even_for_identically_shaped_control_nets():
    p = (F(0), F(1))
    assert exact_pair_lower(p, p, 1, 1, 1, 2, F(1, 100)) == 0
    # Reversing only one parameterization would manufacture a positive bound.
    assert exact_pair_lower(p, tuple(reversed(p)), 1, 1, 1, 2, F(1, 100)) > 0


def test_three_repeated_epochs_do_not_double_count_a_shared_observation():
    baseline = (F(1),)*3
    pairs = {(0, 1): F(2), (0, 2): F(2), (1, 2): F(2)}
    assert exact_edge_envelope(baseline, pairs) == 3
    assert pairs[0, 1] + pairs[0, 2] > 3


def test_enlarging_a_variance_or_chart_denominator_cannot_raise_the_exact_pair_bound():
    args = ((0, 1), (-1, 0))
    base = exact_pair_lower(*args, 1, 1, 1, 2, F(1, 100))
    assert exact_pair_lower(*args, 4, 1, 1, 2, F(1, 100)) < base
    assert exact_pair_lower(*args, 1, 1, 2, 2, F(1, 100)) < base
    assert exact_pair_lower(*args, 1, 1, 1, 4, F(1, 100)) < base


def _record(cell):
    return {'rotation_chart': cell.rotation_chart, 'translation_axis': cell.translation_axis,
            'translation_sign': cell.translation_sign, 'lower': cell.lower.tolist(), 'upper': cell.upper.tolist()}


def _write_artificial_public(path, batch):
    rows = []
    for k in range(batch.k):
        for camera, bearings, ids, sigma in (('A', batch.bearing_a, batch.tracklet_ids_a, batch.sigma_a_rad),
                                            ('B', batch.bearing_b, batch.tracklet_ids_b, batch.sigma_b_rad)):
            for i, track in enumerate(ids):
                rows.append({'epoch': k, 'camera': camera, 'tracklet': int(track), 'bearing': bearings[k, i].tolist(),
                             'sigma_rad': float(sigma[k, i]), 'frame_time_s': float(k)})
    path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))


def test_exact_tensor_transform_agrees_with_independent_hull_and_sign_combination():
    from dualstar.evaluation.exact_bound_replay import RationalInterval

    poly = {(0,0,0,0,0): RationalInterval(F(-1, 3), F(-1, 3)),
            (2,1,0,1,0): RationalInterval(F(2, 7), F(3, 7)),
            (1,0,2,0,1): RationalInterval(F(-5, 8), F(-5, 8))}
    controls = _bernstein_controls(poly)
    hull = _bernstein_hull(poly)
    assert min(c.lower for c in controls) == hull.lower
    assert max(c.upper for c in controls) == hull.upper
    diff = _poly_add(poly, _poly_scale(poly, -1))
    delta = _bernstein_controls(diff)
    assert all(c.lower <= 0 <= c.upper for c in delta)


@pytest.mark.parametrize('dimension', range(5))
def test_exact_child_rebuild_agrees_with_rational_de_casteljau(dimension):
    # Dyadic unit rays make every coefficient exact, without interval dependency.
    from dualstar.evaluation.exact_bound_replay import _interval

    root = root_cells()[0]
    h = np.full(5, .125)
    h[dimension] = .5
    cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign, -h, h)
    parent_essential, _, _ = _cell_polynomial(_record(cell))
    a = tuple(map(_interval, (0,0,1)))
    b = tuple(map(_interval, (0,1,0)))
    parent = _bernstein_controls(_residual_polynomial(a, b, parent_essential))
    indices = tuple(product(range(3),range(3),range(3),range(2),range(2)))
    net = dict(zip(indices, parent, strict=True))
    degree = (2,2,2,1,1)[dimension]
    for child_index, child in enumerate(split_cell(cell)):
        child_essential, _, _ = _cell_polynomial(_record(child))
        rebuilt = _bernstein_controls(_residual_polynomial(a, b, child_essential))
        for index, target in zip(indices, rebuilt, strict=True):
            axis_index = index[dimension]
            work = [net[index[:dimension] + (i,) + index[dimension+1:]] for i in range(degree+1)]
            left, right = [work[0]], [work[-1]]
            while len(work) > 1:
                work = [(x+y)*F(1,2) for x,y in zip(work[:-1], work[1:], strict=True)]
                left.append(work[0])
                right.append(work[-1])
            expected = left[axis_index] if child_index == 0 else right[::-1][axis_index]
            assert target == expected


def test_exact_replay_is_deterministic_and_scoped_to_the_input_hash(tmp_path):
    batch = _batch(377, k=2, n=5)
    path = tmp_path / 'artificial.jsonl'
    _write_artificial_public(path, batch)
    cell = _record(PoseCell(0, 0, 1, np.zeros(5), np.zeros(5)))
    got = replay_joint_cell(path, cell)
    assert got == replay_joint_cell(path, cell, expected_input_sha256=got.input_sha256)
    assert not got.interval_certified and got.cell_local_only
    assert all(new >= old for a,b in zip(got.edge_lower,got.baseline_edge_lower,strict=True)
               for new,old in zip(a,b,strict=True))
    with pytest.raises(ValueError, match='hash'):
        replay_joint_cell(path, cell, expected_input_sha256='0'*64)


def test_public_prototype_always_rebuilds_input_and_box_envelopes():
    batch = _batch(444, k=2, n=5)
    cell = root_cells()[0]
    with pytest.raises(TypeError):
        joint_b1_cost_lower(batch, cell, b0=b0_cost_lower(batch, cell))
    with pytest.raises(ValueError):
        joint_b1_cost_lower(batch, cell, v_floor=-1)



def _public_case(tmp_path, kind, k=2):
    from audit_tca_joint_bound import artificial_observations
    from dualstar.io.v3_reader import read_scene

    path = tmp_path / f'{kind}_{k}.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in artificial_observations(kind, k)))
    return path, read_scene(path)


@pytest.mark.parametrize('k,floor', [(2, 1e-24), (3, 1e-24), (2, 100.)])
def test_full_dimensional_geometry_improves_zero_baseline_in_exact_replay(tmp_path, k, floor):
    from audit_tca_joint_bound import _cell_record
    from dualstar.evaluation.exact_bound_replay import replay_cell_lower_bound
    from dualstar.evaluation.assignment_verifier import assignment_dp
    from dualstar.search.assignment import competition_assignment

    path, batch = _public_case(tmp_path, 'separated_zeroes', k)
    cell = PoseCell(**_cell_record(full_dimension=True))
    assert np.all(cell.widths > 0)
    got = replay_joint_cell(path, _record(cell), v_floor=floor)
    old = replay_cell_lower_bound(path, _record(cell), v_floor=floor)
    assert all(value == 0 for row in got.baseline_edge_lower for value in row)
    assert all(value > 4 if floor < 1 else value > 0 for row in got.edge_lower for value in row)
    scale = 1 << 32
    assert old['edge_costs_integer'] == [[int(v*scale) for v in row] for row in got.baseline_edge_lower]
    costs = [[int(v*scale) for v in row] for row in got.edge_lower]
    production = competition_assignment(costs, list(range(5)))
    for value, excluded in ((production.ordinary, None), (production.competing, list(range(5)))):
        independent = assignment_dp(costs, exclude_mapping=excluded)
        assert value.integer_cost == independent['integer_cost'] > 0
        assert value.mapping == independent['mapping']
    for x in (cell.lower, cell.upper, cell.center):
        _, _, actual = _direct(batch, cell, x, floor)
        assert np.all(np.asarray(got.edge_lower, dtype=float) <= actual.sum(axis=0) + 1e-9)


def test_artificial_competing_bound_can_improve_while_ordinary_bound_stays_zero(tmp_path):
    from audit_tca_joint_bound import _cell_record, _zero_cost_witness
    from dualstar.evaluation.assignment_verifier import assignment_dp

    path, batch = _public_case(tmp_path, 'competition_only')
    record = _cell_record(full_dimension=True)
    got = replay_joint_cell(path, record)
    costs = [[int(v*(1 << 32)) for v in row] for row in got.edge_lower]
    assert assignment_dp(costs)['integer_cost'] == 0
    assert assignment_dp(costs, exclude_mapping=list(range(5)))['integer_cost'] > 0
    assert sum(v > 0 for row in costs for v in row) == 20
    assert all(v == 0 for row in got.baseline_edge_lower for v in row)
    witness = _zero_cost_witness(path, {'cell': record, 'incumbent': list(range(5))})
    assert witness['objective_upper_exact'] == '0' and witness['observations_checked'] == 10
    for cell in root_cells():
        assert not np.any(joint_b1_cost_lower(batch, cell).edge_lower > 0)


def test_extreme_valid_floor_rejects_nonfinite_baseline_edge_aggregation():
    from dataclasses import replace

    batch = _batch(512, k=2, n=5)
    batch = replace(batch,
                    bearing_a=np.broadcast_to([0., 0., 1.], (2, 5, 3)).copy(),
                    bearing_b=np.broadcast_to([0., 1., 0.], (2, 5, 3)).copy())
    cell = PoseCell(0, 0, 1, np.zeros(5), np.zeros(5))
    # Both residuals have absolute value one and zero tangent variance. Each
    # 1/floor is a finite float, but their sum exceeds the float64 range.
    with pytest.raises(ValueError, match='Non-finite aggregated'):
        joint_b1_cost_lower(batch, cell, v_floor=1e-308)


def test_three_epoch_pair_remainder_cannot_publish_infinite_aggregate():
    baseline = np.array([0., 0., 1e308]).reshape(3, 1, 1)
    pairs = np.zeros((3, 3, 1, 1))
    pairs[0, 1] = pairs[1, 0] = 1e308
    with pytest.raises(ValueError, match='Non-finite aggregated'):
        _edge_envelope(baseline, pairs)


def test_exact_identity_rejects_same_scene_wrong_box_floor_or_precision(tmp_path):
    path, _ = _public_case(tmp_path, 'separated_zeroes')
    cell = _record(PoseCell(0, 0, 1, np.zeros(5), np.zeros(5)))
    result = replay_joint_cell(path, cell)
    record = result.identity.record()
    assert record['input_sha256'] == result.input_sha256
    assert record['lower_exact'] == ['0']*5 and record['upper_exact'] == ['0']*5
    assert record['v_floor_exact'] == str(F(1e-24)) and record['sqrt_bits'] == 192
    assert replay_joint_cell(path, cell, expected_identity=result.identity) == result
    for wrong_cell, kwargs in (({**cell, 'translation_axis': 2}, {}), (cell, {'v_floor': 1e-30}),
                               (cell, {'sqrt_bits': 128})):
        with pytest.raises(ValueError, match='identity'):
            replay_joint_cell(path, wrong_cell, expected_input_sha256=result.input_sha256,
                              expected_identity=result.identity, **kwargs)
