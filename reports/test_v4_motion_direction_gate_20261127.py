import json
from dataclasses import replace

import numpy as np
import pytest

import audit_v4_motion_direction_20261127 as audit
from v4_motion_direction_gate_20261127 import TIMES, _angles_deg, all_mapping_costs, fit_direction


@pytest.fixture
def line():
    s = (np.asarray(TIMES) - 60.) / 16.
    pos, vel = np.array([.45, -.23, 3.1]), np.array([.65, .43, -.45])
    xyz = pos + s[:, None] * vel
    return xyz, vel


def test_two_epipolar_choices_but_only_true_first_even_with_noise():
    record = audit.control_results()
    assert record['passed']
    assert record['parallel']['all_tied']
    assert all(r['max_abs_epipolar'] < 1e-12 and r['min_depth'] > 0 for r in record['fixture_epipolar_checks'].values())
    assert all(r['sampled_profile_swap_margin_deg'] > 0 for r in record['positive'])
    assert [r['truth_rank'] for r in record['positive']] == [1, 1]
    assert record['negative']['weak_perspective']['endpoint_snr'] > 3
    assert record['negative']['weak_perspective']['witness_max_angle_deg'] > 90


def test_signed_direction_and_midpoint_depth_gauge(line):
    xyz, vel = line
    first = fit_direction(TIMES, *audit.measurements(xyz, 1.e-4))
    second = fit_direction(TIMES, *audit.measurements(xyz * 17., 1.e-4))
    flipped = fit_direction(TIMES, *audit.measurements(xyz[::-1], 1.e-4))
    assert first.status == second.status == flipped.status == 'usable'
    assert first.best_g == pytest.approx(vel[2] / xyz[8, 2], abs=1e-8)
    assert _angles_deg(np.array(first.unit), audit._unit(vel)) < 1.e-5
    assert first.unit == pytest.approx(second.unit, abs=1.e-7)
    assert first.unit == pytest.approx(-np.array(flipped.unit), abs=1.e-7)


def test_missing_interior_uses_original_exposures_only(line):
    xyz, vel = line
    present = np.r_[np.arange(0, 8), 16]
    fit = fit_direction(np.asarray(TIMES)[present], *audit.measurements(xyz[present], 1.e-4))
    assert fit.observations == 9 and fit.status == 'usable'
    assert _angles_deg(np.array(fit.unit), audit._unit(vel)) < 1.e-5


@pytest.mark.parametrize('kind', ['drop_endpoint', 'unsorted', 'non_grid', 'too_short', 'duplicate', 'nested_times'])
def test_invalid_exposure_support(line, kind):
    xyz, _ = line
    times = np.asarray(TIMES, dtype=float)
    if kind == 'drop_endpoint':
        times, xyz = times[1:], xyz[1:]
    elif kind == 'unsorted':
        times[[5, 6]] = times[[6, 5]]
    elif kind == 'non_grid':
        times[5] += .01
    elif kind == 'too_short':
        times, xyz = times[[0, -1]], xyz[[0, -1]]
    elif kind == 'duplicate':
        times[5] = times[6]
    else:
        times = times[:, None]
    with pytest.raises(ValueError):
        fit_direction(times, *audit.measurements(xyz, 1.e-4))


@pytest.mark.parametrize('kind', ['bad_ray', 'bad_basis', 'asym_cov', 'nonpos_cov', 'nan'])
def test_invalid_measurements(line, kind):
    xyz, _ = line
    rays, basis, cov = [x.copy() for x in audit.measurements(xyz, 1.e-4)]
    if kind == 'bad_ray':
        rays[8] *= -.5
    elif kind == 'bad_basis':
        basis[8, :, 0] = basis[8, :, 1]
    elif kind == 'asym_cov':
        cov[8, 1, 0] = 1.e-9
    elif kind == 'nonpos_cov':
        cov[8, 1, 1] *= -1
    else:
        cov[8, 0, 0] = np.nan
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        fit_direction(TIMES, rays, basis, cov)


def test_all_permutations_and_equivariance_to_opaque_order():
    a, b, truth, _, _ = audit.fixture()
    left, right = audit._fixture_fits(a, b, 1.e-4)
    order = (2, 5, 4, 0, 1, 3)
    maps, costs = all_mapping_costs(left, tuple(right[j] for j in order))
    assert len(maps) == 720 and len(set(map(tuple, maps))) == 720
    assert tuple(order[j] for j in maps[costs.argmin()]) == truth
    with pytest.raises(ValueError, match='unqualified'):
        all_mapping_costs(left, (replace(right[0], status='ambiguous_direction'), *right[1:]))


def test_resource_gate_and_report_json():
    answer = audit.artificial_gate()
    assert answer['decision'] == 'PASS_ARTIFICIAL_RESOURCE'
    assert len(answer['resources']) == 3 and all(r['mappings'] == 40_320 for r in answer['resources'])
    assert json.loads(audit._encode(answer)) == json.loads(json.dumps(answer))
