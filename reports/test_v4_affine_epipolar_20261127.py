import json
from itertools import permutations

import numpy as np
import pytest

import audit_v4_affine_epipolar_20261127 as audit
from v4_affine_epipolar_gate_20261127 import TIMES, _spectra, chart, costs, mappings, select_ranks, whiten


def test_covariance_in_bearing_chart_matches_finite_differences():
    ray = np.array([.1, -.2, 1.])
    ray /= np.linalg.norm(ray)
    i = np.cross([0., 1., 0.], ray)
    i /= np.linalg.norm(i)
    basis = np.column_stack((i, np.cross(ray, i)))
    c = np.array([[9., -2.], [-2., 4.]])*1.e-9
    q, propagated = chart(ray, basis, c)
    expected_j = []
    for axis in basis.T:
        left, right = ray - 1.e-6*axis, ray + 1.e-6*axis
        expected_j.append((right[:2]/right[2] - left[:2]/left[2]) / 2.e-6)
    jac = np.column_stack(expected_j)
    np.testing.assert_allclose(q, [0.1, -0.2], rtol=0, atol=1.e-15)
    np.testing.assert_allclose(propagated, jac @ c @ jac.T, rtol=1.e-8, atol=0)


def test_shared_camera_covariance_whitening_and_position_centering():
    rng = np.random.default_rng(23)
    p = rng.normal(size=(len(TIMES), 6, 2))
    v = rng.normal(size=(len(TIMES), 6, 2, 2))
    c = v @ v.swapaxes(-1, -2) + np.eye(2)
    w = whiten(p, c)
    np.testing.assert_allclose(w.mean(axis=1), 0, rtol=0., atol=1.e-15)
    np.testing.assert_allclose(w @ np.linalg.cholesky(c.mean(axis=1)).swapaxes(-1, -2),
                               p - p.mean(axis=1, keepdims=True), rtol=1.e-13, atol=1.e-15)


@pytest.mark.parametrize('invalid', ['few_frames', 'bad_shape', 'asymmetric', 'non_posdef', 'nan'])
def test_whitening_fails_closed_on_bad_measurements(invalid):
    p = np.ones((len(TIMES), 6, 2))
    c = np.broadcast_to(np.eye(2), (*p.shape, 2)).copy()
    if invalid == 'few_frames':
        p, c = p[1:], c[1:]
    elif invalid == 'bad_shape':
        p = p[..., 0]
    elif invalid == 'asymmetric':
        c[0, 0, 0, 1] = .01
    elif invalid == 'non_posdef':
        c[0, 0, 0, 0] = -.1  # Still positive definite if only the average were checked.
    else:
        p[0, 0, 0] = np.nan
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        whiten(p, c)


@pytest.mark.parametrize('n', [6, 7, 8])
def test_gram_block_formula_matches_direct_svd(n):
    rng = np.random.default_rng(n)
    a, b = rng.normal(size=(2,n,2))
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    table = mappings(n)
    subset = table[np.linspace(0, len(table)-1, 25, dtype=int)]
    assert not table.flags.writeable
    assert len(table) == len(set(map(tuple, table)))
    assert np.array_equal(table[0], np.arange(n))
    assert np.array_equal(table[-1], np.arange(n)[::-1])
    direct = [np.linalg.svd(np.column_stack((a,b[m])), compute_uv=False)[-1:-3:-1]**2 for m in subset]
    np.testing.assert_allclose(_spectra(a, b, subset), direct, rtol=0, atol=1.e-13)


def test_opaque_relabeling_does_not_change_affine_costs():
    a, b, _, _, _ = audit._pinhole_fixture(6, 202611276)
    pa, ca = audit._measure(a, 2.e-5, 202611347)
    pb, cb = audit._measure(b, 2.e-5, 202611348)
    initial = costs(pa, ca, pb, cb)
    shuffle = np.array([2, 4, 0, 1, 5, 3])
    renamed = costs(pa, ca, pb[:, shuffle], cb[:, shuffle])
    lookup = {tuple(m): i for i, m in enumerate(initial.maps)}
    order = [lookup[tuple(m)] for m in shuffle[renamed.maps]]
    np.testing.assert_allclose(renamed.score, initial.score[order], rtol=1.e-8, atol=1.e-7)


def test_collinear_tracks_not_available():
    a = np.zeros((len(TIMES), 6, 2))
    a[:, :, 0] = np.arange(6)*.01
    b = a[..., ::-1].copy()
    cov = np.broadcast_to(np.eye(2)*1.e-9, (*a.shape, 2))
    summary = costs(a, cov, b, cov).summary()
    assert summary['state'] == 'insufficient_2d_spread' and summary['frames_with_2d_spread'] == 0
    assert summary['maps_supported'] == 0 and summary['best_median_score'] is None
    assert summary['raw_best_median_score'] == 0
    json.dumps(summary, allow_nan=False)


def test_selection_keeps_protected_prefix_matches_and_has_fixed_length():
    original = list(permutations(range(6)))
    supported = [{'mapping': original[i-1], 'score': cost} for i, cost in ((2, .2),(60, .3),(25, .1),(59, .4))]
    chosen, reason = select_ranks(original, supported)
    assert reason == 'replaced' and chosen[:24] == tuple(range(1,25))
    assert len(chosen) == len(set(chosen)) == 32 and chosen[24:26] == (60, 59)
    assert chosen[26:] == tuple(range(25,31))
    assert select_ranks(original, supported[:1]) == (tuple(range(1,33)), 'no_novel_support')


def test_selection_refuses_to_break_tie_at_eighth_new_slot():
    original = list(permutations(range(6)))
    supported = [{'mapping': original[i], 'score': 1.} for i in range(33, 42)]
    assert select_ranks(original, supported) == (tuple(range(1,33)), 'tied_at_replacement_boundary')
    with pytest.raises(ValueError, match='Bad affine-supported'):
        select_ranks(original, supported+[supported[-1]])


def test_artificial_gate_conditions_and_json_contract():
    result = audit.artificial_gate()
    assert result['decision'] == 'PASS_ARTIFICIAL_RESOURCE', json.dumps(result)
    assert result['exact_affine_ambiguity']['passed'] and result['planar']['passed']
    assert result['broad_depth']['truth_score'] is None or result['broad_depth']['truth_score'] > 4.
    assert all(r['mappings'] == 40_320 for r in result['resources'])
    assert all(r['truth_rank'] == 1 for case in result['positive'] for r in case['rows'])
    json.dumps(result, allow_nan=False)
