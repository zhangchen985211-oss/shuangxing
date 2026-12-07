"""Geometry and provenance of diagnostic interventions, without project data."""

from copy import deepcopy

import numpy as np
import pytest

from dualstar.f0 import _bearing
from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
from audit_v4_psf_multitarget_handoff_20261203 import mixed_frames, endpoint_paths


K = np.array([[700., 0., 60.], [0., 800., 50.], [0., 0., 1.]])
INVERSE = np.linalg.inv(K)
CAMERA = PublicCamera(K, 128, 128, .02)


def peak(u, v, variance, rms):
    covariance = np.eye(2) * variance
    b, basis, tangent = _bearing(u, v, covariance, INVERSE)
    return {'status': 'ok', 'score': 8., 'seed_u': 43, 'seed_v': 45,
            'flags': dict.fromkeys(('edge', 'saturated', 'merged'), False),
            'location': {'u': u, 'v': v, 'bearing': b.tolist(), 'tangent_basis': basis.tolist(),
                         'covariance_px2': covariance.tolist(), 'covariance_tangent_rad2': tangent.tolist(),
                         'residual_rms_adu': rms}}


@pytest.mark.parametrize('mode', ['positions_only', 'covariance_only'])
def test_interventions_change_only_specified_quantity_and_recompute_geometry(mode):
    old = [{'camera': 'A', 'frame': 22, 'timestamp_s': 44.,
            'peaks': [peak(43., 45., .01, 2.), peak(90., 90., .02, 3.)]}]
    new = deepcopy(old)
    new[0]['peaks'][0] = peak(43.4, 45.2, .08, 4.)
    old_saved, new_saved = deepcopy(old), deepcopy(new)
    mixed, checked = mixed_frames(old, new, INVERSE, mode)
    assert checked == 1 and old == old_saved and new == new_saved
    assert mixed[0]['peaks'][1] == old[0]['peaks'][1]
    location = mixed[0]['peaks'][0]['location']
    expected = (new if mode == 'positions_only' else old)[0]['peaks'][0]['location']
    assert (location['u'], location['v'], location['residual_rms_adu']) == (expected['u'], expected['v'], expected['residual_rms_adu'])
    covariance = (old if mode == 'positions_only' else new)[0]['peaks'][0]['location']['covariance_px2']
    assert location['covariance_px2'] == covariance
    _measurement(mixed[0]['peaks'][0], CAMERA, INVERSE)


def test_unknown_mode_is_rejected_and_unchanged_peaks_remain_exact():
    frames = [{'camera': 'A', 'frame': 22, 'peaks': [peak(43., 45., .01, 2.)]}]
    with pytest.raises(RuntimeError, match='Unknown'):
        mixed_frames(frames, frames, INVERSE, 'joint')
    assert mixed_frames(frames, frames, INVERSE, 'positions_only') == (frames, 0)


def test_endpoint_retention_compares_public_slots_rather_than_track_ids_or_locations():
    variant = {'windows': [{'cameras': {'B': {'eligible': [
        {'track_id': 9, 'observations': [{'frame': 22, 'peak': 3, 'location': {'u': 44.}},
                                       {'frame': 38, 'peak': 4, 'location': {'u': 45.}}]}]}}}]}
    assert endpoint_paths(variant, 'B') == {((22, 3), (38, 4))}
