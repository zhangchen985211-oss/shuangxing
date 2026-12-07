"""Checks of process-time semantics and preserved tracking boundaries."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_motion_covariance_probe_20261203 as probe


def frame(i, xy):
    return {'frame': i, 'timestamp_s': 2.*i,
            'peaks': [] if xy is None else [probe.peak_from_chart(xy, np.eye(2)*4e-12)]}


def test_white_acceleration_no_measurement_substep_consistency():
    dt1, dt2, sigma = 1.5, 2.5, 3e-5
    transition = np.eye(4); transition[:2, 2:] = dt2*np.eye(2)
    q1 = probe.process_covariance(dt1, sigma, probe.ARMS[1])
    q2 = probe.process_covariance(dt2, sigma, probe.ARMS[1])
    full = probe.process_covariance(dt1+dt2, sigma, probe.ARMS[1])
    np.testing.assert_allclose(transition@q1@transition.T+q2, full, rtol=1e-14, atol=1e-22)


def test_reference_mapping_preserves_velocity_but_not_position_variance():
    old = probe.process_covariance(2., 3e-5, probe.ARMS[0])
    new = probe.process_covariance(2., 3e-5, probe.ARMS[1])
    assert np.linalg.matrix_rank(old) == 2 and np.linalg.matrix_rank(new) == 4
    np.testing.assert_allclose(new[2:, 2:], old[2:, 2:], rtol=1e-15)
    np.testing.assert_allclose(new[:2, 2:], old[:2, 2:], rtol=1e-15)
    np.testing.assert_allclose(new[:2, :2], old[:2, :2]*4/3, rtol=1e-15)
    assert np.linalg.eigvalsh(new).min() > 0


def test_chart_covariance_survives_bearing_conversion():
    xy = np.array([.07, -.03]); covariance = np.array([[4e-11, 1e-11], [1e-11, 6e-11]])
    det = probe.frozen._detection(0, probe.peak_from_chart(xy, covariance))
    np.testing.assert_allclose(det.xy, xy, rtol=1e-14)
    np.testing.assert_allclose(det.cov, covariance, rtol=1e-13, atol=1e-25)


@pytest.mark.parametrize('arm', probe.ARMS)
def test_future_changes_cannot_change_prefix_predictions(arm):
    frames = [frame(i, (.01+i*3e-5, -.01)) for i in range(9)]
    refs = [[i, 0] for i in range(9)]
    cfg = asdict(probe.frozen.TrackingConfig())
    before = probe.fixed_path_diagnostics(frames, refs, arm, cfg)
    changed = deepcopy(frames)
    changed[-1] = frame(8, (.015, -.006))
    after = probe.fixed_path_diagnostics(changed, refs, arm, cfg)
    assert before[:-1] == after[:-1]
    assert before[-1]['predicted_xy'] == after[-1]['predicted_xy']
    assert before[-1]['innovation_xy'] != after[-1]['innovation_xy']


def test_experimental_module_does_not_modify_frozen_tracker():
    original = probe.frozen._Track
    frames = [frame(i, (.01+i*3e-5, -.01)) for i in range(6)]
    before = probe.frozen.track_camera(frames, 5.)
    module = probe.private_tracker(probe.ARMS[1])
    module.track_camera(frames, 5.)
    assert probe.frozen._Track is original
    assert probe.frozen.track_camera(frames, 5.) == before


@pytest.mark.parametrize('arm', probe.ARMS)
def test_no_selected_endpoint_is_created_across_missing_measurement(arm):
    frames = [frame(i, None if i == 5 else (.01+i*3e-5, -.01)) for i in range(6)]
    module = probe.private_tracker(arm)
    result = module.track_camera(frames, 5.)
    assert module.select_original_tracks(result, frames, [0, 5])['eligible'] == []


def test_unknown_covariance_model_rejected():
    with pytest.raises(ValueError, match='Unknown'):
        probe.process_covariance(2., 3e-5, 'not-a-model')
