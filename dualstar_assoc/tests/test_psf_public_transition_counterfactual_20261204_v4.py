"""Public transition-mask and covariance intervention boundary tests."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from v4_psf_public_transition_counterfactual_20261204_v4 import (
    augment_frames, configuration, support_by_reference, transition_observations,
)


def _location(u, v, covariance):
    return {'u': float(u), 'v': float(v), 'bearing': [0., 0., 1.],
            'tangent_basis': [[1., 0.], [0., 1.], [0., 0.]],
            'covariance_px2': covariance,
            'covariance_tangent_rad2': covariance,
            'residual_rms_adu': 1.}


def _peak(u, v, covariance):
    return {'status': 'ok', 'score': 9., 'flags': {'edge': False, 'saturated': False,
                                                   'merged': False},
            'location': _location(u, v, covariance)}


def _frames():
    base, refined, receipts = [], [], []
    for frame in range(1, 6):
        old_peak = _peak(10. + frame, 20., [[1., .2], [.2, 2.]])
        new_peak = deepcopy(old_peak)
        if frame in (2, 4):
            new_peak['location']['u'] += 1.
            new_peak['location']['v'] += 2.
        metadata = {'camera': 'A', 'frame': frame, 'timestamp_s': float(frame)}
        base.append({**metadata, 'peaks': [old_peak]})
        refined.append({**metadata, 'peaks': [new_peak]})
        receipts.append({'camera': 'A', 'frame': frame, 'attempts': [
            {'accepted': frame in (2, 4), 'peak_indices': [0]},
        ]})
    return base, refined, receipts


def test_support_map_defaults_unattempted_detections_to_fallback():
    base, refined, receipts = _frames()
    receipts[0]['attempts'] = []
    status = support_by_reference(receipts, refined)
    assert status['A', 1, 0] is False
    assert status['A', 2, 0] is True
    assert status['A', 4, 0] is True
    assert len(status) == 5


def test_transition_mask_uses_only_consecutive_observations_and_supported_side():
    _, refined, receipts = _frames()
    status = support_by_reference(receipts, refined)
    frame_times = {(frame['camera'], frame['frame']): frame['timestamp_s']
                   for frame in refined}
    tracking = {'variants': [{'tracking': {
        'A': {'tracks': [{'track_id': 7, 'observations': [[1, 0], [2, 0], [3, 0], [5, 0]]}]},
        'B': {'tracks': []},
    }}]}
    selected, transitions = transition_observations(tracking, status, frame_times)
    assert selected == {('A', 2, 0)}
    assert len(transitions) == 2
    assert transitions[0]['left_supported'] is False
    assert transitions[0]['right_supported'] is True
    assert transitions[0]['augmented_ref'] == [2, 0]
    assert transitions[1]['left_supported'] is True
    assert transitions[1]['right_supported'] is False
    assert transitions[1]['augmented_ref'] == [2, 0]
    assert transitions[0]['delta_t_s'] == transitions[1]['delta_t_s'] == 1.


def test_transition_mask_rejects_nonincreasing_adjacent_timestamps():
    _, refined, receipts = _frames()
    status = support_by_reference(receipts, refined)
    frame_times = {(frame['camera'], frame['frame']): frame['timestamp_s']
                   for frame in refined}
    frame_times['A', 2] = frame_times['A', 1]
    tracking = {'variants': [{'tracking': {
        'A': {'tracks': [{'track_id': 7, 'observations': [[1, 0], [2, 0]]}]},
        'B': {'tracks': []},
    }}]}
    with pytest.raises(ValueError, match='timestamps must increase'):
        transition_observations(tracking, status, frame_times)


def test_covariance_is_added_only_to_selected_supported_reference_without_mutation():
    base, refined, _ = _frames()
    before_base, before_refined = deepcopy(base), deepcopy(refined)
    output, receipts = augment_frames(base, refined, {('A', 2, 0)}, np.eye(3))
    assert base == before_base and refined == before_refined
    assert output[0] == refined[0] and output[2:] == refined[2:]
    np.testing.assert_allclose(output[1]['peaks'][0]['location']['covariance_px2'],
                               [[2., 2.2], [2.2, 6.]], rtol=0, atol=1e-14)
    assert output[1]['peaks'][0]['location']['u'] == refined[1]['peaks'][0]['location']['u']
    assert len(receipts) == 1 and receipts[0]['frame'] == 2
    cfg = configuration()
    assert cfg['transition_path'] == 'locked_original_WA_track_observations'
    assert 'strictly_increasing_timestamps' in cfg['transition_definition']
    assert cfg['admission_receipts'] == 'reuse_locked_baseline_and_refined_admissions; recompute_candidate_admission'
    assert cfg['strict_measurement_scope'] == 'all_non_null_locations; null_location_detections_counted_separately_and_not_sent_to_measurement'
    assert cfg['labels_or_true_identity_used'] is False
    assert cfg['image_pixels_read'] is False
    assert cfg['coverage_guarantee'] is False


def test_invalid_or_overlapping_fit_receipts_are_rejected():
    _, refined, receipts = _frames()
    duplicated = deepcopy(receipts)
    duplicated[1]['attempts'].append({'accepted': False, 'peak_indices': [0]})
    with pytest.raises(ValueError, match='multiple fit attempts'):
        support_by_reference(duplicated, refined)

    status = support_by_reference(receipts, refined)
    broken = {'variants': [{'tracking': {'A': {'tracks': [
        {'track_id': 1, 'observations': [[99, 0]]},
    ]}, 'B': {'tracks': []}}}]}
    with pytest.raises(ValueError, match='lacks a fit receipt'):
        transition_observations(broken, status, {})
