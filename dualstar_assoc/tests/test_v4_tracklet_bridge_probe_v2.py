from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from v4_tracklet_bridge_probe_v2 import apply_proposals, propose_bridges


def peak(x, y=0.0, variance=4e-12):
    bearing = np.array([x, y, 1.0])
    bearing /= np.linalg.norm(bearing)
    first = np.array([1.0, 0.0, 0.0]) - bearing[0] * bearing
    first /= np.linalg.norm(first)
    basis = np.column_stack((first, np.cross(bearing, first)))
    return {
        'status': 'ok',
        'score': 8.0,
        'flags': {'edge': False, 'saturated': False, 'merged': False},
        'location': {
            'bearing': bearing.tolist(),
            'tangent_basis': basis.tolist(),
            'covariance_tangent_rad2': [[variance, 0.0], [0.0, variance]],
        },
    }


def make_fixture():
    frames, before, after = [], [], []
    for frame_id in range(7):
        frames.append({
            'frame': frame_id,
            'timestamp_s': 2.0 * frame_id,
            'peaks': [peak(0.0001 * frame_id)],
        })
        if frame_id < 3:
            before.append([frame_id, 0])
        else:
            after.append([frame_id, 0])
    tracks = [
        {
            'track_id': 0,
            'observations': before,
            'stable': True,
            'max_consecutive_hits': len(before),
            'end_reason': 'miss_limit',
        },
        {
            'track_id': 1,
            'observations': after,
            'stable': True,
            'max_consecutive_hits': len(after),
            'end_reason': 'end_of_window',
        },
    ]
    return frames, {'tracks': tracks, 'events': []}


def apply_fixture(events):
    frames, one_side = make_fixture()
    one_side['events'] = deepcopy(events)
    all_frames = [{**frame, 'camera': side} for side in ('A', 'B') for frame in frames]
    pairs = [
        {
            'frame_a': frame_id,
            'frame_b': frame_id,
            'time_a_s': 2.0 * frame_id,
            'time_b_s': 2.0 * frame_id,
            'target_s': 2.0 * frame_id,
        }
        for frame_id in (0, 6)
    ]
    windows = [{'k': 2, 'duration_s': 12.0, 'pairs': pairs}]
    tracking = {
        'opaque_id': 'S0123',
        'frames': all_frames,
        'windows': windows,
        'variants': [{
            'threshold': 5.0,
            'tracking': {'A': deepcopy(one_side), 'B': deepcopy(one_side)},
        }],
    }
    cfg = {'tracking': {}, 'exposures': {'primary_duration_s': 12.0, 'f0': {'thresholds': [5.0]}}}
    return tracking, cfg


def test_v2_preserves_single_track_source_event_namespace():
    tracking, cfg = apply_fixture([{'kind': 'break', 'frame': 3, 'track_id': 0, 'reason': 'miss_limit'}])
    original = deepcopy(tracking)
    altered, maps, proposals = apply_proposals(tracking, cfg)

    assert tracking == original
    assert maps['A'] == maps['B'] == {0: 0, 1: 0}
    assert len(proposals['A']['links']) == len(proposals['B']['links']) == 1
    for side in ('A', 'B'):
        events = altered['variants'][0]['tracking'][side]['events']
        online = [event for event in events if event['kind'] == 'break']
        bridge = [event for event in events if event['kind'] == 'exploratory_bridge']
        assert online == [{
            'kind': 'break',
            'frame': 3,
            'reason': 'miss_limit',
            'event_origin': 'online_source',
            'source_track_id': 0,
            'derived_track_id': 0,
        }]
        assert bridge == [{
            'kind': 'exploratory_bridge',
            'frame': 3,
            'event_origin': 'offline_bridge',
            'derived_track_id': 0,
            'source_track_ids': [0, 1],
            'boundary_frames': [2, 3],
        }]


def test_v2_maps_multi_track_source_event_to_one_derived_track():
    tracking, cfg = apply_fixture([{
        'kind': 'assignment_review',
        'frame': 2,
        'track_ids': [0, 1],
        'peaks': [0],
    }])
    altered, _, _ = apply_proposals(tracking, cfg)

    for side in ('A', 'B'):
        [event] = [
            event for event in altered['variants'][0]['tracking'][side]['events']
            if event['kind'] == 'assignment_review'
        ]
        assert event['event_origin'] == 'online_source'
        assert event['source_track_ids'] == [0, 1]
        assert event['derived_track_ids'] == [0]
        assert 'track_ids' not in event


def test_v2_marks_bridge_event_as_offline_and_retains_both_source_ids():
    tracking, cfg = apply_fixture([])
    altered, _, _ = apply_proposals(tracking, cfg)

    for side in ('A', 'B'):
        [event] = [
            event for event in altered['variants'][0]['tracking'][side]['events']
            if event['kind'] == 'exploratory_bridge'
        ]
        assert event['event_origin'] == 'offline_bridge'
        assert event['derived_track_id'] == 0
        assert event['source_track_ids'] == [0, 1]
        assert event['boundary_frames'] == [2, 3]
