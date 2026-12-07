"""Offline camera-window rollback using public endpoint-reference retention.

Track both intact measurement streams with the same frozen WA tracker. Use
the refined stream only when every complete baseline endpoint-reference pair
also occurs in a complete refined track. Otherwise roll back the entire
camera window, including its coordinates and all uncertainty/provenance.

This is a structural regression guard, not an identity verifier. Empty
baseline endpoint sets impose no constraint. Future frames affect selection,
so this module is explicitly an offline window method, never a causal tracker.
No positions, observations, covariance matrices or track paths are invented.
"""

from copy import deepcopy
from dataclasses import asdict
import math
import time

from dualstar.f0_tracking import TrackingConfig
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker


def configuration():
    return {'name': 'offline_whole_camera_window_endpoint_reference_guard_v1',
            'tracker': ARMS[1], 'tracking': asdict(TrackingConfig()), 'threshold': 5.,
            'selection': 'refined_if_all_baseline_complete_endpoint_reference_paths_retained_else_baseline',
            'decision_scope': 'entire_camera_window; no_frame_peak_or_covariance_mixing',
            'empty_baseline_endpoint_set': 'no_constraint; report_explicitly',
            'selected_exposures': 'original_observations_only', 'new_measurements': False,
            'causal': False, 'identity_correctness_guarantee': False,
            'covariance': 'exactly_from_the_selected_existing_stream; no_recalibration'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_streams(baseline, refined, selected_frames):
    _require(isinstance(baseline, list) and baseline and len(baseline) == len(refined), 'Unequal or empty streams')
    _require(isinstance(selected_frames, list) and len(selected_frames) in (2, 3)
             and all(type(i) is int and i >= 0 for i in selected_frames)
             and all(a < b for a, b in zip(selected_frames, selected_frames[1:])), 'Invalid selected exposures')
    previous_frame, previous_time = None, None
    for old, new in zip(baseline, refined, strict=True):
        _require({k: v for k, v in old.items() if k != 'peaks'}
                 == {k: v for k, v in new.items() if k != 'peaks'}, 'Frame metadata differs')
        index, timestamp = old['frame'], old['timestamp_s']
        _require(type(index) is int and index >= 0 and type(timestamp) in (int, float) and math.isfinite(timestamp),
                 'Invalid frame or time')
        _require(previous_frame is None or (index == previous_frame+1 and timestamp > previous_time),
                 'Frames must be consecutive with strictly increasing times')
        previous_frame, previous_time = index, timestamp
        _require(len(old['peaks']) == len(new['peaks']), 'Detection count differs')
        for a, b in zip(old['peaks'], new['peaks'], strict=True):
            _require({k: v for k, v in a.items() if k != 'location'}
                     == {k: v for k, v in b.items() if k != 'location'}, 'Nonlocation peak provenance differs')
    _require(set(selected_frames) <= {f['frame'] for f in baseline}, 'Selected exposure is missing')


def complete_paths(tracking, selected_frames):
    paths = set()
    used = set()
    for track in tracking['tracks']:
        refs = track['observations']
        _require(type(track['stable']) is bool and isinstance(refs, list) and refs, 'Invalid track')
        _require(all(isinstance(r, list) and len(r) == 2 and all(type(i) is int and i >= 0 for i in r) for r in refs),
                 'Invalid detection reference')
        _require(all(a[0] < b[0] for a, b in zip(refs, refs[1:])), 'Track observations are not monotonic')
        _require(not used.intersection(map(tuple, refs)), 'One observation occurs in multiple tracks')
        used.update(map(tuple, refs))
        mapping = dict(refs)
        if track['stable'] and set(selected_frames) <= mapping.keys():
            paths.add(tuple((f, mapping[f]) for f in selected_frames))
    return paths


def select_stream(baseline_tracking, refined_tracking, selected_frames):
    before = complete_paths(baseline_tracking, selected_frames)
    after = complete_paths(refined_tracking, selected_frames)
    lost = before - after
    source = 'baseline' if lost else 'refined'
    receipt = {'selected_source': source, 'rolled_back': bool(lost),
               'baseline_complete_reference_paths': [list(map(list, p)) for p in sorted(before)],
               'refined_complete_reference_paths': [list(map(list, p)) for p in sorted(after)],
               'lost_baseline_reference_paths': [list(map(list, p)) for p in sorted(lost)],
               'guard_has_baseline_constraints': bool(before),
               'whole_window_selection': True, 'identity_labels_used': False}
    return source, receipt


def compare_streams(baseline_frames, refined_frames, selected_frames, *, deadline=None):
    validate_streams(baseline_frames, refined_frames, selected_frames)
    tracker = private_tracker(ARMS[1])
    cfg = tracker.TrackingConfig(**configuration()['tracking'])
    predictions = {}
    for source, frames in (('baseline', baseline_frames), ('refined', refined_frames)):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Temporal guard deadline exceeded')
        tracking = tracker.track_camera(frames, 5., cfg)
        predictions[source] = {'source': source, 'tracking': tracking}
    source, receipt = select_stream(predictions['baseline']['tracking'], predictions['refined']['tracking'], selected_frames)
    predictions['guarded'] = {**deepcopy(predictions[source]), 'guard_receipt': receipt}
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('Temporal guard deadline exceeded')
    return predictions
