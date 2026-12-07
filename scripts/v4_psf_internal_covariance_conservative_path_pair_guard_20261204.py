"""Conservative whole-window guard for internal covariance weighting.

The candidate keeps the frozen ambiguity-set rule and adds two label-free
structural checks: every stable refined endpoint-reference path must remain in
the effective result, and the total number of within-track observation pairs
must not decrease. This module is diagnostic and is not production wiring.
"""

import numpy as np


def _complete_endpoint_paths(tracking, selected_frames):
    paths = set()
    for track in tracking['tracks']:
        observations = dict(track['observations'])
        if track['stable'] and all(frame in observations for frame in selected_frames):
            paths.add(tuple((frame, observations[frame]) for frame in selected_frames))
    return paths


def _pair_count(tracking):
    return sum(len(track['observations']) * (len(track['observations']) - 1) // 2
               for track in tracking['tracks'])


def track_camera_window_guard(refined_frames, effective_frames, threshold, cfg, module):
    """Select one complete-window result using prediction-only structure."""
    if len(refined_frames) != len(effective_frames) or not refined_frames:
        raise ValueError('Refined and effective streams must have equal nonzero length')
    refined = module.track_camera(refined_frames, threshold, cfg)
    effective = module.track_camera(effective_frames, threshold, cfg)
    refined_ambiguity_frames = sorted(
        event['frame'] for event in refined['events']
        if event['kind'] == 'ambiguous_assignment')
    effective_ambiguity_frames = sorted(
        event['frame'] for event in effective['events']
        if event['kind'] == 'ambiguous_assignment')
    selected_frames = [refined_frames[0]['frame'], refined_frames[-1]['frame']]
    refined_paths = _complete_endpoint_paths(refined, selected_frames)
    effective_paths = _complete_endpoint_paths(effective, selected_frames)
    ambiguity_subset = set(effective_ambiguity_frames) <= set(refined_ambiguity_frames)
    endpoint_path_retention = refined_paths <= effective_paths
    refined_pairs = _pair_count(refined)
    effective_pairs = _pair_count(effective)
    pair_count_non_decrease = effective_pairs >= refined_pairs
    use_effective = (
        ambiguity_subset and endpoint_path_retention and pair_count_non_decrease)
    receipt = {
        'selection_scope': 'complete_camera_window',
        'selected_source': 'effective' if use_effective else 'refined',
        'effective_ambiguity_frames': effective_ambiguity_frames,
        'refined_ambiguity_frames': refined_ambiguity_frames,
        'introduced_ambiguity_frames': sorted(
            set(effective_ambiguity_frames) - set(refined_ambiguity_frames)),
        'ambiguity_subset_passed': ambiguity_subset,
        'selected_endpoint_frames': selected_frames,
        'refined_complete_endpoint_path_count': len(refined_paths),
        'effective_complete_endpoint_path_count': len(effective_paths),
        'refined_paths_retained': endpoint_path_retention,
        'refined_track_pair_count': refined_pairs,
        'effective_track_pair_count': effective_pairs,
        'track_pair_count_non_decrease': pair_count_non_decrease,
        'label_free': True,
    }
    return {
        'tracking': effective if use_effective else refined,
        'raw_effective_tracking': effective,
        'refined_tracking': refined,
        'selection_receipt': receipt,
    }
