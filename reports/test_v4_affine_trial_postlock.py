"""Unit checks for conservative, receipt-only track-count shortage classes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_v4_affine_trial_postlock import deficit_sides


def _result(counts):
    frames = [{'camera': side, 'frame': frame,
               'peaks': [{'status': 'ok', 'score': 5., 'flags': {'merged': False}} for _ in range(count)]}
              for side in ('A', 'B') for frame, count in enumerate(counts[side], 22)]
    return {'tracking': {'frames': frames, 'variants': [{'threshold': 5., 'tracking': {
                side: {'tracks': [{'track_id': i, 'observations': [[22, 0], [38, 0]],
                                   'stable': True, 'end_reason': 'end_of_window'} for i in range(nside + 1)]}
                for side, nside in (('A', 8), ('B', 7))}, 'windows': [{'cameras': {
                side: {'eligible': [{'track_id': i} for i in range(nside)]}
                for side, nside in (('A', 8), ('B', 7))}}]}]},
            'admission': {'complete_track_counts': [8, 7],
                          'selected_exposures': [{'frame_a': 22, 'frame_b': 22}, {'frame_a': 38, 'frame_b': 38}]}}


def _category(side_counts):
    result = _result(side_counts)
    return {row['side']: row['category'] for row in deficit_sides(8, result)}['B']


def test_distinguishes_endpoint_shortage():
    counts = {'A': [8] * 17, 'B': [8] * 17}
    counts['B'][0] = 7
    assert _category(counts) == 'below_n_at_endpoint'


def test_distinguishes_intermediate_detection_shortage():
    counts = {'A': [8] * 17, 'B': [8] * 17}
    counts['B'][8] = 7
    assert _category(counts) == 'below_n_only_inside_window'


def test_does_not_conflate_detection_count_with_track_completeness():
    counts = {'A': [8] * 17, 'B': [8] * 17}
    assert _category(counts) == 'at_least_n_every_frame'
