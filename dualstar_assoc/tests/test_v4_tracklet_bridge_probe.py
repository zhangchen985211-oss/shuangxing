from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from v4_tracklet_bridge_probe import apply_proposals, propose_bridges


def peak(x, y=0., variance=4e-12):
    bearing = np.array([x, y, 1.])
    bearing /= np.linalg.norm(bearing)
    first = np.array([1., 0., 0.]) - bearing[0] * bearing
    first /= np.linalg.norm(first)
    basis = np.column_stack((first, np.cross(bearing, first)))
    return {'status': 'ok', 'score': 8., 'flags': {'edge': False, 'saturated': False, 'merged': False},
            'location': {'bearing': bearing.tolist(), 'tangent_basis': basis.tolist(),
                         'covariance_tangent_rad2': [[variance, 0.], [0., variance]]}}


def make_fixture(*, alternate=False, split_frame=3):
    frames, before, after = [], [], []
    other = []
    for frame_id in range(7):
        x = 0.0001 * frame_id
        detections = [peak(x)]
        if alternate and frame_id >= split_frame:
            detections.append(peak(x + 1e-8))
        frames.append({'frame': frame_id, 'timestamp_s': 2. * frame_id, 'peaks': detections})
        if frame_id < split_frame:
            before.append([frame_id, 0])
        else:
            after.append([frame_id, 0])
            if alternate:
                other.append([frame_id, 1])
    tracks = [
        {'track_id': 0, 'observations': before, 'stable': True, 'max_consecutive_hits': len(before),
         'end_reason': 'miss_limit'},
        {'track_id': 1, 'observations': after, 'stable': True, 'max_consecutive_hits': len(after),
         'end_reason': 'end_of_window'},
    ]
    if alternate:
        tracks.append({'track_id': 2, 'observations': other, 'stable': True, 'max_consecutive_hits': len(other),
                       'end_reason': 'end_of_window'})
    return frames, {'tracks': tracks, 'events': []}


def test_unique_adjacent_segments_are_proposed_using_only_original_references():
    frames, tracking = make_fixture()
    original = deepcopy(tracking)
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert len(result['links']) == 1
    link = result['links'][0]
    assert (link['before_track_id'], link['after_track_id']) == (0, 1)
    assert link['observations'] == tracking['tracks'][0]['observations'] + tracking['tracks'][1]['observations']
    assert link['support_counts'] == [3, 4]
    assert tracking == original  # a proposal is not an implicit edit to the frozen tracks


def test_competing_public_peaks_reject_the_bridge():
    frames, tracking = make_fixture(alternate=True)
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['angular_competition_or_incompatibility'] == 2


def test_ambiguity_event_at_the_join_is_a_hard_refusal():
    frames, tracking = make_fixture()
    tracking['events'] = [{'kind': 'ambiguous_assignment', 'frame': 3, 'track_ids': [0, 2], 'peaks': [0, 1]}]
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['boundary_ambiguity_or_merge'] == 1


def test_incompatible_motion_refuses_even_unique_endpoint_localizations():
    frames, tracking = make_fixture()
    for frame_id in range(3, 7):
        frames[frame_id]['peaks'][0] = peak(0.002 + 0.0001 * (frame_id - 3))
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['incompatible_motion'] == 1


def test_nonadjacent_fragments_and_noncontinuous_support_are_not_bridged():
    frames, tracking = make_fixture(split_frame=4)
    tracking['tracks'][0]['observations'].remove([3, 0])
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['gap_or_overlap'] == 1

    frames, tracking = make_fixture()
    tracking['tracks'][0]['observations'].remove([1, 0])
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['insufficient_contiguous_support'] == 1


def test_duplicate_source_peak_reference_is_invalid():
    frames, tracking = make_fixture()
    tracking['tracks'][1]['observations'][0] = [0, 0]
    with pytest.raises(ValueError, match='more than one track'):
        propose_bridges(frames, tracking, 5., [0, 6])


def test_missing_selected_endpoint_is_not_fabricated():
    frames, tracking = make_fixture()
    tracking['tracks'][1]['observations'].pop()
    assert propose_bridges(frames, tracking, 5., [0, 6])['links'] == []


def test_explicit_ambiguous_break_is_not_bridged_even_if_motion_is_smooth():
    frames, tracking = make_fixture()
    tracking['tracks'][0]['end_reason'] = 'ambiguous_assignment'
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['explicit_ambiguous_or_merged_break'] == 1


def test_suspected_merge_during_support_blocks_bridging():
    frames, tracking = make_fixture()
    tracking['events'] = [{'kind': 'suspected_merge', 'frame': 4, 'peak': 5}]
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['boundary_ambiguity_or_merge'] == 1


def test_merged_localization_at_seam_blocks_bridging():
    frames, tracking = make_fixture()
    # The frozen left track cannot reference a merged peak. Place an unrelated
    # merged response next to the seam; it still makes the seam unsafe.
    frames[3]['peaks'].append(peak(.01))
    frames[3]['peaks'][1]['flags']['merged'] = True
    result = propose_bridges(frames, tracking, 5., [0, 6])
    assert result['links'] == []
    assert result['rejected_pairs']['merged_seam_detection'] == 1


def test_materialization_keeps_originals_and_does_not_duplicate_source_references():
    frames, one_side = make_fixture()
    all_frames = [{**f, 'camera': side} for side in ('A', 'B') for f in frames]
    pairs = [{'frame_a': i, 'frame_b': i, 'time_a_s': 2.*i, 'time_b_s': 2.*i, 'target_s': 2.*i}
             for i in (0, 6)]
    windows = [{'k': 2, 'duration_s': 12., 'pairs': pairs}]
    tracking = {'opaque_id': 'S0123', 'frames': all_frames, 'windows': windows,
                'variants': [{'threshold': 5., 'tracking': {'A': deepcopy(one_side), 'B': deepcopy(one_side)}}]}
    cfg = {'tracking': {}, 'exposures': {'primary_duration_s': 12., 'f0': {'thresholds': [5.]}}}
    before = deepcopy(tracking)
    altered, maps, links = apply_proposals(tracking, cfg)
    assert tracking == before
    assert maps == {'A': {0: 0, 1: 0}, 'B': {0: 0, 1: 0}}
    for side in ('A', 'B'):
        [track] = altered['variants'][0]['tracking'][side]['tracks']
        assert track['observations'] == [[i, 0] for i in range(7)]
        assert track['max_consecutive_hits'] == 7
        assert len(links[side]['links']) == 1
        assert len(altered['variants'][0]['windows'][0]['cameras'][side]['eligible']) == 1


def test_hypothetical_invisible_identity_swap_has_the_same_public_proposal():
    frames, tracking = make_fixture()
    proposal = propose_bridges(frames, tracking, 5., [0, 6])
    # An unobserved swap of identity at the seam leaves this exact public input
    # unchanged. The same result is possible for both underlying explanations.
    assert proposal == propose_bridges(deepcopy(frames), deepcopy(tracking), 5., [0, 6])
    assert len(proposal['links']) == 1
