"""Test only the refusal diagnostic, with abstract labeled 2D points."""

from copy import deepcopy

import numpy as np
import pytest

import audit_v4_ua_bridge_refusals_20261130 as audit


def _label_fields():
    return {'time_s': np.arange(3, dtype=float), 'target_id': np.arange(101, 106),
            'visible_geometry': np.ones((3, 5), dtype=bool),
            'uv_px': np.repeat([[[0., 0.], [10., 0.], [20., 0.], [30., 0.], [40., 0.]]], 3, axis=0),
            'expected_e_on_sensor': np.full((3, 5), 40.), 'nearest_visible_px': np.full((3, 5), 10.)}


def _fixture():
    truth = {side: audit.truth_camera(_label_fields()) for side in audit.SIDES}
    frames, cameras, by_side = [], {}, {}

    def tr(tid, peak, indices, *, stable=True):
        return {'track_id': tid, 'observations': [[i, peak] for i in indices],
                'stable': stable, 'end_reason': 'end_of_window'}

    for side in audit.SIDES:
        for i in range(3):
            peaks = [{'status': 'ok', 'score': 7., 'flags': {'merged': False},
                      'location': {'u': float(j * 10), 'v': 0.}} for j in range(5)]
            if side == 'A' and i == 2:
                peaks[0]['score'] = 4.  # no official match
                peaks[1]['flags']['merged'] = True  # official match, not used by tracker
            frames.append({'camera': side, 'frame': i, 'timestamp_s': float(i), 'peaks': peaks})
        tracks = ([tr(0, 0, (0, 1)), tr(1, 1, (0, 1)), tr(2, 2, (0, 1)), tr(3, 2, (2,), stable=False),
                   tr(4, 3, (0, 2), stable=False), tr(5, 4, (0, 1, 2))] if side == 'A' else
                  [tr(j, j, (0, 1, 2)) for j in range(5)])
        eligible = [{'track_id': t['track_id']} for t in tracks if t['stable']
                    and [t['observations'][j][0] for j in (0, -1)] == [0, 2]]
        by_side[side] = {'tracks': tracks, 'events': []}
        cameras[side] = {'eligible': eligible}
    variant = {'threshold': 5., 'tracking': by_side, 'windows': [{'cameras': cameras}]}
    pairs = [{'frame_a': i, 'frame_b': i, 'time_a_s': float(i), 'time_b_s': float(i)} for i in (0, 2)]
    result = {'tracking': {'frames': frames, 'variants': [variant]}, 'prediction': None,
              'admission': {'admitted': False, 'selected_exposures': pairs,
                            'complete_track_counts': [1, 5], 'reasons': ['MISSING_OBSERVATION']}}
    row = {'opaque_id': 'S9001', 'n': 5, 'terminal': 'refused',
           'score': {'edges': {'TP': 0, 'FP': 0, 'FN': 5},
                     'losses': {'front_end': 4, 'admission': 1, 'association_misses': 0, 'extra_edges': 0}}}
    return row, result, truth


def test_disjoint_stage_partition_redacts_identities():
    got = audit.explain(*_fixture())
    assert got['first_loss_counts'] == dict.fromkeys(audit.STAGES, 1)
    missing, merged, split, unstable = got['front_end_failures']
    assert missing['sides']['A']['missing_endpoint_frames'] == merged['sides']['A']['merged_endpoint_frames'] == [2]
    assert split['sides']['A']['contiguous_observations_at_seam'] == [2, 1]
    assert split['sides']['A']['missing_or_overlap_frames_between_spans'] == 0
    assert not unstable['sides']['A']['front_end_stable']
    assert all(f'\'{k}\'' not in repr(got) for k in ('target_id', 'track_id', 'uv_px', 'location'))


def test_rejects_changed_frozen_accounting():
    row, result, truth = _fixture()
    row['score']['losses']['front_end'] -= 1
    with pytest.raises(ValueError, match='frozen loss accounting'):
        audit.explain(row, result, truth)


def test_unowned_observation_is_not_counted_as_split():
    row, result, truth = _fixture()
    source = deepcopy(result)
    tracks = source['tracking']['variants'][0]['tracking']['A']['tracks']
    tracks[:] = [t for t in tracks if t['track_id'] != 3]
    got = audit.explain(row, source, truth)['front_end_failures'][2]['sides']['A']
    assert got['kind'] == 'unowned_or_conflicting_endpoint'
    assert got['owners_at_endpoints'] == [1, 0]


def test_archive_does_not_parse_other_fields_and_checks_hash(tmp_path):
    path = tmp_path / 'fake_truth.npz'
    np.savez(path, **_label_fields(), private_unused=np.array([{}], dtype=object))
    assert audit._read_truth(path, audit.digest(path)).target_ids == frozenset(range(101, 106))
    with pytest.raises(ValueError, match='differs from locked scoring manifest'):
        audit._read_truth(path, '0' * 64)
