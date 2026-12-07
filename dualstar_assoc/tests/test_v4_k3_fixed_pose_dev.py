"""Artificial tests for the fixed-pose K=3 diagnostic; no experimental inputs."""

import json
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

import run_v4_k3_fixed_pose_dev as run
from dualstar.geometry.essential import essential_from_pose, tangent_basis
from dualstar.geometry.objective_v2 import CovariantRays, objective_v2
from dualstar.io.v4_candidate import CandidateBatch
from dualstar.io.v4_reader import ExposurePair
from test_v4_tracklets import CAMERA, measurement
from v4_candidate_artifacts import digest


def rays(points):
    bearing = points / np.linalg.norm(points, axis=1, keepdims=True)
    return CovariantRays(bearing, tangent_basis(bearing), np.broadcast_to(np.eye(2)*1e-10, (len(points), 2, 2)))


def fixture():
    xy = np.array([[-.4, -.2], [-.2, .3], [0., -.35], [.15, .2], [.32, -.1], [.45, .35]])
    pa = np.column_stack((xy, np.full(len(xy), 5.)))
    R, t = np.eye(3), np.array([1., 0., 0.])
    pb = pa + t
    a0, b0 = rays(pa), rays(pb)
    a1, b1 = rays(pa * [1., 1.003, 1.05]), rays(pb * [1., .997, 1.05])
    a2, b2 = rays(pa * [1., 1., .95]), rays(pb * [1., 1., .95])
    ids = tuple(range(len(pa)))
    batch = CandidateBatch('S1001', 'a'*64, (ExposurePair(44., 22, 22, 44., 44.), ExposurePair(76., 38, 38, 76., 76.)),
                           ids, ids, run.concatenate_rays([a0, a2]), run.concatenate_rays([b0, b2]), b'{}')
    j2 = objective_v2(essential_from_pose(R, t), batch.observations(ids)).J
    return batch, {'A': a1, 'B': b1}, {'mapping_columns': list(ids), 'pose': {'R': R.tolist(), 't': t.tolist()}, 'J': j2}


def test_frozen_pose_objective_adds_original_middle_without_refitting():
    batch, middle, candidate = fixture()
    row = run.measure(candidate, batch, middle)
    assert row['J2'] == pytest.approx(candidate['J'], abs=1e-12)
    assert row['epochs']['60']['J'] > 0
    assert row['J3_fixed'] == pytest.approx(row['J2'] + row['epochs']['60']['J'], rel=1e-12, abs=1e-12)
    assert row['positive_depth_k2_joint'] and row['positive_depth_k3_joint']
    assert row['epochs']['60']['J_per_pair'] == row['epochs']['60']['J'] / len(batch.ids_a)


def test_missing_middle_preserves_k2_but_cannot_be_a_k3_candidate():
    batch, _, candidate = fixture()
    row = run.measure(candidate, batch, None)
    assert row['J3_fixed'] is row['positive_depth_k3_joint'] is None
    assert set(row['epochs']) == {'44', '76'}
    assert run.ordering([row], 'k3_fixed', len(batch.ids_a))['winner'] is None


def tracks_fixture():
    batch, _, _ = fixture()
    tracks = {side: {'tracks': [{'track_id': i, 'stable': True, 'observations': [[30, len(batch.ids_a)-1-i]]}
                               for i in batch.ids_a]} for side in ('A', 'B')}
    frames = [{'camera': side, 'frame': 30, 'timestamp_s': 60., 'peaks': [measurement(12.+i, 18.+i, 1.)
               for i in batch.ids_a]} for side in ('A', 'B')]
    return run.FrozenCase(batch.scene_id, 6, batch, {}, {'opaque_id': batch.scene_id, 'frames': frames,
             'variants': [{'threshold': 5., 'tracking': tracks}]}, CAMERA, {})


def test_middle_uses_actual_track_references_in_batch_column_order():
    case = tracks_fixture()
    rays, missing, refs = run.middle_rays(case)
    assert set(rays) == {'A', 'B'} and missing == {'A': [], 'B': []}
    assert [r['peak'] for r in refs['A']] == [5, 4, 3, 2, 1, 0]
    np.testing.assert_allclose(rays['A'].bearing[0], case.tracking['frames'][0]['peaks'][5]['location']['bearing'])


def test_missing_track_and_timestamp_are_not_filled():
    case = tracks_fixture()
    case.tracks['B'][2]['observations'].clear()
    rays, missing, refs = run.middle_rays(case)
    assert set(rays) == {'A'} and missing == {'A': [], 'B': [2]} and len(refs['B']) == 5
    case.tracking['frames'][1]['timestamp_s'] += .02
    with pytest.raises(ValueError, match='off-grid'):
        run.middle_rays(case)


def test_selection_uses_joint_positive_depth_and_deterministic_ties():
    rows = [{'mapping_columns': list(p), 'J2': 1., 'J3_fixed': 5., 'positive_depth_k3_joint': True,
             'epochs': {'60': {'J': 4.}}} for p in permutations(range(3))]
    rows[0].update(J3_fixed=1., positive_depth_k3_joint=False)
    rows.reverse()
    assert run.ordering(rows, 'k2', 3)['winner'] == [0, 1, 2]
    assert run.ordering(rows, 'k3_fixed', 3)['winner'] == [0, 2, 1]
    assert run.ordering(rows, 'mid_only', 3)['eligible'] == 5
    assert run.ordering(rows, 'k3_fixed', 3)['top2_gap_per_pair'] == 0.


def test_missing_or_tampered_lock_blocks_labels(tmp_path, monkeypatch):
    reg = tmp_path / 'registration.json'
    reg.write_text('{}')
    monkeypatch.setattr(run, 'RUN', tmp_path)
    monkeypatch.setattr(run, 'REG', reg)
    monkeypatch.setattr(run, 'probe', lambda case: {'opaque_id': case.sid, 'value': 1})
    monkeypatch.setattr(run, 'pinned_document', lambda *_: pytest.fail('Labels reached with no verified fixed-pose lock'))
    case = SimpleNamespace(sid='S1001')
    with pytest.raises(FileNotFoundError):
        run.evaluate([case])
    row = tmp_path / 'S1001.json'
    row.write_text('{"opaque_id":"S1001","value":1}')
    lock = tmp_path / run.LOCK
    lock.write_text(json.dumps({'roster': ['S1001'], 'registration_sha256': digest(reg),
                                'files_sha256': {'S1001.json': digest(row)}}))
    assert run.verify_lock([case])[0] == digest(lock)
    row.write_text('{"opaque_id":"S1001","value":2}')
    with pytest.raises(ValueError, match='Artifact hash mismatch'):
        run.evaluate([case])
