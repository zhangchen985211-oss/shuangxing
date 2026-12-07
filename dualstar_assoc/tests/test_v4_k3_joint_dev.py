"""Exercise observation binding, one shared fit, depth rejection and lock gates."""

from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

import run_v4_k3_joint_dev as run
from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_tracklets import _measurement
from test_v4_tracklets import CAMERA, measurement
from v4_k3_joint_artificial import make_fixture, shared_pose_witness
from v4_k3_joint_audit import audit_trace
from v4_k3_joint_sources import middle_document
from v4_candidate_artifacts import digest


def test_real_middle_changes_one_pose_under_joint_objective():
    assert shared_pose_witness(*make_fixture())['residual_calls'] > 6


def test_permutation_is_applied_within_all_epochs_without_reordering_endpoints():
    batch, mid, mapping, _, _ = make_fixture()
    n = len(mapping)
    obs = joint.attach_middle(batch, mid).observations(mapping)
    np.testing.assert_array_equal(obs.order_b, np.array([j + e*n for e in range(3) for j in mapping]))
    for geometry, old in ((obs.a, batch.rays_a), (obs.b, batch.rays_b)):
        for k in ('bearing', 'tangent', 'covariance', 'factor'):
            np.testing.assert_array_equal(getattr(geometry, k)[np.r_[0:n, 2*n:3*n]], getattr(old, k))


@pytest.mark.parametrize('mutate', [
    lambda d: d['exposure'].update(asdict(joint.ENDPOINTS[0])),
    lambda d: d['sides']['B'].pop(),
    lambda d: d['sides']['A'].reverse(),
    lambda d: d['sides']['B'][0].update(peak=d['sides']['B'][1]['peak']),
    lambda d: d.update(k2_input_sha256='8'*64),
    lambda d: d['sides']['A'][0].update(covariance=[[1., 2.], [2., 1.]]),
])
def test_no_endpoint_reuse_missing_middle_reordering_or_invalid_covariance(mutate):
    b, d, *_ = make_fixture()
    mutate(d)
    with pytest.raises(ValueError):
        joint.attach_middle(b, d)


def test_true_midframe_provenance_is_rebuilt_and_missing_not_filled():
    b, _, *_ = make_fixture()
    rows, tracking, frames = {}, {}, []
    for side, ids in (('A', b.ids_a), ('B', b.ids_b)):
        originals = []
        for f in (22, 30, 38):
            frame = {'camera': side, 'frame': f, 'timestamp_s': 2.*f,
                     'peaks': [measurement(12.+i, 18.+f*.1, 1.) for i in range(len(ids))]}
            frames.append(frame)
            if f != 30:
                originals.append([{'frame': f, 'peak': i, 'timestamp_s': 2.*f,
                                   **_measurement(p, CAMERA, np.linalg.inv(CAMERA.intrinsics))[-1]}
                                  for i, p in enumerate(frame['peaks'])])
        rows[f'original_observations_{side.lower()}'] = originals
        tracking[side] = {'tracks': [{'track_id': tid, 'stable': True, 'observations': [[f, i] for f in (22, 30, 38)]}
                                     for i, tid in enumerate(ids)]}
    b = replace(b, raw_receipt_json=canonical_json({'quality_flags': rows}))
    source = {'opaque_id': b.scene_id, 'variants': [{'threshold': 5., 'tracking': tracking}], 'frames': frames}
    doc, missing = middle_document(b, source, CAMERA)
    origin = next(f for f in frames if f['camera'] == 'A' and f['frame'] == 30)['peaks'][0]
    expected = _measurement(origin, CAMERA, np.linalg.inv(CAMERA.intrinsics))[-1]
    assert doc['sides']['A'][0]['source_measurement_sha256'] == sha256(canonical_json(expected)).hexdigest()
    assert missing == {'A': [], 'B': []}
    bad = deepcopy(source)
    next(f for f in bad['frames'] if f['frame'] == 30)['timestamp_s'] = 44.
    with pytest.raises(ValueError, match='off-grid'):
        middle_document(b, bad, CAMERA)
    bad = deepcopy(source)
    bad['variants'][0]['tracking']['B']['tracks'][1]['observations'][0][1] = 0
    with pytest.raises(ValueError, match='Endpoint provenance'):
        middle_document(b, bad, CAMERA)
    tracking['B']['tracks'][0]['observations'].pop(1)
    assert middle_document(b, source, CAMERA) == (None, {'A': [], 'B': [b.ids_b[0]]})


def test_k3_feasibility_rejects_middle_only_negative_depth(monkeypatch):
    b, doc, mapping, R, t = make_fixture(reversed_middle=True)
    j = joint.attach_middle(b, doc)
    assert joint.v1._evaluate(R, t, b.observations(mapping))[1]
    _, _, _, depth = joint.v1.check_positive_depth(R, t, j.observations(mapping))
    assert depth['positive_depth'] is False
    info = {'timed_out': False, 'linear': {'rank': 8}, 'five_point_subsets': 1, 'five_point_roots': 0,
            'virtual_cameras': [{'subset': [0, 1, 2, 3, 4]}]}
    monkeypatch.setattr(joint.control.base, 'pose_seeds', lambda *_a, **_k: ([(R, t, 'synthetic')], info))
    traced = []

    def endpoint(r, t, observations, _source, _stop, _attempt):
        assert observations.m == 3*len(mapping)
        assert not joint.v1._evaluate(r, t, observations)[1]
        return None

    monkeypatch.setattr(joint.control, '_refine', endpoint)
    diag = {'mapping_seeds': [], 'refinement_attempts': 0, 'refinement_errors': 0}
    assert joint.fit_mapping(j, mapping, 1., float('inf'), diag, traced) is None
    seed = traced[0]['seeds'][0]
    assert seed['initial']['depth']['positive_depth'] and not seed['fit_initial']['depth']['positive_depth']
    assert traced[0]['retained'] is None


@pytest.fixture(scope='module')
def compared():
    batch, mid, *_ = make_fixture()
    b = joint.attach_middle(batch, mid)
    p2, c2, t2 = joint.control.solve(batch)
    p3, c3, t3 = joint.solve(b)
    return b, p3, t3, {'prediction': p2, 'mapping_traces': t2}, c2, c3


def test_complete_identical_beam_seed_pool_and_audited_budget(compared):
    b, p, trace, ref, old, new = compared
    assert old == new and len(old) == 720
    proof = audit_trace(b, p, trace, ref)
    assert proof['finished'] == proof['attempts'] == 128 and proof['numeric_errors'] == 0
    assert p['input_hash'] == b.input_hash and p['input_hash'] != b.k2.input_hash


def test_seed_change_or_endpoint_depth_tampering_cannot_pass(compared):
    b, pred, trace, ref, *_ = compared
    bad = deepcopy(trace)
    bad[0]['seeds'][0]['initial']['J'] += 1.
    with pytest.raises(ValueError, match='seed or its ranking changed'):
        audit_trace(b, pred, bad, ref)
    bad = deepcopy(trace)
    selected = next(s['refinement']['endpoint'] for s in bad[0]['seeds'] if s['refinement'])
    selected['depth']['positive_depth'] = not selected['depth']['positive_depth']
    with pytest.raises(ValueError, match='depth witness did not replay'):
        audit_trace(b, pred, bad, ref)


def test_equal_fit_cost_ties_use_lexicographic_mapping():
    assert [r[1] for r in joint.ordered_fits([(3., (2, 1, 0), {}), (3., (0, 2, 1), {})])] == [(0, 2, 1), (2, 1, 0)]


def test_wrong_or_unlocked_controls_block_k3(tmp_path, monkeypatch):
    c = SimpleNamespace(key='v4_train_control/S1002', batch=object())
    monkeypatch.setattr(run, 'RUN', tmp_path)
    reg = tmp_path / 'reg.json'
    reg.write_text('{}')
    monkeypatch.setattr(run, 'REG', reg)
    monkeypatch.setattr(run, 'collect_arm', lambda *_: ({c.key: ({'status': 'worker_error'}, None, {})}, {}))
    refs = {c.key: ({'status': 'candidate'}, None)}
    with pytest.raises(ValueError, match='K=3 arm must not start'):
        run.control_document([c], {}, refs, {}, digest(reg))
    with pytest.raises(FileNotFoundError):
        run.verify_parity([c], {}, refs, {}, digest(reg))


def test_labels_unreachable_without_complete_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'RUN', tmp_path)
    monkeypatch.setattr(run, 'labels_for', lambda *_: pytest.fail('Labels reached before paired lock'))
    with pytest.raises(FileNotFoundError):
        run.evaluate([], {}, {})
    lock = tmp_path / run.LOCK
    lock.write_text('{}')
    monkeypatch.setattr(run, 'pair_document', lambda *_: ({'expected': 1}, {}))
    with pytest.raises(ValueError, match='changed paired prediction lock'):
        run.evaluate([], {}, {})


def test_missing_middle_not_filled_or_used_to_refuse_k2():
    c = SimpleNamespace(batch=object())
    assert run.skipped(c, run.CONTROL, None) is None
    assert run.skipped(c, run.VARIANT, None) == 'missing_middle'
    c.batch = None
    assert run.skipped(c, run.CONTROL, None) == run.skipped(c, run.VARIANT, None) == 'not_admitted'
