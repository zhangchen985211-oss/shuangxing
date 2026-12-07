"""Regression checks for the four public-only development arms."""

from copy import deepcopy
from dataclasses import replace
from itertools import permutations
import time

import numpy as np
import pytest

from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.baselines import g0_v4_rank as rank
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_tracklets import _measurement
from test_v4_tracklets import CAMERA, measurement
from v4_k3_joint_artificial import make_fixture
from v4_k3_joint_sources import middle_document as previous_middle_document
import v4_fresh_dev_arms as arms
import run_v4_fresh_dev_arms_20261123 as runner


def synthetic_tracking():
    batch, _, *_ = make_fixture()
    flags, tracking, frames = {}, {}, []
    for side, ids in (('A', batch.ids_a), ('B', batch.ids_b)):
        originals = []
        for frame_id in (22, 30, 38):
            frame = {'camera': side, 'frame': frame_id, 'timestamp_s': 2.*frame_id,
                     'peaks': [measurement(12.+i, 18.+frame_id*.1, 1.) for i in range(len(ids))]}
            frames.append(frame)
            if frame_id != 30:
                originals.append([{'frame': frame_id, 'peak': i, 'timestamp_s': 2.*frame_id,
                                   **_measurement(p, CAMERA, np.linalg.inv(CAMERA.intrinsics))[-1]}
                                  for i, p in enumerate(frame['peaks'])])
        flags[f'original_observations_{side.lower()}'] = originals
        tracking[side] = {'tracks': [{'track_id': tid, 'stable': True,
                                      'observations': [[f, i] for f in (22, 30, 38)]}
                                     for i, tid in enumerate(ids)]}
    batch = replace(batch, raw_receipt_json=canonical_json({'quality_flags': flags}))
    return batch, {'opaque_id': batch.scene_id, 'variants': [{'threshold': 5., 'tracking': tracking}], 'frames': frames}


def test_middle_source_matches_existing_provenance_implementation():
    batch, tracking = synthetic_tracking()
    assert arms.middle_document(batch, tracking, CAMERA) == previous_middle_document(batch, tracking, CAMERA)
    tracking['variants'][0]['tracking']['B']['tracks'][0]['observations'].pop(1)
    assert arms.middle_document(batch, tracking, CAMERA) == previous_middle_document(batch, tracking, CAMERA)
    assert arms.middle_document(batch, tracking, CAMERA)[0] is None


def test_middle_source_rejects_changed_endpoint_and_duplicated_middle():
    batch, tracking = synthetic_tracking()
    changed = deepcopy(tracking)
    changed['variants'][0]['tracking']['B']['tracks'][1]['observations'][0][1] = 0
    with pytest.raises(ValueError, match='Endpoint provenance'):
        arms.middle_document(batch, changed, CAMERA)
    changed = deepcopy(tracking)
    changed['variants'][0]['tracking']['B']['tracks'][1]['observations'][1][1] = 0
    with pytest.raises(ValueError, match='multiple tracks'):
        arms.middle_document(batch, changed, CAMERA)


def test_l_passes_selected_complete_shortlist_to_existing_k2_fitter(monkeypatch):
    batch, _, *_ = make_fixture()
    mappings = list(permutations(range(6)))
    selected = mappings[:16] + mappings[80:96]
    calls = []
    monkeypatch.setattr(rank, '_rankings', lambda *_: iter((float(i), p) for i, p in enumerate(mappings)))
    monkeypatch.setattr(arms, '_bounded_loo', lambda *a, **k: (selected, 720, 'COMPLETE', .01))
    monkeypatch.setattr(rank, '_fit_mapping', lambda b, p, cost, stop, subsets, diag: calls.append((p, cost, subsets)))
    result = arms.solve_l(batch, deadline=time.monotonic() + 10.)
    assert [p for p, _, _ in calls] == selected
    assert all(cost == float(mappings.index(p)) and subsets == 1 for p, cost, subsets in calls)
    assert result['diagnostics']['loo_state'] == 'COMPLETE'
    assert result['diagnostics']['mappings_completed'] == 32


def test_l_numeric_failure_uses_only_the_complete_original_beam(monkeypatch):
    batch, _, *_ = make_fixture()
    mappings = list(permutations(range(6)))
    calls = []
    monkeypatch.setattr(rank, '_rankings', lambda *_: iter((float(i), p) for i, p in enumerate(mappings)))
    monkeypatch.setattr(arms, 'leave_one_track_out_cost', lambda *a: (_ for _ in ()).throw(FloatingPointError()))
    monkeypatch.setattr(rank, '_fit_mapping', lambda b, p, *args: calls.append(p))
    result = arms.solve_l(batch, deadline=time.monotonic() + 10.)
    assert calls == mappings[:32]
    assert result['diagnostics']['loo_state'] == 'FALLBACK_NUMERIC_ERROR'


def test_loo_numeric_failure_records_completed_enumeration():
    mappings = list(permutations(range(6)))
    def score(mapping):
        if mapping == mappings[3]:
            raise FloatingPointError()
        return 1.
    selected, count, state, _ = arms._bounded_loo(6, score, mappings, 32, 16, 10., clock=lambda: 0.)
    assert selected == mappings[:32] and count == 3 and state == 'FALLBACK_NUMERIC_ERROR'


def test_runtime_loo_matches_previously_audited_cost_and_selection():
    from audit_v4_loo_rank_artificial_20261123 import leave_one_track_out_cost
    from audit_v4_loo_rank_resources_20261123 import _bounded_loo
    batch, _, mapping, *_ = make_fixture()
    assert arms.leave_one_track_out_cost(batch, mapping) == leave_one_track_out_cost(batch, mapping)
    mappings = list(permutations(range(6)))
    clock = lambda: 0.
    assert arms._bounded_loo(6, sum, mappings, 32, 16, 10., clock=clock) == \
           _bounded_loo(6, sum, mappings, 32, 16, 10., clock=clock)


def test_l_never_uses_a_partial_original_ranking(monkeypatch):
    batch, _, *_ = make_fixture()
    monkeypatch.setattr(rank, '_rankings', lambda *_: iter([(0., tuple(range(6)))]))
    monkeypatch.setattr(rank, '_fit_mapping', lambda *args: pytest.fail('Incomplete beam used'))
    with pytest.raises(ValueError, match='incomplete'):
        arms.solve_l(batch, deadline=time.monotonic() + 10.)


def test_rescoring_uses_all_three_epochs_and_rejects_negative_depth():
    batch, doc, mapping, rotation, translation = make_fixture()
    fit = {'pose': {'R': rotation.tolist(), 't': translation.tolist()}, 'source': 'synthetic',
           'nfev': 0, 'local_stop_success': True}
    old = arms.rescore_incumbent(fit, batch.observations(mapping))
    new = arms.rescore_incumbent(fit, joint.attach_middle(batch, doc).observations(mapping))
    assert old['J'] < 1e-20 and new['J'] > .5
    batch, doc, mapping, rotation, translation = make_fixture(reversed_middle=True)
    fit['pose'] = {'R': rotation.tolist(), 't': translation.tolist()}
    assert arms.rescore_incumbent(fit, batch.observations(mapping)) is not None
    assert arms.rescore_incumbent(fit, joint.attach_middle(batch, doc).observations(mapping)) is None


def test_r_generates_its_own_k2_and_joint_candidates_and_prefers_joint_ties(monkeypatch):
    batch, doc, mapping, _, _ = make_fixture()
    k3 = joint.attach_middle(batch, doc)
    calls = []
    monkeypatch.setattr(rank, '_rankings', lambda b, arm, stop: iter([(3., mapping)]))
    monkeypatch.setattr(rank, '_fit_mapping', lambda b, p, *args: calls.append(('k2', b, p)) or {'value': 'own'})
    monkeypatch.setattr(arms, 'rescore_incumbent', lambda fit, obs: {'J': 4., 'q': 2., 'pose': {}, 'source': 'incumbent'})
    monkeypatch.setattr(joint, 'fit_mapping', lambda b, p, *args: calls.append(('k3', b, p)) or
                        {'J': 4., 'q': 2., 'pose': {}, 'source': 'joint'})
    pred = arms.solve_r(k3, deadline=time.monotonic() + 10.)
    assert calls == [('k2', batch, mapping), ('k3', k3, mapping)]
    assert pred['diagnostics']['candidates'][0]['source'] == 'joint'
    assert pred['diagnostics']['incumbents_evaluated'] == 1
    assert pred['diagnostics']['joint_candidates'] == 1


def test_r_timeout_keeps_a_completed_incumbent_but_records_timeout(monkeypatch):
    batch, doc, mapping, _, _ = make_fixture()
    k3 = joint.attach_middle(batch, doc)
    monkeypatch.setattr(rank, '_rankings', lambda b, arm, stop: iter([(3., mapping)]))
    monkeypatch.setattr(rank, '_fit_mapping', lambda *args: {'value': 'own'})
    monkeypatch.setattr(arms, 'rescore_incumbent', lambda fit, obs: {'J': 4., 'q': 2., 'pose': {}, 'source': 'incumbent'})
    monkeypatch.setattr(joint, 'fit_mapping', lambda *args: (_ for _ in ()).throw(rank.v1.DeadlineExceeded()))
    pred = arms.solve_r(k3, deadline=time.monotonic() + 10.)
    assert pred['diagnostics']['timed_out'] is True
    assert pred['diagnostics']['candidates'][0]['source'] == 'incumbent'
    assert 'SOLVER_TIMEOUT' in pred['reason_codes']


def test_four_configurations_share_frozen_solver_and_resource_parameters():
    configs = [arms.configuration(arm) for arm in arms.ARMS]
    for field in ('seed', 'seed_family', 'beam_width', 'five_point_subsets', 'refine_seeds', 'max_nfev', 'budget_s'):
        assert len({cfg[field] for cfg in configs}) == 1
    assert configs[1]['loo_sort_budget_s'] == 30.


def test_candidate_witness_replay_accepts_k2_and_k3_observations():
    batch, document, mapping, rotation, translation = make_fixture()
    for observations in (batch, joint.attach_middle(batch, document)):
        value, positive, _ = joint.v1._evaluate(rotation, translation, observations.observations(mapping))
        assert positive
        prediction = {
            'confirmation_policy': 'candidate_only', 'state': 'candidate_only',
            'objective_version': joint.v1.VERSION, 'method': 'fixture', 'scene_id': batch.scene_id,
            'input_hash': observations.input_hash, 'diagnostics': {'timed_out': False}, 'reason_codes': [],
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            'pose': {'R': rotation.tolist(), 't': translation.tolist()}, 'J': value.J, 'q': value.q,
        }
        runner._replay_candidate(prediction, batch, observations, 'fixture')
