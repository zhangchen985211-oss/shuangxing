"""Synthetic, in-memory receipts; no filesystem truth or worker execution."""

from copy import deepcopy
from itertools import islice, permutations
from types import SimpleNamespace

import pytest

from dualstar.evaluation.v4_candidate_metrics import TruthCamera
import v4_static_pose_append_scoring_20261126 as base
import v4_ua_bridge_pair_scoring as scoring


FRAMES = (22, 30, 38)
IDS = tuple(range(6))
BEAM = tuple(islice(permutations(IDS), 32))
LINK = {'side': 'A', 'before_track_id': 0, 'after_track_id': 6, 'new_track_id': 0,
        'observations': [[f, 0] for f in FRAMES]}


@pytest.fixture
def receipts(monkeypatch):
    times = tuple(float(2 * i) for i in range(39))
    geometry = {i: (10. * (i + 1), 20.) for i in IDS}
    targets = frozenset(geometry)
    truth = {a: TruthCamera(times, targets, (geometry,) * len(times), (targets,) * len(times)) for a in ('A', 'B')}
    peaks = [{'status': 'ok', 'score': 7., 'location': {'u': u, 'v': v}} for u, v in geometry.values()]
    batch = SimpleNamespace(ids_a=IDS, ids_b=IDS)

    def admitted(tracking, camera, config):
        return (batch if camera['admitted'] else None), camera

    monkeypatch.setattr(base, 'admitted', admitted)

    def make(arm, state, *, status='candidate', split=False, wrong=False, errors=0, affine=1., index=0):
        scene = {'opaque_id': f'S{9000 + index}', 'n': 6, 'index': index, 'baseline_km': .3}
        terminal = {'status': status, 'verified_commit_wall_s': 20., 'process_wall_s': 21.}
        admission = {'admitted': status in ('candidate', 'undetermined', 'solver_timeout')}
        result = None
        if state is not None:
            frames = [{'camera': a, 'frame': f, 'timestamp_s': times[f], 'peaks': deepcopy(peaks)}
                      for a in ('A', 'B') for f in FRAMES]
            tracking = {'frames': frames, 'variants': [{'tracking': {a: {'tracks': [
                {'track_id': i, 'stable': True, 'observations': [[f, i] for f in (22, 38)]} for i in IDS]}
                for a in ('A', 'B')}}]}
            tracks = tracking['variants'][0]['tracking']['A']['tracks']
            if state == 'applied':
                tracks[0]['observations'] = deepcopy(LINK['observations'])
            elif split:
                tracks[0]['observations'] = [[22, 0], [30, 0]]
                tracks.append({'track_id': 6, 'stable': True, 'observations': [[38, 0]]})
            prediction = None
            if admission['admitted']:
                winner = BEAM[1] if wrong else BEAM[0]
                fits = [winner] if status != 'undetermined' else []
                prediction = {'confirmation_policy': 'candidate_only',
                              'state': 'candidate_only' if fits else 'undetermined',
                              'predicted_mapping': [[i, winner[i]] for i in IDS] if fits else [],
                              'diagnostics': {'timed_out': status == 'solver_timeout',
                                              'ranked_beam': [{'mapping_columns': list(m)} for m in BEAM],
                                              'candidates': [{'mapping_columns': list(m)} for m in fits],
                                              'mappings_completed': 32, 'feasible_mappings': len(fits),
                                              'refinement_errors': errors, 'affine_shortlist': {
                                                  'wall_s': affine, 'selection': 'fallback_original_32',
                                                  'selected_original_ranks': list(range(1, 33))}}}
            result = {'tracking': tracking, 'admission': admission, 'prediction': prediction,
                      'bridge_audit': {'state': state, 'links': [deepcopy(LINK)] if state == 'applied' else []},
                      'phase_s': {'solver': 2.}, 'resources': {'worker_peak_rss_kib': 1024}}
        return scene, terminal, result, SimpleNamespace(camera=admission), {'arm': arm}, truth

    return make


@pytest.fixture
def matched(receipts):
    def row(arm, state, **kwargs):
        return scoring.scored_row(*receipts(arm, state, **kwargs))

    rows = {'UA': [row('UA', 'control', status='refused', split=True)],
            'UAB': [row('UAB', 'applied', errors=3)]}
    for arm, state in (('UA', 'control'), ('UAB', 'skipped_admitted')):
        template = row(arm, state)
        rows[arm].extend({**deepcopy(template), 'opaque_id': f'S{9000 + i}', 'index': i} for i in range(1, 15))
    rows['UA'].append(row('UA', 'control', status='refused', split=True, index=15))
    rows['UAB'].append(row('UAB', 'no_link', status='refused', split=True, index=15))
    return rows, {r['opaque_id']: r['tracking_sha256'] for r in rows['UA']}


def reduced(matched, gate=None):
    arm_tables, report = scoring.reduce_scores(*matched, scoring.GATE if gate is None else gate)
    return arm_tables, report['contrasts']['UA_to_UAB'], report['decision']


def test_runner_callback_binding_and_actual_metric(monkeypatch, receipts, matched):
    # The runner binds these callbacks on the base module in its scoring phase.
    monkeypatch.setattr(base, 'scored_row', scoring.scored_row)
    monkeypatch.setattr(base, 'reduce_scores', scoring.reduce_scores)
    rows, shared = matched
    rows['UAB'][0] = base.scored_row(*receipts('UAB', 'applied', errors=3))
    snapshot = deepcopy(rows)
    arms, report = base.reduce_scores(rows, shared, scoring.GATE)
    p = report['contrasts']['UA_to_UAB']
    assert report['decision'] == scoring.PASS
    assert rows == snapshot
    assert [arms[a]['families'] for a in scoring.ARMS] == [16, 16]
    assert [arms[a]['edges']['TP'] for a in scoring.ARMS] == [84, 90]
    assert [arms[a]['edges']['FN'] for a in scoring.ARMS] == [12, 6]
    assert arms['UAB']['edges'] == {'TP': 90, 'FP': 0, 'FN': 6, 'precision': 1., 'recall': 90/96, 'f1': 180/186}
    assert arms['UA']['terminal_counts'] == {'candidate': 14, 'refused': 2}
    assert arms['UAB']['mapping_scope_counts'] == {'full_common_set': 15, 'not_admitted': 1}
    assert arms['UAB']['bridge_states'] == {'applied': 1, 'no_link': 1, 'skipped_admitted': 14}
    assert p['net_exact_gain'] == 1 and p['tp_difference'] == 6
    assert p['admission_gained'] == ['S9000'] and not p['admission_lost']
    assert p['identity_consistent_links'] == 1 and not p['increased_scene_refinement_errors']
    assert p['new_solve_refinement_errors'] == {'S9000': 3} and arms['UAB']['refinement_errors'] == 3


@pytest.mark.parametrize('defect', [None, 'unmatched', 'switch', 'conflict', 'unknown', 'missing', 'different_refs'])
def test_refused_join_still_checks_every_observation(receipts, matched, defect):
    args = receipts('UAB', 'applied', status='refused', index=15)
    result = args[2]
    tracks = result['tracking']['variants'][0]['tracking']['A']['tracks']
    link, = result['bridge_audit']['links']
    if defect == 'unmatched':
        middle = next(f for f in result['tracking']['frames'] if f['camera'] == 'A' and f['frame'] == 30)
        middle['peaks'][0]['location']['u'] += 3.
    if defect in ('switch', 'unknown'):
        tracks[0]['observations'][1][1] = link['observations'][1][1] = 1 if defect == 'switch' else 99
    if defect == 'conflict':
        tracks[1]['observations'].insert(1, [30, 0])
    if defect == 'missing':
        link['new_track_id'] = 99
    if defect == 'different_refs':
        link['observations'][1][1] = 1
    row = scoring.scored_row(*args)
    assert row['terminal'] == 'refused' and row['score']['edges'] == {'TP': 0, 'FP': 0, 'FN': 6}
    check, = row['joined_track_checks']
    assert check['all_observations_match_same_truth_identity'] is (defect is None)
    assert bool(check['identity_failure_reasons']) is (defect is not None)
    assert 'target_id' not in check
    if defect == 'unmatched':
        assert check['valid_frames'] == 3 and check['matched_frames'] == 2
    if defect == 'switch':
        assert check['id_switches'] == 2
    rows, _ = matched
    rows['UAB'][-1] = row  # The other applied scene still gains exact/TP.
    _, pair, decision = reduced(matched)
    assert pair['bridge_links'] == 2
    assert decision == (scoring.PASS if defect is None else scoring.STOP)


def test_all_applied_links_checked_even_on_one_camera_pair(receipts):
    args = receipts('UAB', 'applied', status='refused')
    result = args[2]
    link = {**deepcopy(LINK), 'side': 'B'}
    result['bridge_audit']['links'].append(link)
    tracks = result['tracking']['variants'][0]['tracking']['B']['tracks']
    tracks[0]['observations'] = [[22, 0], [30, 4], [38, 0]]
    link['observations'] = deepcopy(tracks[0]['observations'])
    assert [c['all_observations_match_same_truth_identity']
            for c in scoring.scored_row(*args)['joined_track_checks']] == [True, False]


def test_no_bridge_or_no_gain_stops(receipts, matched):
    rows, _ = matched
    rows['UAB'][0] = scoring.scored_row(*receipts('UAB', 'no_link', status='refused', split=True))
    _, pair, decision = reduced(matched)
    assert decision == scoring.STOP
    assert {'no_bridge_links', 'insufficient_exact_scene_gain', 'insufficient_tp_gain'} <= set(pair['stop_reasons'])


def test_fp_in_an_individual_scene_is_not_offset_by_another(receipts, matched):
    rows, _ = matched
    rows['UA'][1] = scoring.scored_row(*receipts('UA', 'control', wrong=True, index=1))
    rows['UAB'][2] = scoring.scored_row(*receipts('UAB', 'skipped_admitted', wrong=True, index=2))
    _, pair, decision = reduced(matched)
    assert decision == scoring.STOP
    assert pair['fp_difference'] == 0 and pair['fp_increases'] == {'S9002': 2}
    assert pair['lost'] == ['S9002'] and pair['net_exact_gain'] == 1
    assert {'false_positive_increase', 'previously_exact_scene_lost'} <= set(pair['stop_reasons'])


def test_numeric_regression_compares_existing_solves_but_ignores_timing(matched):
    rows, _ = matched
    row = rows['UAB'][1]
    row.update(commit_wall_s=59.9, affine_wall_s=1.9, worker_wall_s=60.)
    assert reduced(matched)[-1] == scoring.PASS
    row['refinement_errors'] = 1
    _, pair, decision = reduced(matched)
    assert decision == scoring.STOP
    assert pair['increased_scene_refinement_errors'] == ['S9001']
    assert not pair['unbridged_outcome_changes']


@pytest.mark.parametrize(('field', 'value'), [('commit_wall_s', 60.), ('commit_wall_s', None),
                                               ('affine_wall_s', 2.), ('affine_wall_s', None)])
def test_invalid_or_missing_resource_receipt_stops(matched, field, value):
    rows, _ = matched
    rows['UA'][1][field] = value
    _, pair, decision = reduced(matched)
    assert decision == scoring.STOP
    assert pair['resource_exceptions'] == {'UA': ['S9001'], 'UAB': []}


@pytest.mark.parametrize('status', ['worker_error', 'wall_timeout', 'solver_timeout'])
def test_failures_stay_in_denominator_and_never_emit_edges(receipts, matched, status):
    rows, shared = matched
    # The same failure in both arms must still stop; it is not a *new* failure.
    for arm, state in (('UA', 'control'), ('UAB', 'skipped_admitted')):
        args = receipts(arm, state if status == 'solver_timeout' else None, status=status, index=1)
        rows[arm][1] = scoring.scored_row(*args)
        assert rows[arm][1]['score']['edges'] == {'TP': 0, 'FP': 0, 'FN': 6}
    shared['S9001'] = rows['UA'][1]['tracking_sha256']
    arms, pair, decision = reduced(matched)
    assert decision == scoring.STOP and not pair['new_process_or_runtime_failures']
    assert pair['process_or_runtime_failures'] == {'UA': ['S9001'], 'UAB': ['S9001']}
    assert all(arms[a]['families'] == 16 for a in scoring.ARMS)
    assert all(arms[a]['edges']['TP'] + arms[a]['edges']['FN'] == 96 for a in scoring.ARMS)


def test_missing_anchor_stops_even_without_process_failure(matched):
    _, shared = matched
    shared['S9001'] = None
    _, pair, decision = reduced(matched)
    assert decision == scoring.STOP and pair['missing_shared_input_receipts'] == ['S9001']


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'anchor', 'unbridged_tracking', 'denominator', 'noncandidate'])
def test_inconsistent_locked_input_rejected(matched, problem):
    rows, shared = matched
    if problem == 'missing':
        rows['UA'].pop()
    if problem == 'duplicate':
        rows['UAB'][1]['opaque_id'] = rows['UAB'][0]['opaque_id']
    if problem == 'anchor':
        shared['S9001'] = '0' * 64
    if problem == 'unbridged_tracking':
        rows['UAB'][1]['tracking_sha256'] = '0' * 64
    if problem == 'denominator':
        rows['UAB'][1]['score']['edges']['FN'] += 1
    if problem == 'noncandidate':
        rows['UAB'][-1]['score']['edges']['FP'] += 1
    with pytest.raises(ValueError):
        reduced(matched)


def test_gate_can_tighten_but_not_weaken_contract(matched):
    _, pair, decision = reduced(matched, {**scoring.GATE, 'minimum_tp_gain': 7})
    assert decision == scoring.STOP and 'insufficient_tp_gain' in pair['stop_reasons']
    with pytest.raises(ValueError, match='weakened'):
        reduced(matched, {**scoring.GATE, 'maximum_fp_increase': 1})


@pytest.mark.parametrize('defect', [None, 'reorder', 'index', 'design_n', 'baseline_km', 'replace_in_both_arms'])
def test_registered_roster_binds_scoring_order_and_design(matched, defect):
    rows, shared = matched
    expected = [{k: row[k] for k in ('opaque_id', 'n', 'index', 'baseline_km')} for row in rows['UA']]
    if defect == 'reorder':
        rows['UAB'][0], rows['UAB'][1] = rows['UAB'][1], rows['UAB'][0]
    elif defect == 'index':
        rows['UA'][0]['index'] = 1
    elif defect == 'design_n':
        rows['UA'][0]['n'] = 8
    elif defect == 'baseline_km':
        rows['UAB'][0]['baseline_km'] = 3.
    elif defect == 'replace_in_both_arms':
        for arm in scoring.ARMS:
            rows[arm][0]['opaque_id'] = 'S9999'
        shared['S9999'] = shared.pop('S9000')
    if defect is None:
        assert scoring.reduce_scores(rows, shared, scoring.GATE, expected_roster=expected)[1]['decision'] == scoring.PASS
    else:
        with pytest.raises(ValueError, match='Scoring roster order or design differs'):
            scoring.reduce_scores(rows, shared, scoring.GATE, expected_roster=expected)
