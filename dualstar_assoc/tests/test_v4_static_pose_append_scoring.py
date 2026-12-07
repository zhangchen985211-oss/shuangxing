"""Exercise append scoring on fabricated receipts, without running any worker."""

from copy import deepcopy
from itertools import islice, permutations
from types import SimpleNamespace

import pytest

from dualstar.evaluation.v4_candidate_metrics import TruthCamera
from run_v4_cl_uniform_refit_20261124 import digest_value
import v4_static_pose_append_scoring_20261126 as scoring


TRUE = tuple(range(6))
MAPPINGS = tuple(islice(permutations(TRUE), 1, 36))
BASE = MAPPINGS[:32]
WRONG = BASE[0]
WITH_TRUTH = (*BASE[:-1], TRUE)
GATE = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
        'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': True}


@pytest.fixture
def scored(monkeypatch):
    # Two original exposure indices with exact in-memory detections for six targets.
    pairs = (22, 38)
    times = tuple(float(2 * i) for i in range(39))
    ids = frozenset(range(1, 7))
    geometry = {i: (10. * i, 20.) for i in sorted(ids)}
    truth = {side: TruthCamera(times, ids, (geometry,) * len(times), (ids,) * len(times))
             for side in ('A', 'B')}
    peaks = [{'status': 'ok', 'score': 7., 'location': {'u': u, 'v': v}} for u, v in geometry.values()]
    a, b = tuple(range(6)), tuple(range(10, 16))
    frames = [{'camera': side, 'frame': f, 'timestamp_s': times[f], 'peaks': peaks}
              for side in ('A', 'B') for f in pairs]
    tracks = {side: {'tracks': [{'track_id': tid, 'stable': True, 'observations': [[f, j] for f in pairs]}
                               for j, tid in enumerate(tids)]} for side, tids in (('A', a), ('B', b))}
    tracking = {'frames': frames, 'variants': [{'tracking': tracks}]}
    admission = {'admitted': True}
    monkeypatch.setattr(scoring, 'admitted', lambda *_: (SimpleNamespace(ids_a=a, ids_b=b), admission))

    def row(arm, *, base=BASE, proposed=(), fits=(WRONG,), state=None, status='candidate', extra=0, completed=None):
        result = None
        if status not in ('worker_error', 'wall_timeout'):
            fits = fits if status == 'candidate' else ()
            committed = proposed if state == 'complete' else ()
            published = (*base, *committed)
            columns = lambda mappings: [{'mapping_columns': list(p)} for p in mappings]
            diagnostics = {'ranked_beam': columns(published), 'candidates': columns(fits),
                           'mappings_completed': len(published) if completed is None else completed,
                           'feasible_mappings': len(fits), 'timed_out': status == 'solver_timeout',
                           'refinement_errors': 0, 'uniform_refit': {'extra_refinement_errors': extra}}
            if arm == 'M':
                diagnostics['candidate_append'] = {
                    'state': state or ('no_novel' if fits else 'base_not_candidate'),
                    'proposed': columns(proposed), 'committed': columns(committed), 'elapsed_s': .25}
            prediction = {'state': 'candidate_only' if fits else 'undetermined',
                          'confirmation_policy': 'candidate_only', 'diagnostics': diagnostics,
                          'predicted_mapping': [[x, b[j]] for x, j in zip(a, fits[0])] if fits else []}
            result = {'tracking': tracking, 'admission': admission, 'prediction': prediction,
                      'phase_s': {'solver': 2.}, 'resources': {'worker_peak_rss_kib': 1024}}
        got = scoring.scored_row({'opaque_id': 'test-00', 'n': 6, 'baseline_km': .3},
                                 {'status': status, 'verified_commit_wall_s': 3., 'process_wall_s': 4.},
                                 result, SimpleNamespace(camera=None), {'arm': arm}, truth)
        assert got['tracking_sha256'] == (None if result is None else digest_value(tracking))
        return got

    return row


@pytest.fixture
def matched(scored):
    rows = {}
    for arm in ('C', 'U', 'M'):
        # C has better winners than U except on the scene rescued by the append.
        template = scored(arm, base=WITH_TRUTH, fits=(TRUE,) if arm == 'C' else (WRONG, TRUE))
        arm_rows = [deepcopy(template) for _ in range(32)]
        arm_rows[0] = scored(arm, proposed=(TRUE,), fits=(TRUE,), state='complete') if arm == 'M' else scored(arm)
        arm_rows[1] = scored(arm, base=WITH_TRUTH, fits=(TRUE,))
        for i, row in enumerate(arm_rows):
            row.update(opaque_id=f'test-{i:02}', n=6 if i < 16 else 8, baseline_km=.3 if i % 2 else 3.)
        rows[arm] = arm_rows
    return rows, {r['opaque_id']: r['tracking_sha256'] for r in rows['U']}


@pytest.mark.parametrize('appended', range(5))
def test_completed_width_uses_the_committed_tail(scored, appended):
    proposed = (*MAPPINGS[32:31 + appended], TRUE) if appended else ()
    row = scored('M', proposed=proposed, state='complete' if proposed else 'no_novel',
                 fits=(WRONG, TRUE) if proposed else (WRONG,))
    assert row['complete_shortlist'] and row['shortlist_size'] == 32 + appended
    assert row['candidate_append_committed'] == appended
    assert row['truth_shortlist_position'] == (32 + appended if appended else None)
    assert row['fate'] == ('feasible_not_selected' if appended else 'outside_shortlist')
    assert not row['score']['scene_exact'] and row['has_saved_truth_pose'] == bool(appended)


def test_completed_width_cannot_report_only_the_original_32(scored):
    with pytest.raises(ValueError, match='Invalid completed shortlist receipt'):
        scored('M', proposed=(TRUE,), state='complete', completed=32)


def test_only_u_to_m_gates_and_tables_keep_the_registered_denominator(matched):
    rows, shared = matched
    before = deepcopy((rows, shared))
    table, paired = scoring.reduce_scores({**rows, 'M': rows['M'][::-1]}, shared, GATE)
    assert (rows, shared) == before
    assert paired['decision'] == 'PASS_APPEND_DEVELOPMENT_ONLY'
    context = paired['contrasts']['C_to_M']
    assert context['descriptive_only'] and context['lost'] and not context['stop_reasons']
    primary = paired['contrasts']['U_to_M']
    assert primary['gained'] == primary['coverage_rescued'] == ['test-00']
    assert not primary['lost'] and primary['net_exact_gain'] == 1
    assert primary['complete_paired_shortlist_denominator'] == 32
    assert primary['true_mapping_in_pool'] == {'U': 31, 'M': 32}
    m = table['M']
    assert m['families'] == 32 and m['scene_exact_rate'] == 2 / 32
    assert m['losses']['measured_families'] == 32 and m['candidate_append_committed'] == 1
    assert m['worker_solver_s'] == {'count': 32, 'median': 2., 'max': 2.}
    assert set(m['design_cells']) == {'N6_0.3km', 'N6_3.0km', 'N8_0.3km', 'N8_3.0km'}
    assert all(cell['families'] == 8 for cell in m['design_cells'].values())


def test_coverage_and_a_feasible_nonwinner_do_not_earn_a_gain(matched, scored):
    rows, shared = matched
    rows['M'][0].update(scored('M', proposed=(TRUE,), state='complete', fits=(WRONG, TRUE)))
    _, paired = scoring.reduce_scores(rows, shared, GATE)
    primary = paired['contrasts']['U_to_M']
    assert primary['coverage_rescued'] == ['test-00'] and not primary['gained']
    assert primary['stop_reasons'] == ['insufficient_exact_scene_gain']
    assert paired['decision'] == 'STOP_APPEND_VARIANT'


@pytest.mark.parametrize('state', ['deadline_fallback', 'numeric_fallback'])
def test_retained_u_candidate_scores_but_append_fallback_stops_gate(matched, scored, state):
    rows, shared = matched
    for arm in rows:
        rows[arm][1].update(scored(arm, base=WITH_TRUTH, fits=(TRUE,), extra=2,
                                   state=state if arm == 'M' else None,
                                   proposed=(MAPPINGS[32],) if arm == 'M' else ()), opaque_id='test-01')
    table, paired = scoring.reduce_scores(rows, shared, GATE)
    primary = paired['contrasts']['U_to_M']
    m = rows['M'][1]
    assert m['score']['scene_exact'] and m['complete_shortlist'] and m['shortlist_size'] == 32
    assert m['candidate_append_proposed'] == 1 and m['candidate_append_committed'] == 0
    assert table['C']['extra_refinement_errors'] == 0
    assert table['U']['extra_refinement_errors'] == table['M']['extra_refinement_errors'] == 2
    assert primary['new_runtime_or_numeric_failures'] == primary['new_append_fallbacks'] == ['test-01']
    assert not primary['new_process_or_runtime_failures'] and not primary['increased_scene_refinement_errors']
    assert primary['stop_reasons'] == ['new_runtime_or_numeric_failure']
    assert paired['decision'] == 'STOP_APPEND_VARIANT'


@pytest.mark.parametrize(('u', 'm', 'missing', 'novel'), [
    ('solver_timeout', 'solver_timeout', False, False),
    ('wall_timeout', 'wall_timeout', True, False),
    ('wall_timeout', 'worker_error', True, True),
])
def test_terminal_novelty_and_shared_evidence_are_independent(matched, scored, u, m, missing, novel):
    rows, shared = matched
    sid = 'test-02'
    for arm, status in [('U', u), ('M', m)]:
        rows[arm][2].update(scored(arm, status=status, completed=0), opaque_id=sid)
        assert rows[arm][2]['score']['edges'] == {'TP': 0, 'FP': 0, 'FN': 6}
    if missing:
        shared[sid] = None
    _, paired = scoring.reduce_scores(rows, shared, GATE)
    primary = paired['contrasts']['U_to_M']
    assert primary['new_process_or_runtime_failures'] == ([sid] if novel else [])
    assert primary['missing_shared_input_receipts'] == ([sid] if missing else [])
    expected = (['new_runtime_or_numeric_failure'] if novel else []) + (['missing_shared_input_receipt'] if missing else [])
    assert primary['stop_reasons'] == expected
    assert primary['families'] == 32 and primary['complete_paired_shortlist_denominator'] == 31
    assert paired['decision'] == ('STOP_APPEND_VARIANT' if expected else 'PASS_APPEND_DEVELOPMENT_ONLY')


@pytest.mark.parametrize('problem', ['31_rows', 'duplicate', 'other_roster'])
def test_pairing_requires_the_same_32_unique_ids(matched, problem):
    rows, shared = matched
    if problem == '31_rows':
        for arm in rows:
            rows[arm].pop()
        shared.pop('test-31')
    else:
        rows['M'][-1]['opaque_id'] = 'test-00' if problem == 'duplicate' else 'other'
    with pytest.raises(ValueError, match='expected 32 scenes per arm'):
        scoring.reduce_scores(rows, shared, GATE)


@pytest.mark.parametrize(('key', 'value'), [('tracking_sha256', 'other'), ('admitted', False)])
def test_shared_receipt_must_match_all_three_arms(matched, key, value):
    rows, shared = matched
    rows['C'][0][key] = value
    with pytest.raises(ValueError, match='Shared tracking, admission or scoring scope differs'):
        scoring.reduce_scores(rows, shared, GATE)
