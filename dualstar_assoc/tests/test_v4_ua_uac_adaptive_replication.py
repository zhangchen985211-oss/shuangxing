import sys
from types import SimpleNamespace

import run_v4_ua_uac_adaptive_replication_20261202 as trial
import run_v4_ua_uac_adaptive_replication_scoring_20261202 as scoring
from v4_candidate_artifacts import require


def test_ua_and_uac_share_the_frozen_affine_frontend_and_admission_contract():
    ua = trial.adaptive_worker.job_config('UA')
    uac = trial.adaptive_worker.job_config('UAC')

    assert {key: value for key, value in ua.items() if key not in ('arm', 'solver')} == {
        key: value for key, value in uac.items() if key not in ('arm', 'solver')
    }
    for key in ('frontend', 'tracking', 'admission', 'input_policy'):
        if key in ua['solver'] or key in uac['solver']:
            assert ua['solver'].get(key) == uac['solver'].get(key)
    assert ua['solver']['method'] == trial.affine.worker.METHOD
    assert ua['solver']['continuation_enabled'] is False
    assert uac['solver']['baseline_method'] == ua['solver']['method']
    assert uac['solver']['continuation_enabled'] is True
    assert uac['solver']['local_budget_schedule'] == [80, 200, 600]


def test_adaptive_worker_extends_the_fullwindow_arm_registry_without_dropping_frozen_arms(monkeypatch):
    worker = trial.adaptive_worker
    full = worker.affine.full
    original_arms = full.ARMS
    observed = {}

    def capture_main():
        observed['arms'] = full.ARMS
        observed['job'] = full.job_config('UA')

    monkeypatch.setattr(full, 'main', capture_main)
    monkeypatch.setattr(sys, 'argv', ['worker', 'S0001', '999999999', 'UA'])

    worker.main()

    assert original_arms == ('U', 'UF')
    assert observed['arms'] == ('U', 'UF', 'UA', 'UAC')
    assert observed['job']['arm'] == 'UA'
    assert observed['job']['solver']['method'] == worker.affine.METHOD


def test_staged_runner_injects_and_restores_the_active_module():
    original = trial.generation.RUNNER_MODULE

    with trial.staged_runner():
        assert trial.generation.RUNNER_MODULE is trial
    assert trial.generation.RUNNER_MODULE is original


def test_generation_adapter_uses_and_restores_the_batch_write_guard():
    original = trial.generation.bridge.batch_guard

    assert trial.STAGE == trial.generation.STAGE

    with trial.patched_bridge_guard():
        assert trial.generation.bridge.batch_guard is trial.batch_guard

    assert trial.generation.bridge.batch_guard is original


def test_uac_candidate_trace_expectation_distinguishes_converged_from_fallback_rows():
    expected = trial._candidate_trace_expectation

    assert expected({'outcome': 'accepted'}) == ('accepted', False)
    assert expected({'outcome': 'already_converged'}) == ('already_converged', False)
    assert expected({'outcome': 'completed_without_improvement'}) == ('completed_without_improvement', True)


def test_uac_incomplete_baseline_cannot_publish_a_provisional_candidate():
    prediction = {
        'method': trial.adaptive_worker.METHOD,
        'state': 'undetermined',
        'diagnostics': {
            'adaptive_method': trial.adaptive_worker.adaptive.METHOD,
            'baseline_method': trial.affine.worker.METHOD,
            'adaptive_schedule': [80, 200, 600],
            'baseline_budget_s': 43.,
            'continuation_budget_s': 7.,
            'ranked_beam': [],
            'uniform_refit': {'state': 'incomplete'},
            'affine_shortlist': {'wall_s': 0.01},
            'last_phase': 'baseline_incomplete',
            'baseline_candidate_pool_complete': False,
            'continuation_traces': [],
            'candidates': [],
        },
    }

    trial._validate_uac_prediction(prediction, {'phase_s': {'solver': 0.02}})

    prediction['diagnostics']['candidates'] = [{'mapping_columns': [0, 1]}]
    try:
        trial._validate_uac_prediction(prediction, {'phase_s': {'solver': 0.02}})
    except Exception as exc:
        assert 'Incomplete UA baseline exposed a provisional UAC result' in str(exc)
    else:
        raise AssertionError('An incomplete baseline must not expose a provisional UAC candidate')


def test_uac_scoring_keeps_incomplete_baseline_as_an_unranked_nonexact_row(monkeypatch):
    scene = {'opaque_id': 'S0001', 'n': 6, 'index': 0, 'baseline_km': .3}
    result = {
        'tracking': {'frames': [], 'variants': []},
        'prediction': {'diagnostics': {
            'uniform_refit': {'state': 'incomplete'},
            'ranked_beam': [{'mapping_columns': [0, 1]}],
            'candidates': [],
            'continuation_traces': [],
        }},
        'frontend_refit': {'baseline_frames': []},
        'arrays': {},
        'admission': 'admitted',
        'phase_s': {'solver': .1},
        'resources': {'worker_peak_rss_kib': 1},
    }
    terminal = {'status': 'undetermined', 'verified_commit_wall_s': 1., 'process_wall_s': 1.}
    score = {'scene_exact': False, 'edges': {'TP': 0, 'FP': 0, 'FN': 6},
             'losses': {'front_end': 0, 'admission': 0, 'association_misses': 6, 'extra_edges': 0}}
    monkeypatch.setattr(scoring.base, 'score_terminal', lambda *args: score)
    monkeypatch.setattr(scoring.base, 'admitted', lambda *args: (object(), 'admitted'))
    monkeypatch.setattr(scoring.base, 'target_mapping', lambda *args: ((0, 1), 'full_common_set'))
    monkeypatch.setattr(scoring.base, '_fate', lambda *args: 'outside_shortlist')

    row = scoring.scored_row(scene, terminal, result, SimpleNamespace(camera=object()),
                             {'arm': 'UAC'}, [0] * 6)

    assert row['complete_shortlist'] is False
    assert row['terminal'] == 'undetermined'
    assert row['score']['scene_exact'] is False
    assert row['continuation_candidate_coverage_complete'] is None


def _score_row(scene, *, exact, tp, fp, fn, arm):
    return {
        **scene,
        'terminal': 'candidate',
        'score': {'scene_exact': exact, 'edges': {'TP': tp, 'FP': fp, 'FN': fn},
                  'losses': {'front_end': 0, 'admission': 0, 'association_misses': fn, 'extra_edges': fp}},
        'admitted': True,
        'tracking_sha256': 'tracking-sha',
        'mapping_scope': 'full_common_set',
        'fate': 'selected' if exact else 'feasible_not_selected',
        'covers_truth': True,
        'complete_shortlist': True,
        'has_saved_truth_pose': True,
        'truth_shortlist_position': 1,
        'shortlist_size': 32,
        'refinement_errors': 0,
        'extra_refinement_errors': 0,
        'slots_replaced': None,
        'candidate_append_state': None,
        'candidate_append_proposed': 0,
        'candidate_append_committed': 0,
        'candidate_append_elapsed_s': None,
        'commit_wall_s': 1.,
        'affine_wall_s': .1,
        'worker_wall_s': 1.,
        'phase_s': {'solver': 1.},
        'worker_peak_rss_kib': 1,
        'public_prefit_sha256': 'prefit-sha',
        'admission_sha256': 'admission-sha',
        'baseline_solver_wall_s': 40. if arm == 'UAC' else None,
        'continuation_wall_s': .5 if arm == 'UAC' else None,
        'continuation_candidate_pool_size': 32 if arm == 'UAC' else None,
        'continuation_output_pool_size': 32 if arm == 'UAC' else None,
        'baseline_candidate_pool_complete': True if arm == 'UAC' else None,
        'continuation_candidate_coverage_complete': True if arm == 'UAC' else None,
        'continuation_eliminated_mappings': [],
        'continuation_fallback_mappings': [],
        'continuation_outcomes': {'accepted': 1} if arm == 'UAC' else {},
        'continuations_started': 1 if arm == 'UAC' else 0,
        'continuations_accepted': 1 if arm == 'UAC' else 0,
        'continuations_rejected': 0,
        'continuations_unattempted_budget': 0,
        'continuations_numeric_errors': 0,
        'continuations_deadline': 0,
        'continuations_converged_infeasible': 0,
        'continuation_budget_exhausted': False,
    }


def test_uac_reducer_reports_paired_gain_and_continuation_coverage():
    scenes = [{'opaque_id': f'S{i:04d}', 'n': n, 'index': index, 'baseline_km': baseline}
              for i, (n, index, baseline) in enumerate(trial.SLOTS)]
    anchors = {scene['opaque_id']: 'tracking-sha' for scene in scenes}
    rows = {'UA': [], 'UAC': []}
    for i, scene in enumerate(scenes):
        rows['UA'].append(_score_row(scene, exact=False, tp=0, fp=0, fn=6, arm='UA'))
        rows['UAC'].append(_score_row(scene, exact=(i == 0), tp=(6 if i == 0 else 0),
                                      fp=0, fn=(0 if i == 0 else 6), arm='UAC'))
    gate = {
        'minimum_exact_scene_gain': 1,
        'maximum_scene_losses': 0,
        'maximum_fp_increase': 0,
        'maximum_new_runtime_or_numeric_failures': 0,
        'same_tracking_and_admission_required': True,
        'same_public_input_and_prefit_detection_required': True,
        'minimum_net_tp_gain': 1,
        'scenes_allowed_to_increase_fp': 0,
        'commit_wall_limit_s': 60.,
        'affine_wall_limit_s': 2.,
        'decisions': {'pass': 'PASS_UA_UAC_TEST', 'fail': 'STOP_UA_UAC_TEST'},
    }

    tables, paired = scoring.reduce_scores(rows, anchors, gate, scenes)

    assert paired['decision'] == 'PASS_UA_UAC_TEST'
    assert paired['contrasts']['UA_to_UAC']['net_exact_gain'] == 1
    assert paired['contrasts']['UA_to_UAC']['tp_difference'] == 6
    assert paired['candidate_pool']['scenes_with_complete_mapping_coverage'] == len(scenes)
    assert paired['continuations']['continuations_accepted'] == len(scenes)
    assert tables['UAC']['edges']['precision'] == 1.
    assert tables['UAC']['edges']['recall'] == 6 / (6 + 31 * 6)

    rows['UAC'][0]['mapping_scope'] = 'partial_common_set'
    try:
        scoring.reduce_scores(rows, anchors, gate, scenes)
    except Exception as exc:
        assert 'UA/UAC truth mapping scope differs' in str(exc)
    else:
        raise AssertionError('Paired mapping scope must be identical')
    rows['UAC'][0]['mapping_scope'] = 'full_common_set'

    rows['UAC'][0]['complete_shortlist'] = False
    rows['UAC'][0]['baseline_candidate_pool_complete'] = False
    rows['UAC'][0]['continuation_candidate_coverage_complete'] = None
    rows['UAC'][0]['continuation_candidate_pool_size'] = None
    tables, paired = scoring.reduce_scores(rows, anchors, gate, scenes)
    assert paired['decision'] == 'STOP_UA_UAC_TEST'
    assert paired['contrasts']['UA_to_UAC']['resource_exceptions']['UAC']['S0000'] == [
        'incomplete_shortlist', 'continuation_candidate_coverage']

