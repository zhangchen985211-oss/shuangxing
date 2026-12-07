"""Score and independently replay the locked new-roster UA/UAC comparison."""

from collections import Counter
from contextlib import contextmanager
import math
import os
from types import SimpleNamespace

import run_v4_affine_replication_scoring as previous
import run_v4_ua_uac_adaptive_replication_20261202 as trial
from v4_candidate_artifacts import require


ARMS = trial.ARMS
base = previous.base
_original_authorization = previous.authorization
_original_score_rows = previous.score_rows


def scored_row(scene, terminal, result, sequence, job, truth):
    status = terminal['status']
    require(status in base.COMPLETED or status in base.FAILURE or status == 'refused',
            'Unexpected terminal in UA/UAC score row')
    score = base.score_terminal(terminal, result, truth, base.PRIMARY_EXPOSURES)
    batch = tracking = prediction = None
    tracking_sha256 = None
    if result is not None:
        tracking = result['tracking']
        batch, decision = base.admitted(tracking, sequence.camera, job)
        require(decision == result['admission'], 'Scoring admission replay differs')
        prediction = result['prediction']
        tracking_sha256 = trial.affine.sha256(trial.affine.canonical_json(tracking)).hexdigest()

    diagnostics = prediction.get('diagnostics', {}) if prediction is not None else {}
    mapping, mapping_scope = base.target_mapping(score, batch)
    beam = [tuple(row['mapping_columns']) for row in diagnostics.get('ranked_beam', ())]
    fits = [tuple(row['mapping_columns']) for row in diagnostics.get('candidates', ())]
    adaptive = job['arm'] == 'UAC'
    baseline_state = diagnostics.get('uniform_refit', {}).get('state')
    baseline_pool_complete = baseline_state in ('complete', 'no_baseline_pose')
    traces = diagnostics.get('continuation_traces', [])
    pool_size = diagnostics.get('continuation_candidate_pool_size')
    output_size = diagnostics.get('continuation_output_pool_size')
    continuation_complete = True
    if adaptive:
        continuation_complete = (diagnostics.get('continuation_candidate_coverage_complete') is True
                                 and isinstance(traces, list) and type(pool_size) is int
                                 and pool_size == len(traces) and type(output_size) is int
                                 and output_size == len(fits))
    if adaptive:
        baseline_complete = baseline_pool_complete
        complete = (status in base.COMPLETED and baseline_complete and continuation_complete
                    and len(set(beam)) == len(beam) == diagnostics.get('mappings_completed') == 32
                    and len(set(fits)) == len(fits) == diagnostics.get('feasible_mappings')
                    and set(fits) <= set(beam))
    else:
        complete = (status in base.COMPLETED and not diagnostics.get('timed_out')
                    and len(set(beam)) == len(beam) == diagnostics.get('mappings_completed') == 32
                    and len(set(fits)) == len(fits) == diagnostics.get('feasible_mappings')
                    and set(fits) <= set(beam))
    if complete:
        require((status == 'candidate') == bool(fits), 'Completed shortlist terminal and feasible rows differ')
    fate = base._fate(status, mapping, mapping_scope, beam, fits)
    require(score['scene_exact'] == (fate == 'selected'),
            'Truth-edge scoring and independently reconstructed mapping fate differ')
    covers_truth = mapping_scope == 'full_common_set' and mapping in beam
    compact = {key: score[key] for key in ('scene_exact', 'edges', 'losses')}
    compact['edges'] = {key: score['edges'][key] for key in ('TP', 'FP', 'FN')}
    extra_errors = diagnostics.get('uniform_refit', {}).get('extra_refinement_errors', 0) if adaptive else 0
    anchor = None
    admission = None
    if result is not None:
        frames = result['frontend_refit']['baseline_frames']
        anchor = trial.artifacts._sha({'arrays': result['arrays'], 'prefit_frames': frames})
        admission = result['admission']
    outcomes = Counter(trace.get('outcome', 'missing_outcome') for trace in traces)
    return {
        **scene,
        'terminal': status,
        'score': compact,
        'admitted': batch is not None,
        'tracking_sha256': tracking_sha256,
        'mapping_scope': mapping_scope,
        'fate': fate,
        'covers_truth': covers_truth,
        'complete_shortlist': complete,
        'has_saved_truth_pose': mapping_scope == 'full_common_set' and mapping in fits,
        'truth_shortlist_position': beam.index(mapping) + 1 if covers_truth else None,
        'shortlist_size': len(beam),
        'affine_wall_s': diagnostics.get('affine_shortlist', {}).get('wall_s'),
        'refinement_errors': (diagnostics.get('refinement_errors') or 0) + extra_errors,
        'extra_refinement_errors': extra_errors,
        'slots_replaced': None,
        'candidate_append_state': None,
        'candidate_append_proposed': 0,
        'candidate_append_committed': 0,
        'candidate_append_elapsed_s': None,
        'commit_wall_s': terminal.get('verified_commit_wall_s'),
        'worker_wall_s': terminal.get('process_wall_s'),
        'phase_s': result['phase_s'] if result is not None else None,
        'worker_peak_rss_kib': result['resources']['worker_peak_rss_kib'] if result is not None else None,
        'public_prefit_sha256': anchor,
        'admission_sha256': trial.artifacts._sha(admission) if admission is not None else None,
        'baseline_solver_wall_s': diagnostics.get('baseline_elapsed_s'),
        'continuation_wall_s': diagnostics.get('continuation_wall_s'),
        'continuation_candidate_pool_size': diagnostics.get('continuation_candidate_pool_size'),
        'continuation_output_pool_size': diagnostics.get('continuation_output_pool_size'),
        'baseline_candidate_pool_complete': baseline_pool_complete if adaptive else None,
        'continuation_candidate_coverage_complete': diagnostics.get('continuation_candidate_coverage_complete'),
        'continuation_eliminated_mappings': diagnostics.get('continuation_eliminated_mappings', []),
        'continuation_fallback_mappings': diagnostics.get('continuation_fallback_mappings', []),
        'continuation_outcomes': dict(sorted(outcomes.items())),
        'continuations_started': diagnostics.get('continuations_started', 0),
        'continuations_accepted': diagnostics.get('continuations_accepted', 0),
        'continuations_rejected': diagnostics.get('continuations_rejected', 0),
        'continuations_unattempted_budget': diagnostics.get('continuations_unattempted_budget', 0),
        'continuations_numeric_errors': diagnostics.get('continuations_numeric_errors', 0),
        'continuations_deadline': diagnostics.get('continuations_deadline', 0),
        'continuations_converged_infeasible': diagnostics.get('continuations_converged_infeasible', 0),
        'continuation_budget_exhausted': diagnostics.get('continuation_budget_exhausted', False),
    }


def _paired_changes(left, right, roster):
    bound = [sid for sid in roster if left[sid]['public_prefit_sha256'] and right[sid]['public_prefit_sha256']]
    return {
        'tracking_changed': [sid for sid in bound if left[sid]['tracking_sha256'] != right[sid]['tracking_sha256']],
        'public_prefit_changed': [sid for sid in bound
                                  if left[sid]['public_prefit_sha256'] != right[sid]['public_prefit_sha256']],
        'admission_receipt_changed': [sid for sid in bound if left[sid]['admission_sha256'] != right[sid]['admission_sha256']],
        'newly_admitted': [sid for sid in bound if not left[sid]['admitted'] and right[sid]['admitted']],
        'newly_refused': [sid for sid in bound if left[sid]['admitted'] and not right[sid]['admitted']],
    }


def _paired_counts(left, right, roster):
    result = previous.paired_counts(left, right, roster)
    result['uac_win_rate_among_discordant_pairs'] = result.pop('ua_win_rate_among_discordant_pairs')
    result['uac_win_rate_among_discordant_pairs_exact_ci95'] = result.pop(
        'ua_win_rate_among_discordant_pairs_exact_ci95')
    return result


def reduce_scores(rows, anchors, gate, scenes):
    fields = ('n', 'index', 'baseline_km')
    roster = [scene['opaque_id'] for scene in scenes]
    require(tuple(tuple(scene[key] for key in fields) for scene in scenes) == trial.SLOTS
            and len(set(roster)) == len(roster) and set(anchors) == set(roster)
            and set(rows) == set(ARMS), 'Unexpected registered UA/UAC scoring roster')
    require(all(len(rows[arm]) == len(scenes)
                and [{key: row[key] for key in ('opaque_id', *fields)} for row in rows[arm]] == scenes
                for arm in ARMS), 'Incomplete or changed paired score roster')
    ua, uac = ({row['opaque_id']: row for row in rows[arm]} for arm in ARMS)
    missing, fp_increases, resources = [], {}, {arm: {} for arm in ARMS}
    tp_difference = 0
    for sid in roster:
        left, right = ua[sid], uac[sid]
        left_edges, right_edges = left['score']['edges'], right['score']['edges']
        require(left_edges['TP'] + left_edges['FN'] == right_edges['TP'] + right_edges['FN'],
                f'Unpaired reference-edge counts: {sid}')
        require(left['mapping_scope'] == right['mapping_scope'],
                f'UA/UAC truth mapping scope differs: {sid}')
        anchor = anchors[sid]
        if anchor is None:
            require(left['public_prefit_sha256'] is None or right['public_prefit_sha256'] is None,
                    f'Missing shared anchor despite two validated receipts: {sid}')
            missing.append(sid)
        else:
            require(left['tracking_sha256'] == right['tracking_sha256'] == anchor
                    and left['admitted'] == right['admitted']
                    and left['admission_sha256'] == right['admission_sha256']
                    and left['public_prefit_sha256'] == right['public_prefit_sha256'],
                    f'UA/UAC public inputs, tracking, or admission differ: {sid}')
        tp_difference += right_edges['TP'] - left_edges['TP']
        fp_delta = right_edges['FP'] - left_edges['FP']
        if fp_delta > 0:
            fp_increases[sid] = fp_delta

        for arm, row in zip(ARMS, (left, right), strict=True):
            edges = row['score']['edges']
            if row['terminal'] != 'candidate':
                require(not (edges['TP'] or edges['FP'] or row['score']['scene_exact']),
                        f'Noncandidate reported output: {arm}/{sid}')
            issues = []
            seconds = row['commit_wall_s']
            if seconds is None or not math.isfinite(seconds) or not 0 < seconds < gate['commit_wall_limit_s']:
                issues.append('no_in_budget_verified_commit')
            if row['terminal'] in ('wall_timeout', 'solver_timeout'):
                issues.append(row['terminal'])
            if row['admitted'] and row['terminal'] in base.COMPLETED and not row['complete_shortlist']:
                issues.append('incomplete_shortlist')
            seconds = row['affine_wall_s']
            if row['admitted'] and (seconds is None or not math.isfinite(seconds)
                                    or not 0 <= seconds < gate['affine_wall_limit_s']):
                issues.append('affine_stage_budget')
            if arm == 'UAC' and row['admitted'] and row['terminal'] in base.COMPLETED:
                baseline_wall = row['baseline_solver_wall_s']
                if (baseline_wall is None or not math.isfinite(baseline_wall)
                        or baseline_wall < 0
                        or baseline_wall > trial.adaptive_worker.adaptive.BASELINE_BUDGET_S):
                    issues.append('baseline_solver_budget')
                continuation_wall = row['continuation_wall_s']
                if (continuation_wall is None or not math.isfinite(continuation_wall)
                        or continuation_wall < 0
                        or continuation_wall > trial.adaptive_worker.adaptive.CONTINUATION_BUDGET_S):
                    issues.append('continuation_budget')
                pool_size = row['continuation_candidate_pool_size']
                output_size = row['continuation_output_pool_size']
                if (row['baseline_candidate_pool_complete'] is not True
                        or row['continuation_candidate_coverage_complete'] is not True
                        or type(pool_size) is not int or pool_size < 0
                        or type(output_size) is not int or output_size < 0 or output_size > pool_size):
                    issues.append('continuation_candidate_coverage')
            if issues:
                resources[arm][sid] = issues

    contrast = base._compare(*ARMS, ua, uac, roster, missing, gate)
    contrast.pop('new_append_fallbacks', None)
    contrast.update(tp_difference=tp_difference, scenes_with_fp_increase=fp_increases,
                    resource_exceptions=resources, **_paired_changes(ua, uac, roster))
    stop = contrast['stop_reasons']
    if missing and gate['same_public_input_and_prefit_detection_required']:
        stop.append('missing_public_prefit_input_receipt')
    if tp_difference < gate['minimum_net_tp_gain']:
        stop.append('insufficient_net_tp_gain')
    if len(fp_increases) > gate['scenes_allowed_to_increase_fp']:
        stop.append('per_scene_false_positive_increase')
    if any(resources.values()):
        stop.append('resource_gate_failed')

    continuation_failures = [sid for sid in roster if uac[sid]['continuations_numeric_errors']
                             or uac[sid]['continuations_deadline']]
    contrast['new_continuation_runtime_or_numeric_failures'] = continuation_failures
    combined_failures = sorted(set(contrast['new_runtime_or_numeric_failures']) | set(continuation_failures))
    contrast['new_runtime_or_numeric_failures'] = combined_failures
    if len(combined_failures) > gate['maximum_new_runtime_or_numeric_failures'] \
            and 'new_runtime_or_numeric_failure' not in stop:
        stop.append('new_runtime_or_numeric_failure')

    continuation_totals = {
        key: sum(row[key] or 0 for row in rows['UAC'])
        for key in ('continuations_started', 'continuations_accepted', 'continuations_rejected',
                    'continuations_unattempted_budget', 'continuations_numeric_errors',
                    'continuations_deadline', 'continuations_converged_infeasible')
    }
    outcome_totals = Counter()
    for row in rows['UAC']:
        outcome_totals.update(row['continuation_outcomes'])
    pool = {
        'scenes_with_continuation_diagnostics': sum(row['continuation_candidate_pool_size'] is not None
                                                    for row in rows['UAC']),
        'scenes_with_complete_baseline_pool': sum(row['baseline_candidate_pool_complete'] is True
                                                  for row in rows['UAC']),
        'scenes_with_incomplete_baseline_pool': sum(row['baseline_candidate_pool_complete'] is False
                                                   for row in rows['UAC']),
        'scenes_with_complete_mapping_coverage': sum(row['continuation_candidate_coverage_complete'] is True
                                                    for row in rows['UAC']),
        'baseline_mapping_rows': sum(row['continuation_candidate_pool_size'] or 0 for row in rows['UAC']),
        'output_mapping_rows': sum(row['continuation_output_pool_size'] or 0 for row in rows['UAC']),
        'eliminated_infeasible_mappings': sum(len(row['continuation_eliminated_mappings']) for row in rows['UAC']),
        'fallback_mappings': sum(len(row['continuation_fallback_mappings']) for row in rows['UAC']),
        'budget_exhausted_scenes': sum(row['continuation_budget_exhausted'] is True for row in rows['UAC']),
        'outcomes': dict(sorted(outcome_totals.items())),
    }
    strata = {'all': _paired_counts(ua, uac, roster)}
    for n in (6, 8):
        strata[f'N{n}'] = _paired_counts(ua, uac, [sid for sid in roster if ua[sid]['n'] == n])
        for baseline in (.3, 3.):
            cell = [sid for sid in roster if (ua[sid]['n'], ua[sid]['baseline_km']) == (n, baseline)]
            strata[f'N{n}_{baseline}km'] = _paired_counts(ua, uac, cell)

    tables = {arm: base._table(rows[arm]) for arm in ARMS}
    tables['UAC'].update(
        continuation_outcomes=dict(sorted(outcome_totals.items())),
        continuation_totals=continuation_totals,
        continuation_candidate_pool=pool,
        baseline_solver_wall_s=base._timing(row['baseline_solver_wall_s'] for row in rows['UAC']),
        continuation_wall_s=base._timing(row['continuation_wall_s'] for row in rows['UAC']),
    )
    require(contrast['net_exact_gain'] == tables['UAC']['scene_exact'] - tables['UA']['scene_exact']
            and contrast['fp_difference'] == tables['UAC']['edges']['FP'] - tables['UA']['edges']['FP']
            and tp_difference == tables['UAC']['edges']['TP'] - tables['UA']['edges']['TP'],
            'Paired totals differ from arm totals')
    return tables, {'contrasts': {'UA_to_UAC': contrast}, 'strata': strata,
                    'continuations': continuation_totals,
                    'continuation_outcomes': dict(sorted(outcome_totals.items())),
                    'candidate_pool': pool,
                    'decision': gate['decisions']['fail' if stop else 'pass']}


def authorization(reg, verification, files):
    auth = _original_authorization(reg, verification, files)
    return {**auth, 'kind': f'{trial.ID}_locked_scoring_v1'}


def score_rows(reg, lock, receipts, auth, phase):
    with trial.bind(previous, affine=SimpleNamespace(scored_row=scored_row), reduce_scores=reduce_scores):
        report = _original_score_rows(reg, {**lock, 'shared_tracking_sha256': lock[trial.SHARED]},
                                      receipts, auth, phase)
    return {**report, 'kind': f'{trial.ID}_locked_evaluation_v1'}


@contextmanager
def scoring_scope():
    with trial.bind(previous, trial=trial, generation=trial.generation, ARMS=ARMS,
                    authorization=authorization, score_rows=score_rows):
        yield


if __name__ == '__main__':
    os.umask(0o077)
    with trial.patched_bridge_guard(), scoring_scope():
        previous.main()
