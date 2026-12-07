"""Score and independently replay the locked new-roster UA/UAC/UAF comparison."""

from collections import Counter
from contextlib import contextmanager
import math
import os
from types import SimpleNamespace

import run_v4_affine_replication_scoring as previous
import run_v4_ua_uac_uaf_fallback_replication_20261202 as trial
from v4_candidate_artifacts import require


ARMS = trial.ARMS
base = previous.base
_original_authorization = previous.authorization
_original_score_rows = previous.score_rows


def scored_row(scene, terminal, result, sequence, job, truth):
    status = terminal['status']
    require(status in base.COMPLETED or status in base.FAILURE or status == 'refused',
            'Unexpected terminal in UA/UAC/UAF score row')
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
    adaptive = job['arm'] in ('UAC', 'UAF')
    fallback_arm = job['arm'] == 'UAF'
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
        'reason_codes': prediction.get('reason_codes', []) if prediction is not None else [],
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
        'continuation_infeasible_replay_mappings': diagnostics.get('continuation_infeasible_replay_mappings', []),
        'continuation_infeasible_baseline_fallbacks': diagnostics.get(
            'continuation_infeasible_baseline_fallbacks', 0),
        'continuation_pool_preserved': diagnostics.get('continuation_pool_preserved'),
        'continuation_outcomes': dict(sorted(outcomes.items())),
        'continuations_started': diagnostics.get('continuations_started', 0),
        'continuations_accepted': diagnostics.get('continuations_accepted', 0),
        'continuations_rejected': diagnostics.get('continuations_rejected', 0),
        'continuations_unattempted_budget': diagnostics.get('continuations_unattempted_budget', 0),
        'continuations_numeric_errors': diagnostics.get('continuations_numeric_errors', 0),
        'continuations_deadline': diagnostics.get('continuations_deadline', 0),
        'continuations_converged_infeasible': diagnostics.get('continuations_converged_infeasible', 0),
        'continuation_budget_exhausted': diagnostics.get('continuation_budget_exhausted', False),
        'fallback_arm': fallback_arm,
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


def _pair_counts(reference, variant, roster):
    result = previous.paired_counts(reference, variant, roster)
    result['variant_win_rate_among_discordant_pairs'] = result.pop('ua_win_rate_among_discordant_pairs')
    result['variant_win_rate_among_discordant_pairs_exact_ci95'] = result.pop(
        'ua_win_rate_among_discordant_pairs_exact_ci95')
    return result


def reduce_scores(rows, anchors, gate, scenes):
    fields = ('n', 'index', 'baseline_km')
    roster = [scene['opaque_id'] for scene in scenes]
    require(tuple(tuple(scene[key] for key in fields) for scene in scenes) == trial.SLOTS
            and len(set(roster)) == len(roster) and set(anchors) == set(roster)
            and set(rows) == set(ARMS), 'Unexpected registered UA/UAC/UAF scoring roster')
    require(all(len(rows[arm]) == len(scenes)
                and [{key: row[key] for key in ('opaque_id', *fields)} for row in rows[arm]] == scenes
                for arm in ARMS), 'Incomplete or changed paired score roster')
    indexed = {arm: {row['opaque_id']: row for row in rows[arm]} for arm in ARMS}
    ua, uac, uaf = (indexed[arm] for arm in ARMS)
    missing, resources = [], {arm: {} for arm in ARMS}
    fp_increases, tp_difference = {}, 0
    new_continuation_failures, changed_continuation_failures = [], []

    for sid in roster:
        pair = [indexed[arm][sid] for arm in ARMS]
        ref, adaptive, fallback_row = pair
        edge_rows = [row['score']['edges'] for row in pair]
        require(all(edge['TP'] + edge['FN'] == edge_rows[0]['TP'] + edge_rows[0]['FN']
                    for edge in edge_rows[1:]), f'Unpaired reference-edge counts: {sid}')
        require(len({row['mapping_scope'] for row in pair}) == 1,
                f'UA/UAC/UAF truth mapping scope differs: {sid}')
        anchor = anchors[sid]
        if anchor is None:
            missing.append(sid)
        else:
            require(all(row['tracking_sha256'] == anchor and row['admitted'] == ref['admitted']
                        and row['admission_sha256'] == ref['admission_sha256']
                        and row['public_prefit_sha256'] == ref['public_prefit_sha256']
                        for row in pair), f'UA/UAC/UAF public inputs, tracking, or admission differ: {sid}')

        tp_difference += edge_rows[2]['TP'] - edge_rows[0]['TP']
        fp_delta = edge_rows[2]['FP'] - edge_rows[0]['FP']
        if fp_delta > 0:
            fp_increases[sid] = fp_delta
        for arm, row, edges in zip(ARMS, pair, edge_rows, strict=True):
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
            if arm in ('UAC', 'UAF') and row['admitted'] and row['terminal'] in base.COMPLETED:
                baseline_wall = row['baseline_solver_wall_s']
                if (baseline_wall is None or not math.isfinite(baseline_wall) or baseline_wall < 0
                        or baseline_wall > trial.adaptive_worker.adaptive.BASELINE_BUDGET_S):
                    issues.append('baseline_solver_budget')
                continuation_wall = row['continuation_wall_s']
                if (continuation_wall is None or not math.isfinite(continuation_wall) or continuation_wall < 0
                        or continuation_wall > trial.adaptive_worker.adaptive.CONTINUATION_BUDGET_S):
                    issues.append('continuation_budget')
                pool_size, output_size = (row['continuation_candidate_pool_size'],
                                          row['continuation_output_pool_size'])
                if (row['baseline_candidate_pool_complete'] is not True
                        or row['continuation_candidate_coverage_complete'] is not True
                        or type(pool_size) is not int or pool_size < 0
                        or type(output_size) is not int or output_size < 0 or output_size > pool_size):
                    issues.append('continuation_candidate_coverage')
            if arm == 'UAF' and row['continuation_candidate_pool_size'] is not None:
                if (row['continuation_pool_preserved'] is not True
                        or row['continuation_infeasible_baseline_fallbacks']
                        != len(row['continuation_infeasible_replay_mappings'])):
                    issues.append('infeasible_replay_fallback_accounting')
            if issues:
                resources[arm][sid] = issues

        for key in ('continuations_deadline', 'continuations_numeric_errors',
                    'continuation_budget_exhausted'):
            if fallback_row[key] != adaptive[key]:
                changed_continuation_failures.append(sid)
            if fallback_row[key]:
                new_continuation_failures.append(sid)

    primary = base._compare('UA', 'UAF', ua, uaf, roster, missing, None)
    mechanism = base._compare('UAC', 'UAF', uac, uaf, roster, missing, None)
    primary.pop('new_append_fallbacks', None)
    mechanism.pop('new_append_fallbacks', None)
    primary.update(tp_difference=tp_difference, scenes_with_fp_increase=fp_increases,
                   resource_exceptions=resources, **_paired_changes(ua, uaf, roster))
    mechanism.update(**_paired_changes(uac, uaf, roster),
                     continuation_failure_diagnostics_changed=sorted(set(changed_continuation_failures)))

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
        'uac_output_mapping_rows': sum(row['continuation_output_pool_size'] or 0 for row in rows['UAC']),
        'uaf_output_mapping_rows': sum(row['continuation_output_pool_size'] or 0 for row in rows['UAF']),
        'eliminated_infeasible_mappings': sum(len(row['continuation_eliminated_mappings']) for row in rows['UAC']),
        'uac_other_fallback_mappings': sum(len(row['continuation_fallback_mappings']) for row in rows['UAC']),
        'uaf_other_fallback_mappings': sum(
            max(0, len(row['continuation_fallback_mappings']) - len(row['continuation_infeasible_replay_mappings']))
            for row in rows['UAF']),
        'uaf_infeasible_replay_restorations': sum(
            row['continuation_infeasible_baseline_fallbacks'] for row in rows['UAF']),
        'scenes_with_infeasible_replay_restoration': sum(
            bool(row['continuation_infeasible_replay_mappings']) for row in rows['UAF']),
        'budget_exhausted_scenes': sum(row['continuation_budget_exhausted'] is True for row in rows['UAC']),
        'outcomes': dict(sorted(outcome_totals.items())),
    }

    stop = primary['stop_reasons']
    if primary['net_exact_gain'] < gate['minimum_exact_scene_gain']:
        stop.append('insufficient_exact_scene_gain')
    if primary['lost']:
        stop.append('previously_exact_scene_lost')
    if primary['fp_difference'] > gate['maximum_fp_increase']:
        stop.append('false_positive_increase')
    if tp_difference < gate['minimum_net_tp_gain']:
        stop.append('insufficient_net_tp_gain')
    if new_continuation_failures:
        stop.append('new_continuation_runtime_or_numeric_failure')
    if changed_continuation_failures:
        stop.append('uaf_changed_uac_continuation_failure_status')
    all_new_failures = sorted(set(primary['new_runtime_or_numeric_failures'])
                              | set(new_continuation_failures))
    primary['new_continuation_runtime_or_numeric_failures'] = sorted(set(new_continuation_failures))
    primary['new_runtime_or_numeric_failures'] = all_new_failures
    primary['uaf_uac_continuation_failure_status_changed'] = sorted(set(changed_continuation_failures))
    if missing and gate['same_public_input_and_prefit_detection_required']:
        stop.append('missing_public_prefit_input_receipt')
    new_resource_exceptions = sorted(
        sid for sid in roster if set(resources['UAF'].get(sid, ())) - set(resources['UA'].get(sid, ())))
    primary['new_resource_exceptions'] = new_resource_exceptions
    if new_resource_exceptions:
        stop.append('new_resource_exception')
    if len(all_new_failures) > gate['maximum_new_runtime_or_numeric_failures']:
        stop.append('new_runtime_or_numeric_failure')

    strata = {'all': _pair_counts(ua, uaf, roster)}
    for n in (6, 8):
        strata[f'N{n}'] = _pair_counts(ua, uaf, [sid for sid in roster if ua[sid]['n'] == n])
        for baseline in (.3, 3.):
            cell = [sid for sid in roster if (ua[sid]['n'], ua[sid]['baseline_km']) == (n, baseline)]
            strata[f'N{n}_{baseline}km'] = _pair_counts(ua, uaf, cell)

    tables = {arm: base._table(rows[arm]) for arm in ARMS}
    tables['UAC'].update(
        continuation_outcomes=dict(sorted(outcome_totals.items())),
        continuation_totals=continuation_totals, continuation_candidate_pool=pool,
        baseline_solver_wall_s=base._timing(row['baseline_solver_wall_s'] for row in rows['UAC']),
        continuation_wall_s=base._timing(row['continuation_wall_s'] for row in rows['UAC']),
    )
    tables['UAF'].update(
        infeasible_replay_restorations=pool['uaf_infeasible_replay_restorations'],
        scenes_with_infeasible_replay_restoration=pool['scenes_with_infeasible_replay_restoration'],
        baseline_solver_wall_s=base._timing(row['baseline_solver_wall_s'] for row in rows['UAF']),
        continuation_wall_s=base._timing(row['continuation_wall_s'] for row in rows['UAF']),
    )
    require(primary['net_exact_gain'] == tables['UAF']['scene_exact'] - tables['UA']['scene_exact']
            and primary['fp_difference'] == tables['UAF']['edges']['FP'] - tables['UA']['edges']['FP']
            and tp_difference == tables['UAF']['edges']['TP'] - tables['UA']['edges']['TP'],
            'Paired totals differ from arm totals')
    decision = gate['decisions']['fail' if stop else 'pass']
    return tables, {'contrasts': {'UA_to_UAF': primary, 'UAC_to_UAF': mechanism},
                    'strata': strata, 'continuations': continuation_totals,
                    'continuation_outcomes': dict(sorted(outcome_totals.items())),
                    'candidate_pool': pool, 'decision': decision}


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
