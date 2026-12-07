"""Score and independently replay the locked new-roster C/raw-UA comparison."""

from collections import Counter
from contextlib import contextmanager
import math
import os
from types import SimpleNamespace

import run_v4_affine_replication_scoring as previous
import run_v4_c_ua_independent_replication_v3_20261201 as trial
from v4_candidate_artifacts import require


ARMS = trial.ARMS
base = previous.base
_original_authorization = previous.authorization
_original_score_rows = previous.score_rows


def scored_row(scene, terminal, result, sequence, job, truth):
    if job['arm'] == 'C':
        row = {**base.scored_row(scene, terminal, result, sequence, job, truth),
               'affine_wall_s': None, 'affine_selection': None, 'affine_input_state': None}
    else:
        row = trial.affine.scored_row(scene, terminal, result, sequence, job, truth)
    anchor = None
    admission = None
    if result is not None:
        frames = (result['tracking']['frames'] if job['arm'] == 'C'
                  else result['frontend_refit']['baseline_frames'])
        anchor = trial.artifacts._sha({'arrays': result['arrays'], 'prefit_frames': frames})
        admission = result['admission']
    return {**row, 'public_prefit_sha256': anchor,
            'admission_sha256': trial.artifacts._sha(admission) if admission is not None else None,
            'admission_reasons': admission['reasons'] if admission is not None else None,
            'actual_track_counts': admission['actual_track_counts'] if admission is not None else None,
            'complete_track_counts': admission['complete_track_counts'] if admission is not None else None}


def _paired_changes(left, right, roster):
    bound = [sid for sid in roster if left[sid]['public_prefit_sha256'] and right[sid]['public_prefit_sha256']]
    return {
        'tracking_changed': [sid for sid in bound if left[sid]['tracking_sha256'] != right[sid]['tracking_sha256']],
        'admission_receipt_changed': [sid for sid in bound if left[sid]['admission_sha256'] != right[sid]['admission_sha256']],
        'newly_admitted': [sid for sid in bound if not left[sid]['admitted'] and right[sid]['admitted']],
        'newly_refused': [sid for sid in bound if left[sid]['admitted'] and not right[sid]['admitted']],
    }


def reduce_scores(rows, anchors, gate, scenes):
    fields = ('n', 'index', 'baseline_km')
    roster = [scene['opaque_id'] for scene in scenes]
    require(tuple(tuple(scene[key] for key in fields) for scene in scenes) == trial.SLOTS
            and len(set(roster)) == len(roster) and set(anchors) == set(roster) and set(rows) == set(ARMS),
            'Unexpected registered scoring roster')
    require(all([{k: r[k] for k in ('opaque_id', *fields)} for r in rows[arm]] == scenes for arm in ARMS),
            'Incomplete or changed paired score roster')
    c, ua = ({row['opaque_id']: row for row in rows[arm]} for arm in ARMS)
    missing, increases, resources = [], {}, {arm: {} for arm in ARMS}
    tp_difference = 0
    for sid in roster:
        left, right = c[sid], ua[sid]
        left_edges, right_edges = left['score']['edges'], right['score']['edges']
        require(left_edges['TP'] + left_edges['FN'] == right_edges['TP'] + right_edges['FN'],
                f'Unpaired reference-edge counts: {sid}')
        anchor = anchors[sid]
        if anchor is None:
            require(left['public_prefit_sha256'] is None or right['public_prefit_sha256'] is None,
                    f'Missing shared anchor despite two validated receipts: {sid}')
            missing.append(sid)
        else:
            require(anchor == left['public_prefit_sha256'] == right['public_prefit_sha256'],
                    f'Unpaired scored public inputs or prefit detection: {sid}')
        tp_difference += right_edges['TP'] - left_edges['TP']
        fp_delta = right_edges['FP'] - left_edges['FP']
        if fp_delta > 0:
            increases[sid] = fp_delta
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
            seconds = row['affine_wall_s']
            if seconds is not None and (not math.isfinite(seconds) or not 0 <= seconds < gate['affine_wall_limit_s']):
                issues.append('affine_stage_budget')
            if issues:
                resources[arm][sid] = issues

    contrast = base._compare(*ARMS, c, ua, roster, missing, gate)
    del contrast['new_append_fallbacks']
    contrast.update(tp_difference=tp_difference, scenes_with_fp_increase=increases, resource_exceptions=resources,
                    **_paired_changes(c, ua, roster))
    stop = contrast['stop_reasons']
    if missing and gate['same_public_input_and_prefit_detection_required']:
        stop.append('missing_public_prefit_input_receipt')
    if tp_difference < gate['minimum_net_tp_gain']:
        stop.append('insufficient_net_tp_gain')
    if len(increases) > gate['scenes_allowed_to_increase_fp']:
        stop.append('per_scene_false_positive_increase')
    if any(resources.values()):
        stop.append('resource_gate_failed')

    strata = {'all': previous.paired_counts(c, ua, roster)}
    for n in (6, 8):
        strata[f'N{n}'] = previous.paired_counts(c, ua, [sid for sid in roster if c[sid]['n'] == n])
        for baseline in (.3, 3.):
            cell = [sid for sid in roster if (c[sid]['n'], c[sid]['baseline_km']) == (n, baseline)]
            strata[f'N{n}_{baseline}km'] = previous.paired_counts(c, ua, cell)
    tables = {arm: base._table(rows[arm]) for arm in ARMS}
    tables['UA'].update(affine_input_states=dict(Counter(r['affine_input_state'] or r['terminal'] for r in rows['UA'])),
                        affine_wall_s=base._timing(r['affine_wall_s'] for r in rows['UA']))
    require(contrast['net_exact_gain'] == tables['UA']['scene_exact'] - tables['C']['scene_exact']
            and contrast['fp_difference'] == tables['UA']['edges']['FP'] - tables['C']['edges']['FP']
            and tp_difference == tables['UA']['edges']['TP'] - tables['C']['edges']['TP'], 'Paired totals differ from arm totals')
    return tables, {'contrasts': {'C_to_UA': contrast}, 'strata': strata,
                    'decision': gate['decisions']['fail' if stop else 'pass']}


def authorization(reg, verification, files):
    auth = _original_authorization(reg, verification, files)
    return {**auth, 'kind': f'{trial.ID}_locked_scoring_v1'}


def score_rows(reg, lock, receipts, auth, phase):
    with trial.bind(previous, affine=SimpleNamespace(scored_row=scored_row), reduce_scores=reduce_scores):
        report = _original_score_rows(reg, {**lock, 'shared_tracking_sha256': lock[trial.SHARED]}, receipts, auth, phase)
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
