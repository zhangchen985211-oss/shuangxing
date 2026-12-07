"""Audit the expanded C/L result from frozen scores and public worker receipts."""

import argparse
from collections import Counter
import os
from statistics import median

from audit_v4_fresh_dev_arms_20261123 import fate, target_mapping
from dualstar.io.v4_reader import _camera
import run_v4_fresh_dev_cl_20261124 as runner
import run_v4_fresh_dev_cl_scoring_20261124 as scorer
from v4_candidate_artifacts import digest, load, require, write
import v4_fresh_dev_cl as cl


OUTPUT = runner.ROOT / 'reports/20261124_v4_fresh_dev_cl_arms_v1_diagnostics.json'
SCORE_LOG = runner.ROOT / 'runs/logs/20261124_v4_fresh_dev_cl_scoring_screen.log'


def _counts(values):
    return dict(sorted(Counter(values).items()))


def _time(values):
    values = [value for value in values if value is not None]
    return {'count': len(values), 'median_s': median(values) if values else None,
            'max_s': max(values) if values else None}


def _scene_arm(reg, arm, terminal, result, camera, item):
    score = item['score']
    status = terminal['status']
    require(item['terminal'] == status, 'Terminal differs from frozen score')
    batch = None
    if result is not None:
        batch, decision = scorer.admitted(result['tracking'], camera, reg['jobs'][arm])
        require(result['admission'] == decision, 'Admission differs from public receipt')
    n = len(batch.ids_a) if batch is not None else None
    require(n == item['admitted_n'], 'Actual N differs from frozen score')
    mapping, scope = target_mapping(score, batch)
    outcome = fate(status, result['prediction'] if result is not None else None, mapping,
                   scope=scope, scene_exact=score['scene_exact'])
    if score['scene_exact']:
        failure = None
    elif status != 'candidate':
        failure = status
    elif scope != 'full_common_set':
        failure = scope
    else:
        failure = outcome['state']
    return {'terminal': status, 'scene_exact': score['scene_exact'], 'actual_n': n,
            'reference_mapping_scope': scope, 'failure_class': failure, 'fate': outcome,
            'visible_common_target_count': len(score['common_ids']),
            'admission_reasons': item['admission_reasons'], 'losses': score['losses'],
            'diagnostics': item['diagnostics'], 'timing': item['timing']}


def _arm_summary(rows):
    full = [row for row in rows if row['reference_mapping_scope'] == 'full_common_set']
    return {
        'families': len(rows),
        'actual_n': _counts(str(row['actual_n']) if row['actual_n'] is not None else 'not_admitted'
                           for row in rows),
        'reference_mapping_scope': _counts(row['reference_mapping_scope'] for row in rows),
        'failed_scene_classes': _counts(row['failure_class'] for row in rows if row['failure_class']),
        'full_reference_in_saved_shortlist': sum(row['fate'].get('shortlist_position') is not None for row in full),
        'full_reference_selected': sum(row['scene_exact'] for row in full),
        'admitted_full_common_reference_families': len(full),
        'unmeasured_loss_families': sum(row['losses'] is None for row in rows),
        'losses': {name: sum(row['losses'][name] for row in rows if row['losses'] is not None)
                   for name in ('front_end', 'admission', 'association_misses', 'extra_edges')},
        'loo_states': _counts(row['diagnostics']['loo_state'] for row in rows
                              if row['diagnostics']['loo_state'] is not None),
        'terminal_wall': _time(row['timing']['terminal_wall_s'] for row in rows),
        'verified_commit_wall': _time(row['timing']['verified_commit_wall_s'] for row in rows),
        'ranking_wall': _time(row['diagnostics']['rank_wall_s'] for row in rows),
        'phase_times': {name: _time(row['timing']['phase_s'].get(name) for row in rows
                                    if row['timing']['phase_s'] is not None)
                        for name in ('setup_read_pair_and_digest', 'frontend_admission', 'solver')},
        'by_actual_n': {
            str(n): {'verified_commit_wall': _time(row['timing']['verified_commit_wall_s'] for row in rows
                                                  if row['actual_n'] == n),
                     'ranking_wall': _time(row['diagnostics']['rank_wall_s'] for row in rows
                                           if row['actual_n'] == n)}
            for n in sorted({row['actual_n'] for row in rows if row['actual_n'] is not None})},
    }


def _paired_groups(scenes, rows, table):
    # These are descriptive breakdowns of the frozen comparison, not extra gates.
    groups = {'all': set(scenes)}
    for n, baseline in scorer.CELLS:
        groups[f'n{n}_baseline_{baseline:g}km'] = {
            sid for sid, row in scenes.items() if (row['n'], row['baseline_km']) == (n, baseline)}
    for baseline in (.3, 3.):
        groups[f'baseline_{baseline:g}km'] = {sid for sid, row in scenes.items() if row['baseline_km'] == baseline}
    names = ('gained', 'lost', 'new_failures', 'new_loo_rank_budget_fallbacks',
             'new_numeric_failures', 'new_solver_timeouts', 'new_wall_timeouts', 'new_worker_failures')
    return {
        name: {'metrics': {arm: scorer._summary_core([item for item in rows[arm] if item['opaque_id'] in ids])
                           for arm in cl.ARMS},
               **{key: [sid for sid in table[key] if sid in ids] for key in names}}
        for name, ids in groups.items()
    }


def audit():
    evaluation_path = runner.RUN / 'evaluation.json'
    lock_path = runner.RUN / 'evaluation_lock.json'
    evaluation_sha = digest(evaluation_path)
    require(SCORE_LOG.with_suffix('.log.exit').read_text().strip() == '0'
            and f'C/L 独立评分复验通过 {evaluation_sha}' in SCORE_LOG.read_text(),
            'Missing successful scoring replay evidence')
    runner._verify()
    reg, evaluation = load(runner.REG), load(evaluation_path)
    lock = load(lock_path)
    require(lock == scorer._evaluation_lock(reg)
            and lock['evaluation_sha256'] == evaluation_sha
            and evaluation['prediction_lock_sha256'] == lock['prediction_lock_sha256']
            and evaluation['registration_sha256'] == lock['registration_sha256']
            and evaluation['public_eligibility_sha256'] == lock['public_eligibility_sha256']
            and list(cl.ARMS) == evaluation['arms']
            and all([row['opaque_id'] for row in evaluation['rows'][arm]] == reg['roster'] for arm in cl.ARMS),
            'Audit requires a C/L-complete frozen evaluation')
    eligibility = load(runner.RUN / scorer.ELIGIBILITY)
    require(all([row['opaque_id'] for row in evaluation['conditional_rows'][arm]]
                == eligibility['conditional_roster'] for arm in cl.ARMS), 'Conditional roster differs from lock')
    scenes = {row['opaque_id']: row for row in reg['scenes']}
    rows = {}
    for index, sid in enumerate(reg['roster']):
        terminals, results = scorer._public_receipts(sid)
        camera = _camera(runner.PUBLIC / sid / 'algorithm_input/camera.json')
        rows[sid] = {'design_n': scenes[sid]['n'], 'baseline_km': scenes[sid]['baseline_km'],
                     'three_epoch_eligibility': eligibility['eligibility'][sid],
                     'arms': {arm: _scene_arm(reg, arm, terminals[arm], results[arm], camera,
                                              evaluation['rows'][arm][index]) for arm in cl.ARMS}}
    strata = {
        f'n{n}_baseline_{baseline:g}km': [row for row in rows.values()
                                        if row['design_n'] == n and row['baseline_km'] == baseline]
        for n, baseline in scorer.CELLS}
    strata.update({f'baseline_{baseline:g}km': [row for row in rows.values() if row['baseline_km'] == baseline]
                   for baseline in (.3, 3.)})
    strata['all'] = list(rows.values())
    require(lock == scorer._evaluation_lock(reg), 'Frozen evaluation changed during diagnostics')
    return {'scope': 'post_lock_cl_development_diagnostics_only', 'method_rerun': False,
            'truth_archives_reopened': False, 'formal_assets_accessed': False,
            'inference_scope': evaluation['inference_scope'],
            'audit_source_sha256': {
                name: digest(runner.ROOT / name) for name in (
                    'scripts/audit_v4_fresh_dev_cl_20261124.py',
                    'scripts/run_v4_fresh_dev_cl_audit_screen_20261124.sh',
                    'scripts/audit_v4_fresh_dev_arms_20261123.py')},
            'registration_sha256': lock['registration_sha256'], 'prediction_lock_sha256': lock['prediction_lock_sha256'],
            'evaluation_sha256': evaluation_sha, 'evaluation_lock_sha256': digest(lock_path),
            'score_replay_log_sha256': digest(SCORE_LOG), 'scenes': rows,
            'primary_paired_groups': _paired_groups(scenes, evaluation['rows'],
                                                    evaluation['primary_comparisons']['L_vs_C']),
            'conditional_paired_groups': _paired_groups(scenes, evaluation['conditional_rows'],
                                                        evaluation['conditional_comparisons']['L_vs_C']),
            'arm_diagnostics': {name: {arm: _arm_summary([row['arms'][arm] for row in group])
                                       for arm in cl.ARMS} for name, group in strata.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('write', 'verify'))
    args = parser.parse_args()
    os.umask(0o077)
    result = audit()
    if args.mode == 'write':
        write(OUTPUT, result)
    else:
        require(load(OUTPUT) == result, 'Diagnostic replay differs')
    print(f'C_L_DIAGNOSTICS_{args.mode.upper()}: {OUTPUT.name}; sha256={digest(OUTPUT)}')
