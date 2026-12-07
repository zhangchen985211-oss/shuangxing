"""Reduce the four-arm frozen score independently; do not run solvers or open labels."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from v4_candidate_artifacts import ROOT, digest, load, require


BATCH = '20261126_v4_static_pose_factorial_v1'
ARMS = ('C', 'S', 'U', 'SU')
CONTRASTS = (('C', 'S'), ('C', 'U'), ('C', 'SU'), ('S', 'SU'), ('U', 'SU'))
N = 32
STATES = {'candidate', 'refused', 'undetermined', 'solver_timeout', 'wall_timeout', 'worker_error'}
FAILURES = {'solver_timeout', 'wall_timeout', 'worker_error'}


def _paired(roster, a, b, shared):
    changed = [(sid, left, right) for sid, left, right in zip(roster, a, b, strict=True)]
    gains = [sid for sid, l, r in changed if not l['score']['scene_exact'] and r['score']['scene_exact']]
    losses = [sid for sid, l, r in changed if l['score']['scene_exact'] and not r['score']['scene_exact']]
    errors = [sid for sid, l, r in changed if r['terminal'] in FAILURES and l['terminal'] != r['terminal']]
    refinement = [sid for sid, l, r in changed if r['refinement_errors'] > l['refinement_errors']]
    no_shared = [sid for sid in roster if not shared[sid]]
    fp = sum(r['score']['edges']['FP'] - l['score']['edges']['FP'] for _, l, r in changed)
    eligible = [(sid, l, r) for sid, l, r in changed if
                l['mapping_scope'] == r['mapping_scope'] == 'full_common_set' and
                l['complete_shortlist'] and r['complete_shortlist']]
    reasons = [reason for fail, reason in ((len(gains) - len(losses) < 1, 'insufficient_exact_scene_gain'),
                (bool(losses), 'previously_exact_scene_lost'), (fp > 0, 'false_positive_increase'),
                (bool(errors or refinement), 'new_runtime_or_numeric_failure'),
                (bool(no_shared), 'missing_shared_input_receipt')) if fail]
    return {'gained': gains, 'lost': losses, 'net_exact_gain': len(gains) - len(losses), 'fp_difference': fp,
            'new_process_or_runtime_failures': errors, 'increased_scene_refinement_errors': refinement,
            'missing_shared_input_receipts': no_shared, 'stop_reasons': reasons,
            'complete_paired_shortlist_denominator': len(eligible),
            'coverage_rescued': [sid for sid, l, r in eligible if not l['covers_truth'] and r['covers_truth']],
            'coverage_regressed': [sid for sid, l, r in eligible if l['covers_truth'] and not r['covers_truth']]}, (
            sum(l['covers_truth'] for _, l, _ in eligible), sum(r['covers_truth'] for _, _, r in eligible))


def audit(run):
    files = {'summary': 'summary.json', 'evaluation': 'evaluation.json', 'initial_lock': 'evaluation_lock.json',
             'replay': 'evaluation_replay.json', 'prediction': 'predictions/predictions_frozen.json',
             'registration': 'prediction_registration.json', 'generation': 'generation_receipt.json',
             'authorization': 'score_authorization.json'}
    hashes = {k: digest(run / v) for k, v in files.items()}
    documents = {k: load(run / v) for k, v in files.items()}
    summary, evaluation, initial, replay, prediction, reg, generation, auth = documents.values()
    roster = reg['roster']
    require(len(roster) == len(set(roster)) == N and all(set(d) == set(ARMS) for d in
            (evaluation['rows'], summary['arms'], prediction['scene_artifacts']))
            and roster == auth['roster'] == prediction['roster'] == summary['roster']
            and set(prediction['shared_tracking_sha256']) == set(roster)
            and prediction['arms'] == list(ARMS) and prediction['truth_opened'] is False
            and prediction['terminal_rows'] == replay['paired_runs_verified'] == N * len(ARMS)
            and replay['replayed_equal'] is True and generation['families'] == N
            and generation['dedup']['known_families'] == 236 and generation['dedup']['no_replacement'] is True,
            'Frozen roster, generation, or replay differs')
    require(hashes['evaluation'] == summary['evaluation_sha256'] == initial['evaluation_sha256']
            == replay['byte_bound_evaluation_sha256'] and hashes['initial_lock'] == replay['evaluation_lock_sha256']
            and hashes['replay'] == summary['evaluation_replay_sha256']
            and all(d['prediction_lock_sha256'] == hashes['prediction'] for d in (auth, initial, replay, evaluation))
            and hashes['authorization'] == initial['authorization_sha256'] == evaluation['authorization_sha256']
            and hashes['registration'] == prediction['registration_sha256'] == auth['registration_sha256']
            and hashes['generation'] == reg['generation_receipt_sha256'] == auth['generation_receipt_sha256']
            and summary == {k: v for k, v in evaluation.items() if k != 'rows'} |
            {'evaluation_sha256': hashes['evaluation'], 'evaluation_replay_sha256': hashes['replay']},
            'Frozen source bindings differ')
    expected_contacts = {f'{i:03}.json' for i in range(1, N+1)}
    require(reg['scoring']['minimum_exact_scene_gain'] == 1 and reg['scoring']['same_tracking_and_admission_required'] is True
            and all(reg['scoring'][k] == 0 for k in ('maximum_scene_losses', 'maximum_fp_increase',
                                                     'maximum_new_runtime_or_numeric_failures'))
            and auth['formal_truth_permitted'] is False and auth['confirmation_authorized'] is False
            and summary['formal_results_modified'] is False and summary['output_policy'] == 'candidate_only'
            and summary['confirmation_risk'] is None and auth['truth_files'] == 2 * N
            and set(initial['first_pass_contacts']) == set(replay['replay_contacts']) == expected_contacts,
            'Frozen evaluation gate, scope, or contact roster differs')

    rows = evaluation['rows']
    costs, stage = {}, {}
    for a in ARMS:
        result = rows[a]
        counts = summary['arms'][a]
        require([r['opaque_id'] for r in result] == roster and set(prediction['scene_artifacts'][a]) == set(roster)
                and all(r['terminal'] in STATES and r['score']['scene_exact'] == (r['fate'] == 'selected')
                        for r in result), f'{a} scoring roster or stage differs')
        stage[a] = dict(Counter(row['fate'] for row in result))
        require(stage[a] == counts['fate_counts'] and sum(r['score']['scene_exact'] for r in result) == counts['scene_exact']
                and all(sum(r['score']['edges'][k] for r in result) == counts['edges'][k] for k in ('TP', 'FP', 'FN'))
                and dict(Counter(r['terminal'] for r in result)) == counts['terminal_counts'], f'{a} arm reduction differs')
        costs[a] = []
        for r in result:
            sid, name = r['opaque_id'], 'terminal.json'
            folder = run / 'predictions' / a / sid
            require(digest(folder / name) == prediction['scene_artifacts'][a][sid][name]
                    and load(folder / name)['status'] == r['terminal'], 'Frozen public terminal differs')
            if r['fate'] != 'feasible_not_selected':
                continue
            name = 'payload/result.json'
            require(digest(folder / name) == prediction['scene_artifacts'][a][sid][name], 'Frozen fit receipt differs')
            d = load(folder / name)['prediction']
            fits = d['diagnostics']['candidates']
            rank = r['truth_shortlist_position']
            cols = d['diagnostics']['ranked_beam'][rank-1]['mapping_columns']
            fit = [f['J'] for f in fits if f['mapping_columns'] == cols]
            require(d['confirmation_policy'] == 'candidate_only' and 1 <= rank <= 32 and
                    len(fit) == 1 and math.isfinite(fit[0]) and fit[0] >= d['J'], 'Frozen local fit comparison differs')
            costs[a].append({'opaque_id': sid, 'truth_rank': rank, 'truth_J': fit[0], 'selected_J': d['J']})

    contrast_audit = {}
    for a, b in CONTRASTS:
        x, y = rows[a], rows[b]
        require(all((i['n'], i['baseline_km']) == (j['n'], j['baseline_km']) for i, j in zip(x, y, strict=True)),
                'Design cell differs between paired arms')
        contrast, (cover_x, cover_y) = _paired(roster, x, y, prediction['shared_tracking_sha256'])
        contrast['true_mapping_in_pool'] = {a: cover_x, b: cover_y}
        key = f'{a}_to_{b}'
        require(contrast == summary['paired']['contrasts'][key], f'{key} paired reduction differs')
        deltas = [j['commit_wall_s'] - i['commit_wall_s'] for i, j in zip(x, y, strict=True)
                  if i['commit_wall_s'] is not None and j['commit_wall_s'] is not None]
        moves = Counter((i['fate'], j['fate']) for i, j in zip(x, y, strict=True))
        contrast_audit[key] = {**contrast, 'paired_median_commit_delta_s': median(deltas) if deltas else None,
                               'fate_transitions': [{a: i, b: j, 'families': n} for (i, j), n in sorted(moves.items())]}
    passed = all(not contrast_audit[f'{base}_to_SU']['stop_reasons'] for base in ('C', 'S', 'U'))
    decision = 'PASS_COMBINED_DEVELOPMENT_ONLY' if passed else 'STOP_COMBINED_VARIANT'
    require(decision == summary['paired']['decision'], 'Reported decision differs from independent contrasts')
    common = Counter(tuple(a for a in ARMS if rows[a][i]['score']['scene_exact']) for i in range(N))
    return {'role': 'post_lock_development_read_only', 'batch': BATCH, 'families': N, 'decision': decision,
            'truth_reopened': False, 'formal_data_read': False, 'solvers_invoked': False,
            'verified_sha256': hashes, 'fates_by_arm': stage, 'contrasts': contrast_audit,
            'exact_overlap': [{'arms': list(key), 'families': n} for key, n in sorted(common.items())],
            'finite_local_pose_not_selected': costs}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    rendered = json.dumps(audit(ROOT / 'runs' / BATCH), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.out is None:
        print(rendered, end='')
    else:
        with args.out.open('x', encoding='utf-8') as output:
            output.write(rendered)
