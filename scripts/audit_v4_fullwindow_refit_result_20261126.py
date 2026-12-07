#!/usr/bin/env python3
"""Recount the locked U/UF trial without re-opening pixels or truth."""

import argparse
from collections import Counter
import json
from pathlib import Path

from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
ID = '20261126_v4_fullwindow_refit_v1'
RUN = ROOT / 'runs' / ID
REG = ROOT / 'reports' / f'{ID}_registration.json'
FORMAL = ROOT / 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
FORMAL_SHA = '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'
PRED_LOCK = 'predictions/predictions_frozen.json'
ARMS = ('U', 'UF')
FAILURE = {'solver_timeout', 'wall_timeout', 'worker_error'}
COUNTS = ('TP', 'FP', 'FN')
STAGES = ('front_end', 'admission', 'association_misses', 'extra_edges')


def recount(arm, rows, table, lock):
    edges = {k: sum(r['score']['edges'][k] for r in rows) for k in COUNTS}
    measured = [r['score']['losses'] for r in rows if r['score']['losses'] is not None]
    losses = {k: sum(r[k] for r in measured) for k in STAGES}
    exact = sum(r['score']['scene_exact'] for r in rows)
    fates, terms = (dict(Counter(r[k] for r in rows)) for k in ('fate', 'terminal'))
    by_cell = Counter((r['n'], r['baseline_km']) for r in rows)
    require(len(rows) == table['families'] == 32 and by_cell == {(n, b): 8 for n in (6, 8) for b in (.3, 3.)}
            and edges['TP'] + edges['FN'] == 224 and edges == {k: table['edges'][k] for k in COUNTS}
            and {**losses, 'measured_families': len(measured)} == table['losses']
            and exact == table['scene_exact'] == fates.get('selected', 0)
            and fates == table['fate_counts'] and terms == table['terminal_counts']
            and sum(r['admitted'] for r in rows) == table['admitted']
            and all(sum(r[k] for r in rows) == table[k] for k in ('fit_attempts', 'accepted_splits', 'refinement_errors')),
            f'{arm}: frozen arm counts disagree with the stored scene rows')

    refusal_reasons = Counter()
    for r in rows:
        sid = r['opaque_id']
        base = RUN / 'predictions' / arm / sid
        files = lock['scene_artifacts'][arm][sid]
        terminal = base / 'terminal.json'
        require(digest(terminal) == files['terminal.json'], f'{arm}/{sid}: terminal changed')
        term = load(terminal)
        require((term['arm'], term['opaque_id'], term['status'], term['verified_commit_wall_s']) ==
                (arm, sid, r['terminal'], r['commit_wall_s']), f'{arm}/{sid}: score has the wrong terminal')
        if term['status'] == 'refused':
            result = base / 'payload/result.json'
            require(digest(result) == files['payload/result.json'], f'{arm}/{sid}: refusal payload changed')
            decision = load(result)['admission']
            require(not decision['admitted'] and not r['admitted'], f'{arm}/{sid}: admission score differs')
            refusal_reasons[decision['primary_reason']] += 1
    return {'edges': edges, 'losses': losses, 'scene_exact': exact, 'terminal_counts': terms, 'fates': fates,
            'admitted': table['admitted'], 'commit_wall_s': table['commit_wall_s'],
            'fit_attempts': table['fit_attempts'], 'accepted_splits': table['accepted_splits'],
            'refinement_errors': table['refinement_errors'], 'doublefit_wall_s': table['doublefit_wall_s'],
            'refusal_primary_reasons': dict(refusal_reasons), 'design_cells': table['design_cells']}


def audit():
    names = ('engineering_preflight.json', 'generation_registration.json', 'generation_receipt.json',
             'prediction_registration.json', PRED_LOCK, 'score_authorization.json', 'evaluation.json',
             'evaluation_lock.json', 'evaluation_replay.json', 'summary.json')
    pins = {p: digest(RUN / p) for p in names}
    pre, g_reg, gen, p_reg, pred, auth, ev, seal, replay, summary = (load(RUN / p) for p in names)
    reg, roster = load(REG), ev['roster']
    n, labels = len(roster), 2 * len(roster)
    gen_sha, pred_sha, auth_sha, ev_sha = (pins[k] for k in ('generation_receipt.json', PRED_LOCK,
                                                          'score_authorization.json', 'evaluation.json'))
    require(n == 32 == len(set(roster)) == gen['families'] and gen['frames'] == labels * 61
            and reg['planned_terminal_rows'] == pred['terminal_rows'] == replay['paired_runs_verified'] == labels
            and roster == p_reg['roster'] == pred['roster'] == auth['roster'] and pred['truth_opened'] is False
            and set(pred['scene_artifacts']) == set(ARMS) == set(ev['rows'])
            and all(set(pred['scene_artifacts'][a]) == set(roster) for a in ARMS), 'Roster or lock cardinality differs')
    require(g_reg['experiment_contract'] == reg['execution_contract']
            and p_reg['presampling_sha256'] == digest(REG)
            and reg['engineering_preflight'] == g_reg['engineering_preflight_sha256'] == {
                'summary_sha256': pins['engineering_preflight.json'], 'contract_sha256': pre['contract_sha256']}
            and gen['registration_sha256'] == p_reg['generation_registration_sha256'] == pins['generation_registration.json']
            and gen_sha == p_reg['generation_receipt_sha256'] == auth['generation_receipt_sha256'] == ev['generation_receipt_sha256']
            and gen['dedup']['known_families'] == reg['known_exclusion_families'] == 300
            and gen['dedup']['no_replacement'] is True and gen['unknown_history_excluded'] is False
            and all(gen['dedup'][k] == 0 for k in ('orbit_conflicts', 'recorded_id_conflicts', 'stream_conflicts')),
            'Registration, generation or deduplication binding differs')
    require(pred['registration_sha256'] == auth['registration_sha256'] == ev['registration_sha256'] == pins['prediction_registration.json']
            and all(d['prediction_lock_sha256'] == pred_sha for d in (auth, ev, seal, replay))
            and auth_sha == ev['authorization_sha256'] == seal['authorization_sha256']
            and ev_sha == seal['evaluation_sha256'] == replay['byte_bound_evaluation_sha256']
            and replay['evaluation_lock_sha256'] == pins['evaluation_lock.json'] and replay['replayed_equal'] is True
            and summary == ({k: v for k, v in ev.items() if k != 'rows'} |
                            {'evaluation_sha256': ev_sha, 'evaluation_replay_sha256': pins['evaluation_replay.json']})
            and len(seal['first_pass_contacts']) == len(replay['replay_contacts']) == n
            and auth['truth_files'] == ev['truth_files'] == gen['private_truth_files'] == labels
            and ev['output_policy'] == 'candidate_only' and ev['confirmation_risk'] is None
            and not any(ev[k] for k in ('confirmation_authorized', 'formal_results_modified', 'formal_truth_permitted'))
            and digest(FORMAL) == FORMAL_SHA, 'Evaluation, replay or frozen formal receipt differs')

    stats = {}
    for a in ARMS:
        rr = ev['rows'][a]
        require([r['opaque_id'] for r in rr] == roster, f'{a}: scoring order differs')
        stats[a] = recount(a, rr, ev['arms'][a], pred)
    pairs = {u['opaque_id']: (u, v) for u, v in zip(*(ev['rows'][a] for a in ARMS), strict=True)}
    paired = ev['paired']['contrasts']['U_to_UF']
    gained, lost, ad_gain, ad_loss, new_errors, changes = [], [], [], [], [], []
    for sid, (u, v) in sorted(pairs.items()):
        require((u['n'], u['baseline_km'], u['index']) == (v['n'], v['baseline_km'], v['index'])
                and not (u['fit_attempts'] or u['accepted_splits']), f'{sid}: pair design changed')
        x, y = u['score'], v['score']
        if y['scene_exact'] != x['scene_exact']:
            (gained if y['scene_exact'] else lost).append(sid)
        if u['admitted'] != v['admitted']:
            (ad_gain if v['admitted'] else ad_loss).append(sid)
        if (v['terminal'] in FAILURE and v['terminal'] != u['terminal']) or v['refinement_errors'] > u['refinement_errors']:
            new_errors.append(sid)
        if (u['fate'], x['edges']) != (v['fate'], y['edges']):
            changes.append({'opaque_id': sid, 'n': u['n'], 'baseline_km': u['baseline_km'],
                            'splits': v['accepted_splits'], 'fates': [u['fate'], v['fate']],
                            'edges': [x['edges'], y['edges']]})

    gate = reg['execution_contract']['scoring']
    fp_delta = stats['UF']['edges']['FP'] - stats['U']['edges']['FP']
    net = len(gained) - len(lost)
    resources = {a: sorted(r['opaque_id'] for r in ev['rows'][a] if r['terminal'] in ('wall_timeout', 'solver_timeout')
                           or not 0 < (r['commit_wall_s'] or 0) < gate['commit_wall_limit_s']) for a in ARMS}
    unpaired = sorted(sid for sid, anchor in pred['shared_tracking_sha256'].items() if anchor is None)
    stop_reasons = [reason for failed, reason in [(net < gate['minimum_exact_scene_gain'], 'insufficient_exact_scene_gain'),
                    (len(lost) > gate['maximum_scene_losses'], 'previously_exact_scene_lost'),
                    (fp_delta > gate['maximum_fp_increase'], 'false_positive_increase'),
                    (len(new_errors) > gate['maximum_new_runtime_or_numeric_failures'], 'new_runtime_or_numeric_failure'),
                    (bool(unpaired or any(resources.values())), 'resource_or_paired_receipt_gate_failed')] if failed]
    require(paired['gained'] == gained and paired['lost'] == lost and paired['net_exact_gain'] == net
            and paired['admission_gained'] == ad_gain and paired['admission_lost'] == ad_loss
            and paired['new_runtime_or_numeric_failures'] == new_errors and paired['fp_difference'] == fp_delta
            and paired['resource_exceptions'] == resources and paired['missing_shared_input_receipts'] == unpaired
            and paired['stop_reasons'] == stop_reasons, 'Independent paired gate recount disagrees')
    decision = 'STOP_FULLWINDOW_REFIT' if stop_reasons else 'PASS_FULLWINDOW_DEV_ONLY'
    require(ev['paired']['decision'] == decision, 'Frozen screening decision differs from recount')
    return {'batch_id': ID, 'families': n, 'verified_terminal_rows': labels, 'frames': gen['frames'],
            'known_exclusion_families': 300, 'unknown_history_excluded': False, 'decision': decision,
            'arms': stats, 'paired_U_to_UF': paired, 'changed_outcomes': changes,
            'families_with_splits': sum(v['accepted_splits'] > 0 for _, v in pairs.values()),
            'scored_label_archives_per_original_pass': labels, 'truth_reopened': False,
            'pixels_opened': False, 'solver_invoked': False, 'formal_receipt_sha256': FORMAL_SHA,
            'source_sha256': {**pins, REG.relative_to(ROOT).as_posix(): digest(REG)},
            'scope': 'registered_development_batch_postlock_diagnostic_not_new_validation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Create a new receipt; never overwrite.')
    args = parser.parse_args()
    result = audit()
    if args.out is None:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        write(args.out, result)
        print('FULLWINDOW_POSTLOCK_RECOUNT_VERIFIED', result['decision'], flush=True)


if __name__ == '__main__':
    main()
