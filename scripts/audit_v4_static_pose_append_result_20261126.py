#!/usr/bin/env python3
"""Recount the closed C/U/M development batch without loading images or labels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = '20261126_v4_static_pose_append_v1'
RUN = ROOT / 'runs' / RUN_ID
REG = ROOT / 'reports' / f'{RUN_ID}_registration.json'
PINS = {
    'engineering_preflight.json': 'd1c37690b94dfbc800e3eaf6d9e56e00aa008ab601bafd67c6a9059de211ccb0',
    'generation_receipt.json': '468a9776979bbd64db4bcf05a621f90405b124b40d5ec8f4288eaa419f67cf20',
    'predictions/predictions_frozen.json': '4b5879c53ee6e6fe96910ef9ca0380477b1f6be0d7909c675ec3bda702fd106c',
    'evaluation.json': 'a9bc404eed01a2456bcf3e61f82f262cb2d31ccc74253b4cc891a54c400e7da9',
    'evaluation_lock.json': '48ca0dafc605fef1757034c1448e2159816e125a5a77107ec8eb1bd0bd039d07',
    'evaluation_replay.json': '883aeabcb1ce66c80d556c9545122702d986ed2cd92b3dfb4183ce87c27f104a',
    'summary.json': '3d05c66c5578eecb0930362a71e1546e14f1e0efcb07ffce516a2c454f807f27',
}
REG_SHA = 'ba5850caa3d2a4308616b5685c7832f3ecaa1524a9548d2fde87cf7111b9b954'
ARMS = ('C', 'U', 'M')
EDGES = ('TP', 'FP', 'FN')


def require(passed, message):
    if not passed:
        raise ValueError(message)


def read_checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f'Frozen bytes differ: {path}')
    return json.loads(data)


def audit():
    reg = read_checked(REG, REG_SHA)
    docs = {k: read_checked(RUN / k, v) for k, v in PINS.items()}
    summary, evaluation = (docs[k] for k in ('summary.json', 'evaluation.json'))
    gen, pred, locked, replay = (docs[k] for k in ('generation_receipt.json', 'predictions/predictions_frozen.json',
                                                   'evaluation_lock.json', 'evaluation_replay.json'))
    n = len(roster := evaluation['roster'])
    require(n == 32 == len(set(roster)) == gen['families'] and roster == pred['roster'] == summary['roster']
            and pred['terminal_rows'] == replay['paired_runs_verified'] == reg['planned_terminal_rows'] == 3*n
            and gen['frames'] == 2*n*gen['frames_each_camera_per_family'] == 3904
            and gen['dedup']['known_families'] == reg['known_exclusion_families'] == 268
            and gen['dedup']['no_replacement'] is True and gen['unknown_history_excluded'] is False
            and all(gen['dedup'][k] == 0 for k in ('orbit_conflicts', 'recorded_id_conflicts', 'stream_conflicts')),
            'Registered roster, generation or exclusion evidence differs')
    for arm in ARMS:
        require(set(pred['scene_artifacts'][arm]) == set(roster), f'{arm}: missing public terminal')
    prediction_sha = PINS['predictions/predictions_frozen.json']
    evaluation_sha = PINS['evaluation.json']
    require(all(x['prediction_lock_sha256'] == prediction_sha for x in (locked, replay, evaluation, summary))
            and evaluation_sha == locked['evaluation_sha256'] == replay['byte_bound_evaluation_sha256']
            == summary['evaluation_sha256'] and replay['evaluation_lock_sha256'] == PINS['evaluation_lock.json']
            and summary['evaluation_replay_sha256'] == PINS['evaluation_replay.json']
            and summary['generation_receipt_sha256'] == evaluation['generation_receipt_sha256']
            == PINS['generation_receipt.json'] and replay['replayed_equal'] is True
            and len(locked['first_pass_contacts']) == len(replay['replay_contacts']) == n
            and locked['first_pass_contacts'].keys() == replay['replay_contacts'].keys()
            and evaluation['truth_files'] == summary['truth_files'] == gen['private_truth_files'] == 2*n
            and pred['truth_opened'] is False
            and all(x['output_policy'] == 'candidate_only' and x['confirmation_risk'] is None
                    and not any(x[k] for k in ('confirmation_authorized', 'formal_results_modified', 'formal_truth_permitted'))
                    for x in (evaluation, summary)), 'Prediction/score bindings or declared scope differ')

    rows, stats, refused = {}, {}, Counter()
    for arm in ARMS:
        rows[arm] = {r['opaque_id']: r for r in evaluation['rows'][arm]}
        rr = rows[arm]
        require(list(rr) == roster and len(evaluation['rows'][arm]) == n, f'{arm}: scoring roster differs')
        exact = sum(r['score']['scene_exact'] for r in rr.values())
        totals = {k: sum(r['score']['edges'][k] for r in rr.values()) for k in EDGES}
        fates = dict(Counter(r['fate'] for r in rr.values()))
        walls = [r['commit_wall_s'] for r in rr.values()]
        reported = summary['arms'][arm]
        require(exact == reported['scene_exact'] and all(totals[k] == reported['edges'][k] for k in EDGES)
                and fates == reported['fate_counts'] and fates['selected'] == exact
                and totals['TP'] + totals['FN'] == 224
                and all(r['score']['edges']['FN'] == sum(r['score']['losses'][k]
                        for k in ('front_end', 'admission', 'association_misses')) for r in rr.values())
                and median(walls) == reported['commit_wall_s']['median']
                and max(walls) == reported['commit_wall_s']['max'] < 60,
                f'{arm}: row aggregates or resource limit differ')
        stats[arm] = {'exact': exact, 'edges': totals, 'fates': fates,
                      'commit_wall_s': {'median': median(walls), 'max': max(walls)}}

    gains, losses, changes, common = [], [], [], []
    for sid in roster:
        u, m = (rows[arm][sid] for arm in ('U', 'M'))
        require((u['admitted'], u['terminal'], u['tracking_sha256']) == (m['admitted'], m['terminal'], m['tracking_sha256'])
                and u['terminal'] in ('candidate', 'refused') and u['tracking_sha256']
                and u['tracking_sha256'] == pred['shared_tracking_sha256'][sid], f'{sid}: shared observations differ')
        if m['terminal'] == 'refused':
            fragment = 'payload/result.json'
            original = read_checked(RUN / 'predictions' / 'U' / sid / fragment, pred['scene_artifacts']['U'][sid][fragment])
            require(original['admission']['admitted'] is False and original['prediction'] is None,
                    f'{sid}: public refusal differs')
            refused[original['admission']['primary_reason']] += 1
        if u['mapping_scope'] == 'full_common_set' and m['mapping_scope'] == 'full_common_set':
            common.append(sid)
        if u['score']['scene_exact'] != m['score']['scene_exact']:
            (gains if m['score']['scene_exact'] else losses).append(sid)
        if u['score']['edges'] != m['score']['edges']:
            changes.append({'opaque_id': sid, 'U': u['score']['edges'], 'M': m['score']['edges'],
                            'mapping_scope': m['mapping_scope'], 'M_exact': m['score']['scene_exact']})
        require(m['extra_refinement_errors'] == 0 and m['refinement_errors'] <= u['refinement_errors']
                and m['candidate_append_state'] in (None, 'complete')
                and m['candidate_append_committed'] == m['candidate_append_proposed'] <= 4,
                f'{sid}: resource or append integrity gate differs')

    coverage = {arm: sum(rows[arm][s]['covers_truth'] for s in common) for arm in ('U', 'M')}
    paired = summary['paired']['contrasts']['U_to_M']
    committed = sum(r['candidate_append_committed'] for r in rows['M'].values())
    require(summary['paired'] == evaluation['paired'] and not paired['descriptive_only']
            and paired['gained'] == gains and paired['lost'] == losses
            and paired['net_exact_gain'] == len(gains) - len(losses) == 0
            and paired['fp_difference'] == stats['M']['edges']['FP'] - stats['U']['edges']['FP'] <= 0
            and paired['complete_paired_shortlist_denominator'] == len(common)
            and coverage == paired['true_mapping_in_pool']
            and paired['stop_reasons'] == ['insufficient_exact_scene_gain']
            and summary['paired']['decision'] == 'STOP_APPEND_VARIANT'
            and committed == summary['arms']['M']['candidate_append_committed']
            and sum(refused.values()) == stats['M']['fates']['refused'], 'M primary contrast or stop decision differs')
    return {'batch_id': RUN_ID, 'families': n, 'frames': gen['frames'], 'verified_terminal_rows': 3*n,
            'decision': summary['paired']['decision'], 'source_sha256': PINS, 'registration_sha256': REG_SHA,
            'arms': stats, 'paired_U_to_M': {'gained': gains, 'lost': losses, 'edge_changes': changes,
            'common_complete_truth_bijection': len(common), 'truth_in_pool': coverage, 'append_committed': committed},
            'public_refusal_primary_reasons': dict(refused), 'scored_label_archives_per_original_pass': 2*n,
            'truth_reopened': False, 'formal_data_opened': False, 'pixels_opened': False, 'solver_invoked': False,
            'scope': 'registered_development_batch_postlock_diagnostic_not_new_validation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Create a new report (never overwrites).')
    args = parser.parse_args()
    rendered = json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.out is None:
        print(rendered, end='')
    else:
        with args.out.open('x', encoding='utf-8') as output:
            output.write(rendered)


if __name__ == '__main__':
    main()
