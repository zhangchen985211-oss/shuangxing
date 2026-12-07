"""Describe remaining failures from the locked UF/UA receipts, without opening images or labels."""

from collections import Counter
import json
from pathlib import Path

from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require


RUN = ROOT / 'runs/v4_affine_trial_v1'
ARMS = ('UF', 'UA')
PRED_LOCK = 'predictions/predictions_frozen.json'
PINS = {
    PRED_LOCK: '670298891441f2adb03be7c84ab995d9f48e6ec7f11e88be13102645d18dffd4',
    'summary.json': 'b964c58ee56eb4a4e9aa73cded1920aba5bd160ec2cd5cf49f302df4b46251db',
}
FORMAL = 'reports/20261120_v4_1_check_test_v1_test_receipt.json'
FORMAL_SHA = '0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f'


def deficit_sides(n, result):
    tracking, admission = result['tracking'], result['admission']
    variant, = tracking['variants']
    frames = tracking['frames']
    out = []
    for side, complete in zip(('A', 'B'), admission['complete_track_counts'], strict=True):
        if complete >= n:
            continue
        counts = {f['frame']: sum(p['status'] == 'ok' and p['score'] >= variant['threshold']
                                  and not p['flags']['merged'] for p in f['peaks'])
                  for f in frames if f['camera'] == side}
        require(sorted(counts) == list(range(22, 39)), 'Unexpected observation window')
        endpoints = [e[f'frame_{side.lower()}'] for e in admission['selected_exposures']]
        require(endpoints == [22, 38], 'Unexpected evaluation exposures')
        end_counts = [counts[i] for i in endpoints]
        shortage = [i for i, count in sorted(counts.items()) if count < n]
        if min(end_counts) < n:
            category = 'below_n_at_endpoint'
        elif shortage:
            category = 'below_n_only_inside_window'
        else:
            category = 'at_least_n_every_frame'
        handoff = variant['windows'][0]['cameras'][side]
        eligible = {t['track_id'] for t in handoff['eligible']}
        require(len(eligible) == complete, 'Complete track counts differ')
        rejected = [t for t in variant['tracking'][side]['tracks'] if t['track_id'] not in eligible]
        out.append({'side': side, 'complete_tracks': complete, 'category': category,
                    'endpoint_detection_counts': end_counts, 'frames_with_below_n_detections': shortage,
                    'rejected_track_spans': [{'first_frame': t['observations'][0][0],
                                              'last_frame': t['observations'][-1][0],
                                              'stable': t['stable'], 'end_reason': t['end_reason']}
                                             for t in rejected]})
    return out


def audit():
    check_hashes(ROOT, {FORMAL: FORMAL_SHA})
    check_hashes(RUN, PINS)
    summary, lock = (load(RUN / p) for p in ('summary.json', PRED_LOCK))
    check_hashes(RUN, {'evaluation.json': summary['evaluation_sha256'],
                       'evaluation_replay.json': summary['evaluation_replay_sha256']})
    evaluation, replay = (load(RUN / p) for p in ('evaluation.json', 'evaluation_replay.json'))
    prediction_sha = PINS[PRED_LOCK]
    roster = lock['roster']
    require(len(roster) == len(set(roster)) == 16 and lock['truth_opened'] is False
            and replay['paired_runs_verified'] == lock['terminal_rows'] == 32
            and replay['replayed_equal'] is True
            and replay['byte_bound_evaluation_sha256'] == summary['evaluation_sha256']
            and evaluation['prediction_lock_sha256'] == replay['prediction_lock_sha256'] == prediction_sha
            and evaluation['formal_results_modified'] is False and evaluation['output_policy'] == 'candidate_only',
            'Expected the verified paired development batch')
    counts = {arm: Counter() for arm in ARMS}
    reasons, categories = Counter(), Counter()
    refusals = []
    for sid, uf, ua in zip(roster, *(evaluation['rows'][a] for a in ARMS), strict=True):
        require(uf['opaque_id'] == ua['opaque_id'] == sid and uf['terminal'] == ua['terminal']
                and all(uf[k] == ua[k] for k in ('n', 'baseline_km', 'admitted', 'mapping_scope'))
                and uf['tracking_sha256'] == ua['tracking_sha256'] == lock['shared_tracking_sha256'][sid],
                f'Missing paired observations: {sid}')
        results = []
        for arm, row in zip(ARMS, (uf, ua), strict=True):
            folder = RUN / 'predictions' / arm / sid
            check_hashes(folder, lock['scene_artifacts'][arm][sid])
            result = load(folder / 'payload/result.json')
            results.append(result)
            require(result['opaque_id'] == sid and result['arm'] == arm
                    and result['admission']['admitted'] == row['admitted'], 'Result differs from scored row')
            if row['admitted']:
                diag = result['prediction']['diagnostics']
                require(row['complete_shortlist'] is True and row['shortlist_size'] == len(diag['ranked_beam']) == 32
                        and diag['feasible_mappings'] == len(diag['candidates']), 'Incomplete shortlist or fit receipt')
                counts[arm].update(fit_candidates=len(diag['ranked_beam']), feasible_candidates=len(diag['candidates']),
                                   full_truth_bijections=int(row['mapping_scope'] == 'full_common_set'),
                                   covers_truth=int(row['covers_truth']), feasible_truth=int(row['has_saved_truth_pose']),
                                   selected_truth=int(row['score']['scene_exact']))
        base, variant = results
        require(base['tracking'] == variant['tracking'] and base['admission'] == variant['admission'],
                f'Changed input for {sid}')
        if uf['terminal'] == 'refused':
            sides = deficit_sides(uf['n'], base)
            reason = base['admission']['primary_reason']
            reasons[reason] += 1
            categories.update(s['category'] for s in sides)
            refusals.append({'opaque_id': sid, 'n': uf['n'], 'baseline_km': uf['baseline_km'],
                             'reason': reason, 'deficit_sides': sides})

    edges, losses = (summary['arms']['UA'][k] for k in ('edges', 'losses'))
    truth_edges = edges['TP'] + edges['FN']
    upstream = losses['front_end'] + losses['admission']
    require(upstream + losses['association_misses'] == edges['FN'], 'Score loss accounting differs')
    check_hashes(ROOT, {FORMAL: FORMAL_SHA})
    check_hashes(RUN, PINS)
    return {'scope': 'postlock_receipts_only_counts_not_identity_attribution',
            'summary_sha256': PINS['summary.json'], 'prediction_lock_sha256': prediction_sha,
            'audit_source_sha256': digest(Path(__file__).resolve()), 'families': len(roster),
            'fitting': counts, 'refusal_reasons': reasons, 'shortage_side_categories': categories, 'refusals': refusals,
            'ua_edge_loss': {'truth_edges': truth_edges, 'fn': edges['FN'], 'front_end_fn': losses['front_end'],
                             'admission_fn': losses['admission'], 'association_fn': losses['association_misses'],
                             'max_tp_at_fixed_frontend_and_admission': truth_edges - upstream}}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
