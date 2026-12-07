"""Verify and summarize frozen C/S results without opening any truth or running either solver."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from v4_candidate_artifacts import ROOT, digest, load, require


BATCHES = {'pilot': ('20261126_v4_static_pose_dev_v1', 16),
           'expansion': ('20261126_v4_static_pose_expand_v1', 32)}


def audit(batch):
    batch_id, n = BATCHES[batch]
    run = ROOT / 'runs' / batch_id
    public_lock_path = run / 'predictions/predictions_frozen.json'
    plock, summary, evaluation = (load(path) for path in (public_lock_path, run / 'summary.json', run / 'evaluation.json'))
    replay = load(run / 'evaluation_replay.json')
    eval_lock = load(run / 'evaluation_lock.json')
    hashes = {'summary': digest(run / 'summary.json'), 'evaluation': digest(run / 'evaluation.json'),
              'scoring_replay': digest(run / 'evaluation_replay.json'), 'prediction_lock': digest(public_lock_path)}
    require(hashes['evaluation'] == summary['evaluation_sha256'] == replay['byte_bound_evaluation_sha256'] == eval_lock['evaluation_sha256']
            and hashes['scoring_replay'] == summary['evaluation_replay_sha256']
            and hashes['prediction_lock'] == summary['prediction_lock_sha256'] == evaluation['prediction_lock_sha256']
            == replay['prediction_lock_sha256'] == eval_lock['prediction_lock_sha256']
            and replay['evaluation_lock_sha256'] == digest(run / 'evaluation_lock.json')
            and {k: v for k, v in evaluation.items() if k != 'rows'} == {k: v for k, v in summary.items()
                                                                        if k not in ('evaluation_sha256', 'evaluation_replay_sha256')}
            and plock['terminal_rows'] == replay['paired_runs_verified'] == 2*n and replay['replayed_equal']
            and summary['output_policy'] == 'candidate_only' and summary['confirmation_risk'] is None,
            'Frozen public/score/replay binding failed')
    require(all(len(rows) == n and [row['opaque_id'] for row in rows] == plock['roster']
                for rows in evaluation['rows'].values()), 'Frozen paired roster differs')
    transitions, unchanged = Counter(), 0
    changed, pair_delta = [], []
    candidate_gaps = {'C': [], 'S': []}
    for c, s in zip(evaluation['rows']['C'], evaluation['rows']['S'], strict=True):
        sid = c['opaque_id']
        require(s['opaque_id'] == sid and (c['n'], c['baseline_km']) == (s['n'], s['baseline_km']), 'Different pair')
        transitions[(c['fate'], s['fate'])] += 1
        if c['commit_wall_s'] is not None and s['commit_wall_s'] is not None:
            pair_delta.append(s['commit_wall_s'] - c['commit_wall_s'])
        winners = {}
        for arm, row in (('C', c), ('S', s)):
            if row['terminal'] != 'candidate':
                continue
            name = 'payload/result.json'
            path = run / 'predictions' / arm / sid / name
            require(digest(path) == plock['scene_artifacts'][arm][sid][name], 'Locked solver receipt differs')
            p = load(path)['prediction']
            require(p['confirmation_policy'] == 'candidate_only', 'Unexpected proof of confirmation')
            winners[arm] = p['predicted_mapping']
            if row['fate'] == 'feasible_not_selected':
                d = p['diagnostics']
                m = tuple(d['ranked_beam'][row['truth_shortlist_position'] - 1]['mapping_columns'])
                matches = [fit for fit in d['candidates'] if tuple(fit['mapping_columns']) == m]
                require(len(matches) == 1 and float(matches[0]['J']) >= p['J'], 'In-pool fitting receipt differs')
                candidate_gaps[arm].append({'opaque_id': sid, 'winner_J': p['J'], 'truth_fit_J': matches[0]['J'],
                                            'truth_rank': row['truth_shortlist_position']})
        if len(winners) == 2:
            if winners['C'] == winners['S']:
                unchanged += 1
            else:
                changed.append({'opaque_id': sid, 'fates': [c['fate'], s['fate']],
                                'edges': [c['score']['edges'], s['score']['edges']]})
    for arm, rows in evaluation['rows'].items():
        expected = summary['arms'][arm]
        require(sum(row['score']['scene_exact'] for row in rows) == expected['scene_exact']
                and all(sum(row['score']['edges'][k] for row in rows) == expected['edges'][k] for k in ('TP', 'FP', 'FN')),
                'Published exact-scene or edge counts failed independent reduction')
    return {'role': 'post_lock_development_aggregate_only', 'batch': batch_id, 'families': n, 'verified_sha256': hashes,
            'truth_reopened': False, 'formal_data_read': False, 'solvers_invoked': False,
            'fate_transitions': [{'C': c, 'S': s, 'families': count} for (c, s), count in sorted(transitions.items())],
            'same_candidate_mapping_when_both_returned_candidate': unchanged,
            'changed_mapping_when_both_returned_candidate': changed,
            'commit_s_paired_delta_median': median(pair_delta) if pair_delta else None,
            'finite_local_truth_pose_not_selected': candidate_gaps}


if __name__ == '__main__':
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', choices=BATCHES)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    doc = json.dumps(audit(args.batch), sort_keys=True, indent=2, allow_nan=False) + '\n'
    if args.out is None:
        print(doc, end='')
    else:
        with args.out.open('x', encoding='utf-8') as f:
            f.write(doc)
