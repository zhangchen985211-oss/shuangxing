"""Add previously scored non-admitted scenes to incumbent replay edge totals."""

from collections import Counter
from pathlib import Path
import json

import audit_v4_k3_incumbent_replay_20261123 as replay


KINDS = ('TP', 'FP', 'FN')


def aggregate(reference_rows, replay_rows):
    references = {(r['cohort'], r['opaque_id']): r for r in reference_rows}
    if len(references) != len(reference_rows):
        raise ValueError('Duplicate reference case')
    seen = set()
    totals = {}
    for result in replay_rows:
        key = (result['cohort'], result['opaque_id'])
        if key in seen or key not in references:
            raise ValueError('Replay roster differs from scored reference')
        seen.add(key)
        ref = references[key]
        if result['admitted'] != ref['admitted']:
            raise ValueError('Admission changed')
        arms = ref['arms']
        entry = totals.setdefault(result['cohort'], {'scenes': 0, 'admitted': 0,
                'k2_exact': 0, 'joint_exact': 0, 'replay_exact': 0,
                'k2_edges': Counter(), 'joint_edges': Counter(), 'replay_edges': Counter()})
        entry['scenes'] += 1
        entry['admitted'] += int(result['admitted'])
        entry['k2_exact'] += int(arms['norm_r2']['scene_exact'])
        entry['joint_exact'] += int(result['joint_exact'])
        entry['replay_exact'] += int(result['replay_exact'])
        if result['joint_exact'] != arms['k3_joint']['scene_exact']:
            raise ValueError('Original exact result changed')
        for name, arm in (('k2_edges', 'norm_r2'), ('joint_edges', 'k3_joint')):
            entry[name].update(arms[arm]['edges'])
        if result['admitted']:
            edges = result['replay_edges']
            if edges is None:
                raise ValueError('Edge totals are not identifiable for every admitted scene')
        else:
            if (result['replay_exact'] or result['joint_exact']
                    or arms['norm_r2']['edges'] != arms['k3_joint']['edges']):
                raise ValueError('Non-admitted case was not preserved')
            edges = arms['k3_joint']['edges']
        entry['replay_edges'].update(edges)
    if seen != set(references):
        raise ValueError('Replay roster is incomplete')
    for entry in totals.values():
        for name in ('k2_edges', 'joint_edges', 'replay_edges'):
            entry[name] = {kind: entry[name][kind] for kind in KINDS}
    return totals


def main():
    replay.registration()
    receipt, _ = replay.source_lock()
    prior = replay.read_bound(replay.PREVIOUS / 'evaluation.json', receipt['evaluation_sha256'])
    scores_path = replay.OUT / 'evaluation.json'
    scores = json.loads(scores_path.read_bytes())
    if (scores['prediction_sha256'] != replay.digest(replay.OUT / 'predictions_frozen.json')
            or scores['previous_evaluation_sha256'] != receipt['evaluation_sha256']):
        raise ValueError('Replay scores are not bound to their original inputs')
    totals = aggregate(prior['rows'], scores['rows'])
    for cohort, entry in totals.items():
        recorded = scores['cohorts'][cohort]
        if (recorded['scenes'] != entry['scenes'] or recorded['admitted'] != entry['admitted']
                or recorded['joint_exact'] != entry['joint_exact']
                or recorded['replay_exact'] != entry['replay_exact']):
            raise ValueError('Scene totals differ from the original replay')
    document = {'status': 'FULL_ROSTER_RETROSPECTIVE_ONLY',
                'prior_evaluation_sha256': receipt['evaluation_sha256'],
                'replay_evaluation_sha256': replay.digest(scores_path),
                'source_sha256': replay.digest(Path(__file__)),
                'note': 'The earlier replay evaluation reports admitted-scene edge totals only. '
                        'This correction includes every previously scored non-admitted scene.',
                'cohorts': totals}
    replay.write_new(replay.OUT / 'evaluation_full_roster.json', document)
    print(json.dumps(totals, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
