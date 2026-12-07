"""Independent standard-library recount of locked abstract temporal outputs.

Imports no generator, tracker, guard, scorer, or NumPy. A DFS augmenting-path
matcher independently counts point true positives; every track-pair identity
and complete-identity result is recomputed from the selected stream's labels.
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261203_v4_psf_temporal_guard_synthetic_v1'
ARMS = ('baseline', 'refined', 'guarded')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def counts(tp, fp, fn):
    return {'TP': tp, 'FP': fp, 'FN': fn,
            'precision': tp/(tp+fp) if tp+fp else None, 'recall': tp/(tp+fn) if tp+fn else None}


def point_counts(peaks, truth):
    edges = [[j for j, p in enumerate(truth) if math.dist([q['location']['u'], q['location']['v']], p['xy']) <= .35]
             for q in peaks]
    target_matches = {}

    def augment(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in target_matches or augment(target_matches[j], visited):
                target_matches[j] = i
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(peaks)))
    return tp, len(peaks)-tp, len(truth)-tp


def paths(prediction, selected):
    result = set()
    for track in prediction['tracking']['tracks']:
        mapping = dict(track['observations'])
        if track['stable'] and set(selected) <= mapping.keys():
            result.add(tuple((f, mapping[f]) for f in selected))
    return result


def recount(public, label, prediction):
    source = prediction['source']
    require(source in ('baseline', 'refined'), 'Invalid selected stream')
    frames = public[f'{source}_frames']
    truth = {r['frame']: r['points'] for r in label['truth_frames']}
    origins, points = {}, Counter()
    for frame, identities in zip(frames, label['origins'][source], strict=True):
        require(len(frame['peaks']) == len(identities), 'Origin length differs')
        for k, value in zip(('TP', 'FP', 'FN'), point_counts(frame['peaks'], truth[frame['frame']]), strict=True):
            points[k] += value
        for i, identity in enumerate(identities):
            origins[frame['frame'], i] = identity
    total_identity_counts = Counter(i for i in origins.values() if i is not None)
    positive_pairs = sum(n*(n-1)//2 for n in total_identity_counts.values())
    tp = fp = eligible = impure = switches = 0
    seen, pure_complete = set(), set()
    required = set(label['required_identities'])
    for track in prediction['tracking']['tracks']:
        refs = [tuple(ref) for ref in track['observations']]
        require(refs and len({f for f, _ in refs}) == len(refs)
                and all(a[0] < b[0] for a, b in zip(refs, refs[1:])), 'Invalid monotonic track')
        require(all(r in origins for r in refs) and not seen.intersection(refs), 'Invalid/duplicate observed reference')
        seen.update(refs)
        identities = [origins[r] for r in refs]
        for a, b in combinations(identities, 2):
            if a is not None and a == b:
                tp += 1
            else:
                fp += 1
        if track['stable'] and set(public['selected_frames']) <= {r[0] for r in refs}:
            eligible += 1
            unique = set(identities)
            if len(unique) == 1 and None not in unique:
                identity = identities[0]
                if identity in required:
                    pure_complete.add(identity)
            else:
                impure += 1
            known = [identity for identity in identities if identity is not None]
            switches += sum(a != b for a, b in zip(known, known[1:]))
    require(tp <= positive_pairs, 'Too many true pairs')
    return {'point_counts': counts(points['TP'], points['FP'], points['FN']),
            'association_counts': counts(tp, fp, positive_pairs-tp), 'eligible_tracks': eligible,
            'pure_complete_identity_ids': sorted(pure_complete), 'impure_eligible_tracks': impure,
            'identity_switches_eligible': switches}


def summarize(rows):
    result = {}
    for arm in ARMS:
        metrics = {}
        for key in ('point_counts', 'association_counts'):
            values = [sum(r[arm][key][name] for r in rows) for name in ('TP', 'FP', 'FN')]
            metrics[key] = counts(*values)
        metrics.update(pure_complete_identities=sum(len(r[arm]['pure_complete_identity_ids']) for r in rows),
            eligible_tracks=sum(r[arm]['eligible_tracks'] for r in rows),
            impure_eligible_tracks=sum(r[arm]['impure_eligible_tracks'] for r in rows),
            identity_switches_eligible=sum(r[arm]['identity_switches_eligible'] for r in rows))
        result[arm] = metrics
    return result


def main():
    reg, generation, lock = (read(OUT / p) for p in ('registration.json', 'generation.json', 'prediction_lock.json'))
    require(reg['cases'] == 128 and reg['kind'] == 'prospective_abstract_temporal_source_guard_study_v1', 'Unexpected study')
    for name, expected in reg['source_sha256'].items():
        require(digest(ROOT / name) == expected, f'Frozen input changed: {name}')
    require(generation['registration_sha256'] == lock['registration_sha256'] == digest(OUT / 'registration.json'),
            'Registration binding differs')
    require(lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == generation['public_sha256'] == digest(OUT / 'public/sequences.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'), 'Prediction lock differs')
    require(generation['labels_sha256'] == digest(OUT / 'labels/sequences.json'), 'Artificial labels changed')
    require((OUT / 'predictions.json').read_bytes() == (OUT / 'predictions_replay.json').read_bytes(), 'Replay differs')
    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256'] == digest(OUT / 'prediction_lock.json'), 'Evaluation lock differs')
    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    predictions_document = read(OUT / 'predictions.json')
    predictions = predictions_document['cases']
    evaluation = read(OUT / 'evaluation.json')
    original_rows = {r['id']: r for r in evaluation['rows']}
    require(len(public) == len(predictions) == len(labels) == 128, 'Changed case denominator')
    require(not predictions_document['labels_opened'] and not predictions_document['project_inputs_used'], 'Input boundary differs')
    rows, rolled, points_checked = [], [], 0
    for case in public:
        sid = case['id']
        pred = predictions[sid]
        old = paths(pred['baseline'], case['selected_frames'])
        new = paths(pred['refined'], case['selected_frames'])
        expected_source = 'baseline' if old-new else 'refined'
        require(pred['guarded']['source'] == expected_source
                and pred['guarded']['tracking'] == pred[expected_source]['tracking'], 'Guard did not select intact stream')
        receipt = pred['guarded']['guard_receipt']
        require(receipt['rolled_back'] == bool(old-new)
                and receipt['guard_has_baseline_constraints'] == bool(old), 'Guard receipt differs')
        require(receipt['lost_baseline_reference_paths'] == [list(map(list, p)) for p in sorted(old-new)],
                'Lost-path receipt differs')
        if old-new:
            rolled.append({'id': sid, 'group': case['group']})
        row = {'id': sid, 'group': case['group']}
        for arm in ARMS:
            row[arm] = recount(case, labels[sid], pred[arm])
            for key, value in row[arm].items():
                require(original_rows[sid][arm][key] == value, f'Independent score differs: {sid}/{arm}/{key}')
        rows.append(row)
        for old_frame, new_frame in zip(case['baseline_frames'], case['refined_frames'], strict=True):
            require({k: v for k, v in old_frame.items() if k != 'peaks'}
                    == {k: v for k, v in new_frame.items() if k != 'peaks'}, 'Frame provenance changed')
            require(len(old_frame['peaks']) == len(new_frame['peaks']), 'Detection count changed')
            points_checked += len(old_frame['peaks'])+len(new_frame['peaks'])
            for a, b in zip(old_frame['peaks'], new_frame['peaks'], strict=True):
                require({k: v for k, v in a.items() if k != 'location'} == {k: v for k, v in b.items() if k != 'location'},
                        'Peak metadata changed')
    totals = summarize(rows)
    require(totals == evaluation['totals'] and rolled == evaluation['rollbacks'], 'Independent aggregate differs')
    for group in {r['group'] for r in rows}:
        require(summarize([r for r in rows if r['group'] == group]) == evaluation['groups'][group], 'Group recount differs')
    lost = [{'id': r['id'], 'group': r['group'], 'lost': sorted(set(r['refined']['pure_complete_identity_ids'])
                -set(r['guarded']['pure_complete_identity_ids']))} for r in rows
            if set(r['refined']['pure_complete_identity_ids'])-set(r['guarded']['pure_complete_identity_ids'])]
    extra_fp = [{'id': r['id'], 'group': r['group'], 'delta':
                 r['guarded']['association_counts']['FP']-r['refined']['association_counts']['FP']}
                for r in rows if r['guarded']['association_counts']['FP'] > r['refined']['association_counts']['FP']]
    extra_impure = [r['id'] for r in rows if r['guarded']['impure_eligible_tracks'] > r['refined']['impure_eligible_tracks']]
    gates = {'strict_pure_complete_gain': totals['guarded']['pure_complete_identities'] > totals['refined']['pure_complete_identities'],
             'no_per_case_pure_complete_losses': not lost, 'no_increased_association_false_pairs': not extra_fp,
             'no_increased_impure_eligible_tracks': not extra_impure,
             'no_point_TP_loss': totals['guarded']['point_counts']['TP'] >= totals['refined']['point_counts']['TP'],
             'no_point_FP_increase': totals['guarded']['point_counts']['FP'] <= totals['refined']['point_counts']['FP'],
             'at_least_one_switch_rollback': any(r['group'] in ('supported_to_fallback', 'fallback_to_supported',
                 'supported_fallback_supported', 'alternating_support', 'irregular_timestamps') for r in rolled),
             'byte_identical_prediction_replay': True}
    require(gates == evaluation['gates'] and all(gates.values()) == evaluation['numerical_gate_passed'], 'Gate recount differs')
    require(lost == evaluation['per_case_correct_complete_identity_losses']
            and extra_fp == evaluation['per_case_additional_false_pairs']
            and extra_impure == evaluation['per_case_additional_impure_eligible_tracks'], 'Failure attribution differs')
    require(points_checked == predictions_document['measurements_strictly_checked'], 'Strict measurement denominator differs')
    max_times, rss = [], []
    for name in ('predictions.resources.json', 'predictions_replay.resources.json'):
        resources = read(OUT / name)
        require(resources['address_space_limits'] == [2**31, 2**31]
                and resources['numerical_threads'] and set(resources['numerical_threads']) == {1}, 'Resource limits differ')
        require(resources['case_max_s'] <= 10. and resources['peak_rss_bytes'] < 2**31, 'Resource budget failed')
        max_times.append(resources['case_max_s'])
        rss.append(resources['peak_rss_bytes'])
    result = {'kind': 'independent_standard_library_temporal_guard_recount_v1', 'all_checks_passed': True,
              'cases_checked': 128, 'observations_geometry_checked_by_worker': points_checked,
              'rows_and_groups_recounted': True, 'prediction_replay_equal': True,
              'guard_selects_intact_existing_streams': True, 'labels_match_actual_selected_stream': True,
              'totals': totals, 'gates': gates, 'numerical_gate_passed': all(gates.values()),
              'rolled_back_cases': len(rolled), 'max_case_s_both_runs': max(max_times), 'max_peak_rss_bytes_both_runs': max(rss),
              'project_metrics_updated': False, 'association_solver_runs': 0,
              'registration_sha256': digest(OUT / 'registration.json'), 'evaluation_sha256': digest(OUT / 'evaluation.json')}
    with (OUT / 'independent_review.json').open('xb') as stream:
        stream.write((json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
