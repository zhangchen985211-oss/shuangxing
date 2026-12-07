"""Cross-cohort, label-free path-divergence audit for the frozen guard.

The report is descriptive.  It opens locked labels only to classify already
scored outcomes; it does not evaluate a new candidate or alter any run.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_synthetic_v1',
    ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_replication_synthetic_v1',
    ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_shifted_mechanism_synthetic_v1',
)
ARM = 'ambiguity_guard_scale_010'
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_shifted_mechanism_synthetic_v1/path_divergence_audit.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def observation_map(tracking):
    result = {}
    for track in tracking['tracks']:
        result[track['track_id']] = {frame: peak for frame, peak in track['observations']}
    return result


def endpoint_paths(tracking, endpoints):
    result = set()
    for track in tracking['tracks']:
        mapping = dict(track['observations'])
        if track['stable'] and all(frame in mapping for frame in endpoints):
            result.add(tuple((frame, mapping[frame]) for frame in endpoints))
    return result


def first_divergence(refined, effective):
    refined_map = observation_map(refined)
    effective_map = observation_map(effective)
    frames = sorted(set(frame for values in refined_map.values() for frame in values)
                    | set(frame for values in effective_map.values() for frame in values))
    for frame in frames:
        admitted, dropped, relinked = [], [], []
        for track_id in sorted(set(refined_map) | set(effective_map), key=str):
            r = refined_map.get(track_id, {}).get(frame)
            e = effective_map.get(track_id, {}).get(frame)
            if r is None and e is not None:
                admitted.append([track_id, e])
            elif r is not None and e is None:
                dropped.append([track_id, r])
            elif r is not None and e is not None and r != e:
                relinked.append([track_id, r, e])
        if admitted or dropped or relinked:
            return {'frame': frame, 'effective_admitted_links': admitted,
                    'effective_dropped_links': dropped,
                    'effective_relinked_tracks': relinked}
    return None


def outcome(row):
    refined = row['refined']
    candidate = row[ARM]
    fn_delta = candidate['association_counts']['FN'] - refined['association_counts']['FN']
    fp_delta = candidate['association_counts']['FP'] - refined['association_counts']['FP']
    pure_loss = sorted(set(refined['pure_complete_identity_ids'])
                       - set(candidate['pure_complete_identity_ids']))
    pure_gain = sorted(set(candidate['pure_complete_identity_ids'])
                       - set(refined['pure_complete_identity_ids']))
    if fn_delta > 0 or fp_delta > 0 or pure_loss:
        label = 'regression'
    elif pure_gain or candidate['association_counts']['TP'] > refined['association_counts']['TP']:
        label = 'gain'
    else:
        label = 'neutral'
    return {'label': label, 'association_fn_delta': fn_delta,
            'association_fp_delta': fp_delta, 'pure_loss': pure_loss,
            'pure_gain': pure_gain}


def main():
    cases = []
    for run in RUNS:
        prediction = read(run / 'predictions.json')
        public = {case['id']: case for case in read(run / 'public/sequences.json')['cases']}
        evaluation = read(run / 'evaluation.json')
        by_id = {row['id']: row for row in evaluation['rows']}
        for case_id, prediction_case in sorted(prediction['cases'].items()):
            guard = prediction_case[ARM]
            refined = guard['refined_diagnostic_tracking']
            effective = guard['raw_diagnostic_tracking']
            endpoints = public[case_id]['selected_frames']
            refined_paths = endpoint_paths(refined, endpoints)
            effective_paths = endpoint_paths(effective, endpoints)
            first = first_divergence(refined, effective)
            result = outcome(by_id[case_id])
            cases.append({
                'cohort': run.name,
                'id': case_id,
                'group': public[case_id]['group'],
                'selected_source': guard['covariance_guard_receipt']['selected_source'],
                'first_path_divergence': first,
                'refined_endpoint_path_count': len(refined_paths),
                'effective_endpoint_path_count': len(effective_paths),
                'refined_paths_lost_by_effective': [list(map(list, path))
                                                    for path in sorted(refined_paths - effective_paths)],
                'refined_paths_gained_by_effective': [list(map(list, path))
                                                      for path in sorted(effective_paths - refined_paths)],
                'effective_retains_all_refined_endpoint_paths': refined_paths <= effective_paths,
                'outcome': result,
            })

    grouped = {}
    for row in cases:
        key = (row['cohort'], row['outcome']['label'])
        grouped.setdefault(key, []).append(row)

    def stats(rows):
        return {
            'cases': len(rows),
            'selected_effective': sum(row['selected_source'] == 'effective' for row in rows),
            'first_divergence_with_admission': sum(
                bool(row['first_path_divergence'] and row['first_path_divergence']['effective_admitted_links'])
                for row in rows),
            'endpoint_retention_pass': sum(row['effective_retains_all_refined_endpoint_paths'] for row in rows),
            'endpoint_retention_fail': sum(not row['effective_retains_all_refined_endpoint_paths'] for row in rows),
            'path_losses': sum(bool(row['refined_paths_lost_by_effective']) for row in rows),
            'path_gains': sum(bool(row['refined_paths_gained_by_effective']) for row in rows),
        }

    report = {
        'kind': 'internal_covariance_guard_cross_cohort_path_divergence_audit_v1',
        'scope': 'descriptive audit of three locked cohorts; no new candidate, tuning, or production change',
        'arm': ARM,
        'cohorts': [run.name for run in RUNS],
        'grouped_summary': {f'{cohort}:{label}': stats(rows)
                            for (cohort, label), rows in sorted(grouped.items())},
        'cohort_summary': {run.name: stats([row for row in cases if row['cohort'] == run.name])
                           for run in RUNS},
        'failure_summary': {
            'shifted_regressions': [row['id'] for row in cases
                                    if row['cohort'] == RUNS[-1].name
                                    and row['outcome']['label'] == 'regression'],
            'shifted_regressions_all_admitted_at_first_divergence': all(
                row['first_path_divergence']
                and row['first_path_divergence']['effective_admitted_links']
                for row in cases if row['cohort'] == RUNS[-1].name
                and row['outcome']['label'] == 'regression'),
            'shifted_regressions_all_lose_refined_endpoint_path': all(
                row['refined_paths_lost_by_effective']
                for row in cases if row['cohort'] == RUNS[-1].name
                and row['outcome']['label'] == 'regression'),
        },
        'cases': cases,
    }
    OUT.write_bytes(encode(report))
    print(json.dumps({
        'output': str(OUT),
        'cohort_summary': report['cohort_summary'],
        'failure_summary': report['failure_summary'],
        'sha256': digest(OUT),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
