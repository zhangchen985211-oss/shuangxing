"""Retrospective simulation of a conservative, label-free guard refinement.

The rule is evaluated only on locked prediction/evaluation artifacts to decide
whether it is worth registering prospectively. It is not a confirmation result
and it does not modify any tracker or project metric.
"""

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
TRANSITION_GROUPS = {
    'supported_to_fallback', 'fallback_to_supported',
    'supported_fallback_supported', 'alternating_support',
    'irregular_timestamps',
}
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_shifted_mechanism_synthetic_v1/conservative_path_pair_rule_audit.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def endpoint_paths(tracking, endpoints):
    paths = set()
    for track in tracking['tracks']:
        mapping = dict(track['observations'])
        if track['stable'] and all(frame in mapping for frame in endpoints):
            paths.add(tuple((frame, mapping[frame]) for frame in endpoints))
    return paths


def pair_count(tracking):
    return sum(len(track['observations']) * (len(track['observations']) - 1) // 2
               for track in tracking['tracks'])


def candidate_allowed(case, guard):
    refined = guard['refined_diagnostic_tracking']
    effective = guard['raw_diagnostic_tracking']
    refined_paths = endpoint_paths(refined, case['selected_frames'])
    effective_paths = endpoint_paths(effective, case['selected_frames'])
    current_guard_pass = guard['covariance_guard_receipt']['selected_source'] == 'effective'
    path_retention = refined_paths <= effective_paths
    pair_non_decrease = pair_count(effective) >= pair_count(refined)
    return {
        'current_guard_pass': current_guard_pass,
        'endpoint_path_retention': path_retention,
        'track_pair_count_refined': pair_count(refined),
        'track_pair_count_effective': pair_count(effective),
        'track_pair_count_non_decrease': pair_non_decrease,
        'select_effective': current_guard_pass and path_retention and pair_non_decrease,
    }


def aggregate(rows, arm):
    counts = {}
    for metric in ('point_counts', 'association_counts'):
        totals = {key: sum(row[arm][metric][key] for row in rows)
                  for key in ('TP', 'FP', 'FN')}
        totals['precision'] = totals['TP'] / (totals['TP'] + totals['FP']) \
            if totals['TP'] + totals['FP'] else None
        totals['recall'] = totals['TP'] / (totals['TP'] + totals['FN']) \
            if totals['TP'] + totals['FN'] else None
        counts[metric] = totals
    counts['pure_complete_identities'] = sum(
        len(row[arm]['pure_complete_identity_ids']) for row in rows)
    counts['eligible_tracks'] = sum(row[arm]['eligible_tracks'] for row in rows)
    counts['impure_eligible_tracks'] = sum(row[arm]['impure_eligible_tracks'] for row in rows)
    counts['identity_switches_eligible'] = sum(row[arm]['identity_switches_eligible'] for row in rows)
    return counts


def main():
    cohorts = []
    for run in RUNS:
        prediction = read(run / 'predictions.json')
        public = {case['id']: case for case in read(run / 'public/sequences.json')['cases']}
        evaluation = read(run / 'evaluation.json')
        rows = {row['id']: row for row in evaluation['rows']}
        simulated_rows = []
        case_records = []
        for case_id, prediction_case in sorted(prediction['cases'].items()):
            guard = prediction_case[ARM]
            decision = candidate_allowed(public[case_id], guard)
            selected_arm = ARM if decision['select_effective'] else 'refined'
            row = rows[case_id]
            simulated_rows.append({
                'id': case_id, 'group': public[case_id]['group'],
                'selected_arm': selected_arm, ARM: row[selected_arm],
            })
            case_records.append({
                'id': case_id,
                'group': public[case_id]['group'],
                'decision': decision,
                'selected_arm': selected_arm,
                'current_guard_outcome': {
                    'association_fn_delta': row[ARM]['association_counts']['FN'] - row['refined']['association_counts']['FN'],
                    'association_fp_delta': row[ARM]['association_counts']['FP'] - row['refined']['association_counts']['FP'],
                    'pure_loss': sorted(set(row['refined']['pure_complete_identity_ids'])
                                        - set(row[ARM]['pure_complete_identity_ids'])),
                },
            })
        transition_ids = {case_id for case_id, case in public.items()
                          if case['group'] in TRANSITION_GROUPS}
        transition_simulated = [row for row in simulated_rows if row['id'] in transition_ids]
        transition_refined = [rows[case_id] for case_id in transition_ids]
        regression = []
        for row in simulated_rows:
            base = rows[row['id']]['refined']
            selected = row[ARM]
            if (selected['association_counts']['FN'] > base['association_counts']['FN']
                    or selected['association_counts']['FP'] > base['association_counts']['FP']
                    or set(base['pure_complete_identity_ids'])
                    - set(selected['pure_complete_identity_ids'])
                    or selected['impure_eligible_tracks'] > base['impure_eligible_tracks']):
                regression.append(row['id'])
        cohorts.append({
            'cohort': run.name,
            'cases': len(simulated_rows),
            'current_guard_effective_selections': sum(
                item['decision']['current_guard_pass'] for item in case_records),
            'enhanced_guard_effective_selections': sum(
                item['decision']['select_effective'] for item in case_records),
            'enhanced_guard_rejections': [item['id'] for item in case_records
                                          if not item['decision']['select_effective']],
            'retrospective_regression_cases': regression,
            'all_registered_safety_conditions_pass': not regression,
            'overall_simulated': aggregate(simulated_rows, ARM),
            'overall_refined': aggregate(list(rows.values()), 'refined'),
            'transition_simulated': aggregate(transition_simulated, ARM),
            'transition_refined': aggregate(transition_refined, 'refined'),
            'cases': case_records,
        })

    report = {
        'kind': 'retrospective_conservative_path_pair_guard_audit_v1',
        'scope': 'locked three-cohort prediction/evaluation artifacts; label-free decision quantities; retrospective only',
        'candidate_rule': {
            'base_rule': 'retain the fixed whole-window ambiguity-set subset rule',
            'path_rule': 'select effective only if every refined stable complete endpoint-reference path is retained by effective',
            'pair_rule': 'select effective only if total within-track observation-pair count does not decrease relative to refined',
            'selection': 'effective if all three conditions pass, otherwise refined',
            'labels_used_by_rule': False,
        },
        'cohort_summary': cohorts,
        'overall_observation': {
            'all_three_cohorts_have_no_retrospective_safety_regressions': all(
                cohort['all_registered_safety_conditions_pass'] for cohort in cohorts),
            'prospective_confirmation_required': True,
        },
    }
    OUT.write_bytes(encode(report))
    print(json.dumps({
        'output': str(OUT),
        'sha256': digest(OUT),
        'summary': [{
            'cohort': c['cohort'],
            'current_effective': c['current_guard_effective_selections'],
            'enhanced_effective': c['enhanced_guard_effective_selections'],
            'rejections': c['enhanced_guard_rejections'],
            'regressions': c['retrospective_regression_cases'],
            'transition_recall': c['transition_simulated']['association_counts']['recall'],
        } for c in cohorts],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
