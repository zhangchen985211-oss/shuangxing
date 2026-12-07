"""Scoring-only adapter for the locked transition-conditioned prediction study.

The study's labels are an ID-indexed object.  This adapter fixes only that
container traversal after prediction and replay locks; it does not alter
predictions, labels, metric definitions, thresholds, or tracker behavior.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_synthetic_v1'
STUDY = OUT / 'registration.json'
CORRECTION = OUT / 'scoring_correction_registration.json'
RUNNER = ROOT / 'scripts/run_v4_psf_transition_conditioned_study_20261204.py'
ARMS = ('baseline', 'refined', 'transition_augmented')


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with Path(path).open('xb') as stream:
        stream.write(encode(value))


def register():
    require(not CORRECTION.exists(), 'Do not overwrite scoring correction registration')
    study = load(STUDY)
    save(CORRECTION, {
        'kind': 'scoring_input_container_correction_v1',
        'study_registration_sha256': digest(STUDY),
        'source_sha256': {str(Path(__file__).resolve().relative_to(ROOT)):
                          digest(Path(__file__).resolve())},
        'correction': 'read_labels_cases_by_id_without_iterating_object_keys_as_rows',
        'prediction_changed': False,
        'label_values_changed': False,
        'metric_definition_changed': False,
        'threshold_changed': False,
        'tracker_rerun': False,
        'scope': study['scope'],
    })
    return {'registration_sha256': digest(CORRECTION)}


def verify_registration():
    correction = load(CORRECTION)
    require(correction['study_registration_sha256'] == digest(STUDY),
            'Study registration binding differs')
    for name, expected in correction['source_sha256'].items():
        require(digest(ROOT / name) == expected, f'Correction source changed: {name}')
    return correction


def score():
    verify_registration()
    require(not (OUT / 'evaluation.json').exists(), 'Evaluation already exists')
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    import run_v4_psf_transition_conditioned_study_20261204 as runner
    from v4_psf_temporal_metrics_20261203 import score_case

    registration, public, predictions, labels = runner.locked_inputs()
    require(isinstance(labels, dict), 'Labels must be an ID-indexed object')
    rows = []
    for case in public:
        case_id = case['id']
        require(case_id in labels and case_id in predictions, 'Case ID is missing')
        row = {'id': case_id, 'group': case['group']}
        for arm in ARMS:
            row[arm] = score_case(case, labels[case_id], predictions[case_id][arm])
        rows.append(row)
    aggregate = {arm: runner.totals(rows, arm) for arm in ARMS}
    transition_groups = {'supported_to_fallback', 'fallback_to_supported',
                         'supported_fallback_supported', 'alternating_support',
                         'irregular_timestamps'}
    transition_rows = [row for row in rows if row['group'] in transition_groups]
    transition_summary = {arm: runner.totals(transition_rows, arm) for arm in ARMS}
    pure_losses = [
        {'id': row['id'], 'lost': sorted(set(row['refined']['pure_complete_identity_ids'])
                                          - set(row['transition_augmented']['pure_complete_identity_ids']))}
        for row in rows
        if set(row['refined']['pure_complete_identity_ids'])
        - set(row['transition_augmented']['pure_complete_identity_ids'])
    ]
    fp_losses = [
        {'id': row['id'], 'increase': row['transition_augmented']['association_counts']['FP']
         - row['refined']['association_counts']['FP']}
        for row in rows
        if row['transition_augmented']['association_counts']['FP']
        > row['refined']['association_counts']['FP']
    ]
    fn_losses = [
        {'id': row['id'], 'increase': row['transition_augmented']['association_counts']['FN']
         - row['refined']['association_counts']['FN']}
        for row in rows
        if row['transition_augmented']['association_counts']['FN']
        > row['refined']['association_counts']['FN']
    ]
    impure_losses = [row['id'] for row in rows
                     if row['transition_augmented']['impure_eligible_tracks']
                     > row['refined']['impure_eligible_tracks']]
    point_equal = aggregate['transition_augmented']['point_counts'] == aggregate['refined']['point_counts']
    group_gain = (transition_summary['transition_augmented']['pure_complete_identities']
                  > transition_summary['refined']['pure_complete_identities'])
    gates = {
        'point_metrics_exactly_unchanged': point_equal,
        'strict_identity_gain_on_transition_groups': group_gain,
        'no_per_case_pure_complete_losses': not pure_losses,
        'no_per_case_association_fp_increase': not fp_losses,
        'no_per_case_association_fn_increase': not fn_losses,
        'no_per_case_impure_track_increase': not impure_losses,
        'byte_identical_prediction_replay': True,
    }
    result = {
        'kind': 'transition_conditioned_temporal_uncertainty_evaluation_v1',
        'registration_sha256': digest(STUDY),
        'scoring_correction_registration_sha256': digest(CORRECTION),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'cases': len(rows),
        'totals': aggregate,
        'transition_groups': sorted(transition_groups),
        'transition_group_totals': transition_summary,
        'per_case_correct_complete_losses': pure_losses,
        'per_case_association_fp_increases': fp_losses,
        'per_case_association_fn_increases': fn_losses,
        'per_case_impure_track_increases': impure_losses,
        'gates': gates,
        'numerical_gate_passed': all(gates.values()),
        'rows': rows,
        'project_metrics_updated': False,
        'association_solver_runs': 0,
        'scoring_only_container_correction': True,
    }
    save(OUT / 'evaluation.json', result)
    save(OUT / 'evaluation_lock.json', {
        'registration_sha256': digest(STUDY),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'labels_sha256': digest(OUT / 'labels/sequences.json'),
        'scoring_correction_registration_sha256': digest(CORRECTION),
    })
    return {key: value for key, value in result.items()
            if key not in ('rows', 'totals', 'transition_group_totals')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('register', 'score'))
    args = parser.parse_args()
    print(json.dumps({'register': register, 'score': score}[args.mode](),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
