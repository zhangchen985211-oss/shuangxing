"""Locked scoring adapter for the scale-sweep label mapping correction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_sweep_synthetic_v1'
RUNNER_PATH = 'scripts/run_v4_psf_transition_conditioned_scale_sweep_20261204.py'
SCRIPT_PATH = 'scripts/score_v4_psf_transition_conditioned_scale_sweep_20261204_correction.py'
CORRECTION = OUT / 'scoring_correction_registration.json'
FAILED_ATTEMPT = OUT / 'scoring_failed_attempt.json'

sys.path.insert(0, str(ROOT / 'scripts'))
import run_v4_psf_transition_conditioned_scale_sweep_20261204 as runner


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def label_index(value):
    """Accept the generated id-to-label object without changing its contents."""
    require(isinstance(value, dict), 'Locked labels must be keyed by case id')
    require(all(isinstance(case_id, str) and isinstance(label, dict)
                for case_id, label in value.items()),
            'Malformed id-keyed labels')
    return value


def self_test():
    sample = {'E0001': {'id': 'E0001', 'truth_frames': []}}
    require(label_index(sample) is sample,
            'Label indexing must preserve the original mapping object')
    try:
        label_index([sample['E0001']])
    except RuntimeError:
        pass
    else:
        raise RuntimeError('List labels should not be accepted by this correction')
    return {'id_keyed_mapping_preserved': True,
            'list_form_rejected': True}


def verify_frozen_study():
    registration = read(OUT / 'registration.json')
    for relative, expected in registration['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen study source changed: {relative}')
    require(digest(ROOT / RUNNER_PATH)
            == registration['source_sha256'][RUNNER_PATH],
            'Original registered runner changed')
    return registration


def register_correction():
    registration = verify_frozen_study()
    require(not CORRECTION.exists(),
            'Do not overwrite a scoring correction registration')
    require(not (OUT / 'evaluation.json').exists()
            and not (OUT / 'evaluation_lock.json').exists(),
            'Scoring has already produced evaluation artifacts')
    require(FAILED_ATTEMPT.exists(),
            'Record the initial scoring-entry failure before correction')
    lock = read(OUT / 'prediction_lock.json')
    replay = read(OUT / 'prediction_replay.json')
    require(lock['registration_sha256'] == digest(OUT / 'registration.json')
            and replay['equal'] is True
            and replay['predictions_sha256'] == lock['predictions_sha256']
            and digest(OUT / 'predictions.json') == lock['predictions_sha256']
            and digest(OUT / 'predictions_replay.json') == lock['predictions_sha256'],
            'Prediction lock or exact replay is not intact')
    correction = {
        'kind': 'scoring_input_container_correction_v1',
        'scope': registration['scope'],
        'study_registration_sha256': digest(OUT / 'registration.json'),
        'failed_attempt_sha256': digest(FAILED_ATTEMPT),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'source_sha256': {SCRIPT_PATH: digest(ROOT / SCRIPT_PATH)},
        'correction': 'consume generated labels as the existing case-id-keyed object',
        'label_values_changed': False,
        'metric_definition_changed': False,
        'threshold_changed': False,
        'prediction_changed': False,
        'tracker_rerun': False,
        'project_truth_or_images_used': False,
    }
    with CORRECTION.open('xb') as stream:
        stream.write(encode(correction))
    return {'scoring_correction_registration_sha256': digest(CORRECTION),
            'correction_script_sha256': digest(ROOT / SCRIPT_PATH)}


def verify_correction():
    registration = verify_frozen_study()
    correction = read(CORRECTION)
    require(correction['kind'] == 'scoring_input_container_correction_v1'
            and correction['study_registration_sha256']
            == digest(OUT / 'registration.json')
            and correction['failed_attempt_sha256'] == digest(FAILED_ATTEMPT)
            and correction['prediction_lock_sha256']
            == digest(OUT / 'prediction_lock.json')
            and correction['source_sha256'] == {SCRIPT_PATH: digest(ROOT / SCRIPT_PATH)},
            'Scoring correction binding differs')
    require(correction['label_values_changed'] is False
            and correction['metric_definition_changed'] is False
            and correction['threshold_changed'] is False
            and correction['prediction_changed'] is False
            and correction['tracker_rerun'] is False,
            'Correction exceeded its registered scope')
    return registration, correction


def locked_inputs():
    verify_correction()
    reg, public, predictions, labels = runner.locked_inputs()
    labels = label_index(labels)
    require(set(labels) == {case['id'] for case in public},
            'Label IDs do not match the locked public cohort')
    return reg, public, predictions, labels


def score():
    from v4_psf_temporal_metrics_20261203 import score_case

    reg, public, predictions, labels = locked_inputs()
    rows = []
    for case in public:
        case_id = case['id']
        row = {'id': case_id, 'group': case['group']}
        for arm in reg['arms']:
            row[arm] = score_case(case, labels[case_id], predictions[case_id][arm])
        rows.append(row)
    arms = reg['arms']
    aggregate = {arm: runner.totals(rows, arm) for arm in arms}
    transition_groups = reg['transition_groups_for_primary_comparison']
    transition_rows = [row for row in rows if row['group'] in transition_groups]
    transition_summary = {
        arm: runner.totals(transition_rows, arm) for arm in arms
    }
    scale_results = {
        arm: runner._per_scale_diagnostics(rows, transition_rows, arm)
        for arm in reg['scale_by_arm']
    }
    result = {
        'kind': 'transition_conditioned_covariance_scale_sweep_evaluation_v1',
        'registration_sha256': digest(OUT / 'registration.json'),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'scoring_correction_registration_sha256': digest(CORRECTION),
        'cases': len(rows),
        'arms': arms,
        'scale_by_arm': reg['scale_by_arm'],
        'totals': aggregate,
        'transition_groups': transition_groups,
        'transition_group_totals': transition_summary,
        'scale_results': scale_results,
        'rows': rows,
        'project_metrics_updated': False,
        'association_solver_runs': 0,
    }
    with (OUT / 'evaluation.json').open('xb') as stream:
        stream.write(encode(result))
    with (OUT / 'evaluation_lock.json').open('xb') as stream:
        stream.write(encode({
            'registration_sha256': digest(OUT / 'registration.json'),
            'evaluation_sha256': digest(OUT / 'evaluation.json'),
            'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
            'labels_sha256': digest(OUT / 'labels/sequences.json'),
            'scoring_correction_registration_sha256': digest(CORRECTION),
        }))
    return {
        'cases': len(rows),
        'totals': aggregate,
        'transition_group_totals': transition_summary,
        'scale_results': scale_results,
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('self-test', 'register', 'score'))
    args = parser.parse_args()
    if args.mode == 'self-test':
        result = self_test()
    elif args.mode == 'register':
        result = register_correction()
    else:
        result = score()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
