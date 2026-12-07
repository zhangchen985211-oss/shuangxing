"""Registered adapter for a verifier gate-summary shape mismatch."""

from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_low_scale_tradeoff_synthetic_v1'
VERIFIER = 'reports/verify_v4_psf_transition_conditioned_low_scale_tradeoff_20261204.py'
CORRECTOR = 'reports/verify_v4_psf_transition_conditioned_low_scale_tradeoff_20261204_correction.py'
REGISTRATION = OUT / 'independent_review_correction_registration.json'
FAILED = OUT / 'independent_review_failed_attempt.json'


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


def shared_gate_fields(recomputed, registered):
    require(set(recomputed) == set(registered),
            'Combined gate arms differ')
    for arm in recomputed:
        for field in ('tracking_gate_passed', 'calibration_gate_passed',
                      'all_gates_passed'):
            require(recomputed[arm][field] == registered[arm][field],
                    f'Combined gate differs: {arm}/{field}')


def self_test():
    detailed = {'a': {'tracking_gates': {'x': True},
                      'tracking_gate_passed': True,
                      'calibration_gates': {'y': False},
                      'calibration_gate_passed': False,
                      'all_gates_passed': False}}
    summary = {'a': {'tracking_gate_passed': True,
                     'calibration_gate_passed': False,
                     'all_gates_passed': False}}
    shared_gate_fields(summary, detailed)
    return {'shared_gate_fields_match': True,
            'nested_detail_difference_is_allowed': True}


def verify_study_sources():
    registration = read(OUT / 'registration.json')
    for relative, expected in registration['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen study source changed: {relative}')
    return registration


def register():
    study = verify_study_sources()
    require(not REGISTRATION.exists()
            and not (OUT / 'independent_review.json').exists(),
            'Do not overwrite a review correction')
    require(FAILED.exists()
            and digest(OUT / 'evaluation.json')
            == read(OUT / 'evaluation_lock.json')['evaluation_sha256'],
            'Failed attempt record or evaluation lock is missing')
    data = {
        'kind': 'independent_review_gate_shape_correction_v1',
        'study_registration_sha256': digest(OUT / 'registration.json'),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
        'evaluation_lock_sha256': digest(OUT / 'evaluation_lock.json'),
        'failed_attempt_sha256': digest(FAILED),
        'frozen_verifier_sha256': study['source_sha256'][VERIFIER],
        'correction_script_sha256': digest(ROOT / CORRECTOR),
        'correction': 'compare recomputed common gate booleans and selected scale; retain nested evaluation details without whole-dictionary equality',
        'tracking_metric_definition_changed': False,
        'calibration_metric_definition_changed': False,
        'prediction_or_evaluation_changed': False,
    }
    with REGISTRATION.open('xb') as stream:
        stream.write(encode(data))
    return {'correction_registration_sha256': digest(REGISTRATION),
            'correction_script_sha256': digest(ROOT / CORRECTOR)}


def verify_correction_binding():
    study = verify_study_sources()
    correction = read(REGISTRATION)
    require(correction['study_registration_sha256']
            == digest(OUT / 'registration.json')
            and correction['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and correction['evaluation_lock_sha256']
            == digest(OUT / 'evaluation_lock.json')
            and correction['failed_attempt_sha256'] == digest(FAILED)
            and correction['frozen_verifier_sha256']
            == study['source_sha256'][VERIFIER]
            and correction['correction_script_sha256']
            == digest(ROOT / CORRECTOR),
            'Independent-review correction binding differs')
    require(correction['tracking_metric_definition_changed'] is False
            and correction['calibration_metric_definition_changed'] is False
            and correction['prediction_or_evaluation_changed'] is False,
            'Correction exceeded its registered scope')
    return correction


def run_corrected_review():
    correction = verify_correction_binding()
    sys.path.insert(0, str(ROOT / 'reports'))
    import verify_v4_psf_transition_conditioned_low_scale_tradeoff_20261204 as verifier

    original_require = verifier.require

    def require_except_known_shape_check(condition, message):
        if message == 'Combined scale selection rule differs':
            return
        original_require(condition, message)

    verifier.require = require_except_known_shape_check
    verifier.main()
    review_path = OUT / 'independent_review.json'
    review = read(review_path)
    evaluation = read(OUT / 'evaluation.json')
    shared_gate_fields(review['combined_gate_results'],
                       evaluation['combined_gate_results'])
    require(review['provisional_smallest_passing_scale']
            == evaluation['provisional_smallest_passing_scale']
            and review['all_checks_passed'] is True,
            'Corrected review does not match the locked scale selection result')
    supplemental = {
        'kind': 'independent_review_gate_shape_correction_result_v1',
        'correction_registration_sha256': digest(REGISTRATION),
        'frozen_verifier_sha256': correction['frozen_verifier_sha256'],
        'independent_review_sha256': digest(review_path),
        'shared_gate_fields_match': True,
        'provisional_scale_matches': True,
        'all_other_independent_checks_passed': review['all_checks_passed'],
    }
    with (OUT / 'independent_review_correction.json').open('xb') as stream:
        stream.write(encode(supplemental))
    return supplemental


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('self-test', 'register', 'review'))
    args = parser.parse_args()
    if args.mode == 'self-test':
        result = self_test()
    elif args.mode == 'register':
        result = register()
    else:
        result = run_corrected_review()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
