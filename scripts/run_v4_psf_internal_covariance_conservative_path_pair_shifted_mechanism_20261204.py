"""Prospective confirmation of the conservative covariance guard."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import run_v4_psf_internal_covariance_guard_20261204 as base
import v4_psf_internal_covariance_conservative_path_pair_guard_20261204 as guard
import v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_fixtures_20261204 as fixtures


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_conservative_path_pair_shifted_mechanism_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_shifted_mechanism_synthetic_v1'
REG = OUT / 'registration.json'
PARENT_ARTIFACTS = base.PARENT_ARTIFACTS
BOOTSTRAP = {**base.BOOTSTRAP, 'seed': 2026120507,
             'estimand': 'pooled transition-group association recall difference: conservative_path_pair_guard minus refined'}
SOURCES = tuple(dict.fromkeys((
    *base.SOURCES,
    'scripts/v4_psf_internal_covariance_conservative_path_pair_guard_20261204.py',
    'scripts/v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_fixtures_20261204.py',
    'scripts/run_v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_20261204.py',
    'reports/verify_v4_psf_internal_covariance_guard_shifted_mechanism_20261204.py',
    'reports/verify_v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_20261204.py',
)))


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def configure():
    base.OUT = OUT
    base.PARENT = PARENT
    base.REG = REG
    base.fixtures = fixtures
    base.guard = guard
    base.PARENT_ARTIFACTS = PARENT_ARTIFACTS
    base.SOURCES = SOURCES
    base.BOOTSTRAP = BOOTSTRAP
    base.__file__ = str(Path(__file__).resolve())


def source_pins():
    parent_reg = base.load(PARENT / 'registration.json')
    parent_review = base.load(PARENT / 'main_final_review.json')
    base.require(parent_review['decision'].startswith(
        'Reject the fixed-scale whole-window ambiguity guard'),
        'The shifted-mechanism review does not authorize conservative-guard confirmation')
    pins = {str((PARENT / name).relative_to(ROOT)): digest(PARENT / name)
            for name in PARENT_ARTIFACTS}
    for relative, expected in parent_reg['source_sha256'].items():
        base.require(digest(ROOT / relative) == expected,
                     f'Inherited frozen source changed: {relative}')
        pins[relative] = expected
    for relative in SOURCES:
        actual = digest(ROOT / relative)
        if relative in pins:
            base.require(pins[relative] == actual,
                         f'Frozen source changed: {relative}')
        pins[relative] = actual
    return dict(sorted(pins.items()))


def register_conservative():
    old_modules = (
        __import__('v4_psf_temporal_fixtures_20261203'),
        __import__('v4_psf_mode_disagreement_fixtures_20261203'),
        __import__('v4_psf_transition_conditioned_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_scale_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_scale_confirmation_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_low_scale_fixtures_20261204'),
        __import__('v4_psf_transition_gate_fixtures_20261204'),
        __import__('v4_psf_persistent_fallback_gate_fixtures_20261204'),
        __import__('v4_psf_internal_filter_covariance_fixtures_20261204'),
        __import__('v4_psf_internal_filter_covariance_confirmation_fixtures_20261204'),
        __import__('v4_psf_internal_filter_covariance_guard_fixtures_20261204'),
        __import__('v4_psf_internal_filter_covariance_guard_replication_fixtures_20261204'),
        __import__('v4_psf_internal_filter_covariance_guard_shifted_mechanism_fixtures_20261204'),
    )
    previous = {case['seed'] for module in old_modules for case in module.plan()}
    current = {case['seed'] for case in fixtures.plan()}
    base.require(len(current) == 128 and not previous & current,
                 'Conservative shifted-mechanism seeds overlap an earlier cohort')
    base.require(not OUT.exists(), 'Do not overwrite a registered conservative study')
    base.source_pins = source_pins
    result = base.register_guard()
    registration = base.load(REG)
    registration.update({
        'study_role': 'prospective_confirmation_of_conservative_guard_on_fresh_shifted_mechanism_cohort',
        'mechanism_shift': fixtures.configuration()['distribution_shift'],
        'confirmation_analysis': BOOTSTRAP,
        'candidate': {
            **registration['candidate'],
            'policy': 'select effective only when the frozen ambiguity-set subset rule, refined complete endpoint-path retention, and nondecreasing total within-track observation-pair count all pass; otherwise select refined',
            'path_rule': 'all stable refined complete endpoint-reference paths must be retained by effective',
            'pair_rule': 'effective total within-track observation-pair count must be at least refined count',
        },
        'retrospective_basis': {
            'artifact': str((PARENT / 'conservative_path_pair_rule_audit.json').relative_to(ROOT)),
            'sha256': digest(PARENT / 'conservative_path_pair_rule_audit.json'),
            'used_for_registration_only': True,
            'labels_used_by_candidate': False,
        },
    })
    REG.write_bytes(base.encode(registration))
    return {'registration_sha256': digest(REG), 'cases': 128,
            'seed_overlap_with_prior_cohorts': False,
            'bootstrap_replicates': BOOTSTRAP['replicates']}


def main():
    configure()
    base.bind_screen()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'generate', 'predict',
                                          'replay', 'score', 'verify', 'worker'))
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.stage == 'register':
        result = register_conservative()
    elif args.stage == 'generate':
        result = base.generate()
    elif args.stage == 'predict':
        result = base.predict(False)
    elif args.stage == 'replay':
        result = base.predict(True)
    elif args.stage == 'score':
        result = base.score()
    elif args.stage == 'verify':
        import verify_v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_20261204 as verifier
        result = verifier.run()
    else:
        base.require(args.output is not None, 'Worker output path is required')
        base.worker(Path(args.output))
        result = {'worker_output': args.output}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
