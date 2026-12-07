"""Run the second independent confirmation of the frozen ambiguity guard."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import run_v4_psf_internal_covariance_guard_20261204 as base
import v4_psf_internal_filter_covariance_guard_replication_fixtures_20261204 as fixtures


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_replication_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_synthetic_v1'
REG = OUT / 'registration.json'
PARENT_ARTIFACTS = base.PARENT_ARTIFACTS
BOOTSTRAP = {**base.BOOTSTRAP, 'seed': 2026120503}
SOURCES = tuple(dict.fromkeys((
    *base.SOURCES,
    'scripts/v4_psf_internal_filter_covariance_guard_replication_fixtures_20261204.py',
    'scripts/run_v4_psf_internal_covariance_guard_replication_20261204.py',
    'reports/verify_v4_psf_internal_covariance_guard_replication_20261204.py',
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
    base.PARENT_ARTIFACTS = PARENT_ARTIFACTS
    base.SOURCES = SOURCES
    base.BOOTSTRAP = BOOTSTRAP
    base.__file__ = str(Path(__file__).resolve())


def source_pins():
    parent_reg = base.load(PARENT / 'registration.json')
    parent_review = base.load(PARENT / 'main_final_review.json')
    base.require(parent_review['decision'].startswith(
        'The fixed-scale whole-window ambiguity guard passes'),
        'The parent guard review does not authorize replication')
    pins = {
        str((PARENT / name).relative_to(ROOT)): digest(PARENT / name)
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


def register_replication():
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
    )
    previous = {case['seed'] for module in old_modules for case in module.plan()}
    current = {case['seed'] for case in fixtures.plan()}
    base.require(len(current) == 128 and not previous & current,
                 'Replication seeds overlap an earlier cohort')
    base.require(not OUT.exists(), 'Do not overwrite a registered replication')
    base.source_pins = source_pins
    result = base.register_guard()
    registration = base.load(REG)
    registration.update({
        'study_role': 'second_independent_confirmation_of_frozen_ambiguity_guard',
        'confirmation_of': {
            'parent_main_review_sha256': digest(PARENT / 'main_final_review.json'),
            'policy': 'exactly the registered ambiguity_guard_scale_010 policy',
            'seed_overlap_with_prior_guard_cohort': False,
        },
        'confirmation_analysis': BOOTSTRAP,
    })
    REG.write_bytes(base.encode(registration))
    return {'registration_sha256': digest(REG), 'cases': 128,
            'seed_overlap_with_prior_guard_cohort': False,
            'bootstrap_replicates': BOOTSTRAP['replicates']}


def main():
    configure()
    base.bind_screen()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'generate', 'predict',
                                          'replay', 'score', 'verify', 'worker'))
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.stage == 'register': result = register_replication()
    elif args.stage == 'generate': result = base.generate()
    elif args.stage == 'predict': result = base.predict(False)
    elif args.stage == 'replay': result = base.predict(True)
    elif args.stage == 'score': result = base.score()
    elif args.stage == 'verify':
        import verify_v4_psf_internal_covariance_guard_replication_20261204 as verifier
        result = verifier.run()
    else:
        base.require(args.output is not None, 'Worker output path is required')
        base.worker(Path(args.output)); result = {'worker_output': args.output}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
