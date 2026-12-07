"""Run a preregistered, independent synthetic confirmation of fixed scale 0.10."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import run_v4_psf_internal_covariance_screen_20261204 as screen
import v4_psf_internal_filter_covariance_confirmation_fixtures_20261204 as fixtures
import v4_psf_internal_filter_covariance_fixtures_20261204 as prior_fixtures


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_confirmation_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_synthetic_v1'
REG = OUT / 'registration.json'
PARENT_ARTIFACTS = (
    'registration.json', 'generation.json', 'prediction_lock.json',
    'evaluation.json', 'evaluation_lock.json', 'independent_review.json',
    'main_final_review.json',
)
SOURCES = (
    *screen.SOURCES,
    'scripts/v4_psf_internal_filter_covariance_confirmation_fixtures_20261204.py',
    'scripts/run_v4_psf_internal_covariance_confirmation_20261204.py',
    'reports/verify_v4_psf_internal_covariance_confirmation_20261204.py',
)
BOOTSTRAP = {
    'estimand': 'pooled transition-group association recall difference: filter_only_scale_010 minus refined',
    'sampling_unit': 'whole synthetic scenario; resample separately within each registered transition group',
    'groups': list(screen.TRANSITION_GROUPS),
    'replicates': 20000,
    'seed': 2026120499,
    'interval': 'two-sided 95% percentile interval using linear quantiles',
    'positive_confirmation': 'lower confidence limit is greater than zero',
}


def bind_screen():
    screen.OUT = OUT
    screen.PARENT = PARENT
    screen.REG = REG
    screen.fixtures = fixtures
    screen.SOURCES = SOURCES
    screen.PARENT_ARTIFACTS = PARENT_ARTIFACTS


def confirm_old_seeds_are_disjoint():
    previous = {case['seed'] for case in prior_fixtures.plan()}
    current = {case['seed'] for case in fixtures.plan()}
    screen.require(len(current) == 128 and not (previous & current),
                   'Confirmation seeds overlap the screened cohort')
    return len(previous), len(current)


def register_confirmation():
    prior_count, current_count = confirm_old_seeds_are_disjoint()
    result = screen.register()
    registration = screen.load(REG)
    registration.update({
        'study_role': 'prospective_independent_confirmation_of_fixed_scale_010',
        'confirmation_of': {
            'parent_main_review_sha256': screen.digest(PARENT / 'main_final_review.json'),
            'candidate': 'filter_only_scale_010',
            'effective_covariance_scale': 0.10,
            'confirmation_seed_overlap_with_screen': False,
            'previous_screen_seed_count': prior_count,
            'confirmation_seed_count': current_count,
        },
        'confirmation_analysis': BOOTSTRAP,
        'confirmation_decision_rule': {
            'all_registered_tracking_gates_must_pass': True,
            'primary_bootstrap_interval_lower_bound_must_exceed_zero': True,
            'point_metrics_must_remain_exactly_unchanged': True,
            'otherwise': 'reject this candidate; do not tune on the confirmation cohort',
        },
    })
    REG.write_bytes(screen.encode(registration))
    result['registration_sha256'] = screen.digest(REG)
    result['confirmation_seed_overlap_with_screen'] = False
    result['bootstrap_replicates'] = BOOTSTRAP['replicates']
    return result


def predict(replay=False):
    screen.verify_sources()
    screen.require(not (OUT / 'evaluation.json').exists(), 'Scoring already started')
    target = OUT / ('predictions_replay.json' if replay else 'predictions.json')
    screen.require(not target.exists(), 'Never overwrite predictions')
    env = dict(os.environ)
    env.update({
        'PYTHONPATH': f'{ROOT / "dualstar_assoc"}:{ROOT / "scripts"}',
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
    })
    registration = screen.load(REG)
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), 'worker',
         '--output', str(target)],
        cwd=ROOT, env=env, check=True,
        timeout=registration['resource_limits']['worker_timeout_s'])
    screen.verify_sources()
    prediction = screen.load(target)
    generation = screen.load(OUT / 'generation.json')
    resources = screen.load(target.with_suffix('.resources.json'))
    screen.require(resources['max_case_s'] <= registration['resource_limits']['case_budget_s']
                   and resources['peak_rss_bytes']
                   < registration['resource_limits']['address_space_bytes'],
                   'Resource gate failed')
    screen.require(prediction['registration_sha256'] == screen.digest(REG)
                   and prediction['public_sha256'] == generation['public_sha256']
                   and prediction['arms'] == list(screen.ARMS)
                   and prediction['effective_covariance_scale'] == screen.EFFECTIVE_SCALE,
                   'Prediction binding or candidate differs')
    if replay:
        screen.require(target.read_bytes() == (OUT / 'predictions.json').read_bytes(),
                       'Prediction replay differs byte for byte')
        screen.save(OUT / 'prediction_replay.json', {
            'equal': True, 'predictions_sha256': screen.digest(target)})
    else:
        screen.save(OUT / 'prediction_lock.json', {
            'registration_sha256': screen.digest(REG),
            'generation_sha256': screen.digest(OUT / 'generation.json'),
            'public_sha256': screen.digest(OUT / 'public/sequences.json'),
            'predictions_sha256': screen.digest(target),
            'resources_sha256': screen.digest(target.with_suffix('.resources.json')),
            'labels_opened': False,
        })
    return {'replay': replay, 'predictions_sha256': screen.digest(target), **resources}


def main():
    bind_screen()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'generate', 'predict',
                                          'replay', 'score', 'worker'))
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.stage == 'register':
        result = register_confirmation()
    elif args.stage == 'generate':
        result = screen.generate()
    elif args.stage == 'predict':
        result = predict(False)
    elif args.stage == 'replay':
        result = predict(True)
    elif args.stage == 'score':
        result = screen.score()
    else:
        screen.require(args.output is not None, 'Worker output path is required')
        screen.worker(Path(args.output))
        result = {'worker_output': args.output}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
