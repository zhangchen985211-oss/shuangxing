"""Run a prospective synthetic screen of the fixed-scale ambiguity guard."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from threadpoolctl import threadpool_info

import run_v4_psf_internal_covariance_screen_20261204 as screen
import v4_psf_internal_covariance_ambiguity_guard_20261204 as guard
import v4_psf_internal_filter_covariance_guard_fixtures_20261204 as fixtures
from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_confirmation_synthetic_v1'
REG = OUT / 'registration.json'
GATE_ARM = 'ambiguity_guard_scale_010'
RAW_ARM = 'filter_only_scale_010_raw_diagnostic'
ARMS = ('baseline', 'refined', GATE_ARM)
EFFECTIVE_SCALE = 0.10
TRANSITION_GROUPS = (
    'supported_to_fallback', 'fallback_to_supported',
    'supported_fallback_supported', 'alternating_support',
    'irregular_timestamps',
)
PARENT_ARTIFACTS = (
    'registration.json', 'generation.json', 'prediction_lock.json',
    'evaluation.json', 'evaluation_lock.json', 'independent_review.json',
    'confirmation_statistics.json', 'main_final_review.json',
)
SOURCES = tuple(dict.fromkeys((
    *screen.SOURCES,
    'scripts/v4_psf_internal_covariance_ambiguity_guard_20261204.py',
    'scripts/v4_psf_internal_filter_covariance_guard_fixtures_20261204.py',
    'scripts/run_v4_psf_internal_covariance_guard_20261204.py',
    'reports/verify_v4_psf_internal_covariance_guard_20261204.py',
)))
BOOTSTRAP = {
    'estimand': 'pooled transition-group association recall difference: ambiguity_guard_scale_010 minus refined',
    'sampling_unit': 'whole synthetic scenario; resample separately within each registered transition group',
    'groups': list(TRANSITION_GROUPS),
    'replicates': 20000,
    'seed': 2026120501,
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
    screen.ARMS = ARMS
    screen.GATE_ARM = GATE_ARM
    screen.EFFECTIVE_SCALE = EFFECTIVE_SCALE
    screen.TRANSITION_GROUPS = TRANSITION_GROUPS
    screen.verify_sources = verify_sources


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(value))


def source_pins():
    parent_reg = load(PARENT / 'registration.json')
    parent_review = load(PARENT / 'main_final_review.json')
    require(parent_review['decision'].startswith('Reject the unguarded fixed-scale covariance candidate'),
            'The parent review does not authorize the ambiguity-guard study')
    pins = {
        str((PARENT / name).relative_to(ROOT)): digest(PARENT / name)
        for name in PARENT_ARTIFACTS}
    for relative, expected in parent_reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Inherited frozen source changed: {relative}')
        pins[relative] = expected
    for relative in SOURCES:
        actual = digest(ROOT / relative)
        if relative in pins:
            require(pins[relative] == actual,
                    f'Frozen source changed: {relative}')
        pins[relative] = actual
    return dict(sorted(pins.items()))


def register_guard():
    require(not OUT.exists(), 'Do not overwrite a registered ambiguity-guard study')
    plan = fixtures.plan()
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
    )
    old_seeds = {case['seed'] for module in old_modules for case in module.plan()}
    require(len(plan) == 128
            and len({case['id'] for case in plan}) == 128
            and len({case['seed'] for case in plan}) == 128
            and not old_seeds & {case['seed'] for case in plan},
            'Guard cohort is incomplete or overlaps an earlier synthetic cohort')
    base_config = private_tracker(TRACKER_ARMS[1]).TrackingConfig()
    save(REG, {
        'kind': 'prospective_tracker_internal_covariance_ambiguity_guard_v1',
        'study_role': 'independent_guard_confirmation_after_unguarded_candidate_failure',
        'scope': 'abstract_timestamped_2d_tracking; public observation coordinates and reported measurement covariance frozen; not_project_accuracy',
        'parent_registration_sha256': digest(PARENT / 'registration.json'),
        'parent_main_review_sha256': digest(PARENT / 'main_final_review.json'),
        'parent_artifact_sha256': {name: digest(PARENT / name) for name in PARENT_ARTIFACTS},
        'source_sha256': source_pins(),
        'fixture_configuration': fixtures.configuration(),
        'arms': list(ARMS),
        'raw_diagnostic_arm': RAW_ARM,
        'candidate': {
            'arm': GATE_ARM,
            'raw_internal_covariance_arm': RAW_ARM,
            'tracker_config': base_config.__dict__,
            'effective_covariance_scale': EFFECTIVE_SCALE,
            'policy': 'select the refined complete-window tracking result if raw filter-only ambiguous_assignment frame set is not a subset of refined frame set; otherwise select raw filter-only result',
            'selection_scope': 'offline whole camera window',
            'label_free': True,
            'reported_measurement_covariance_changed': False,
        },
        'cases': 128,
        'plan_sha256': sha256(encode(plan)).hexdigest(),
        'transition_groups_for_primary_comparison': list(TRANSITION_GROUPS),
        'tracking_gate': {
            'point_metrics_exactly_unchanged': True,
            'strict_pure_complete_identity_gain_on_transition_groups': True,
            'no_per_case_pure_complete_loss': True,
            'no_per_case_association_fp_increase': True,
            'no_per_case_association_fn_increase': True,
            'no_per_case_impure_track_increase': True,
            'exact_replay_and_independent_recount': True,
        },
        'confirmation_analysis': BOOTSTRAP,
        'confirmation_decision_rule': {
            'all_registered_tracking_gates_must_pass': True,
            'primary_bootstrap_interval_lower_bound_must_exceed_zero': True,
            'otherwise': 'reject the guard; do not tune on this cohort',
        },
        'resource_limits': {
            'threads': 1, 'address_space_bytes': 2**31,
            'worker_timeout_s': 180.0, 'case_budget_s': 20.0,
        },
        'limitations': [
            'Observations and labels are generated by an abstract synthetic mechanism.',
            'The marginal Gaussian score does not model temporal or cross-target dependence.',
            'The covariance weighting and ambiguity guard are a tracker behavior screen, not calibrated posterior uncertainty.',
            'Passing this cohort does not update project metrics or production settings.',
        ],
        'stop': 'no post-score tuning, replacement samples, or production parameter changes',
        'project_truth_used': False, 'project_images_used': 0,
        'association_solver_runs': 0,
    })
    return {'registration_sha256': digest(REG), 'cases': len(plan),
            'candidate': {'effective_covariance_scale': EFFECTIVE_SCALE,
                          'selection_scope': 'offline whole camera window'}}


def verify_sources():
    reg = load(REG)
    for relative, expected in reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen study source changed: {relative}')
    require(fixtures.configuration() == reg['fixture_configuration']
            and reg['arms'] == list(ARMS)
            and reg['candidate']['arm'] == GATE_ARM
            and reg['candidate']['effective_covariance_scale'] == EFFECTIVE_SCALE
            and reg['confirmation_analysis'] == BOOTSTRAP,
            'Registered fixture or candidate differs')
    for name, expected in reg['parent_artifact_sha256'].items():
        require(digest(PARENT / name) == expected,
                f'Parent evidence changed: {name}')
    return reg


def generate():
    reg = verify_sources()
    plan = fixtures.plan()
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256'],
            'Guard sample plan changed')
    public, labels, fingerprints = [], {}, set()
    for case in plan:
        observation, truth = fixtures.render(case)
        fingerprint = sha256(encode({key: value for key, value in observation.items()
                                     if key not in ('id', 'group')})).hexdigest()
        require(fingerprint not in fingerprints, 'Duplicate public sequence')
        fingerprints.add(fingerprint)
        public.append(observation); labels[case['id']] = truth
    save(OUT / 'public/sequences.json', {'cases': public})
    save(OUT / 'labels/sequences.json', {'cases': labels})
    save(OUT / 'generation.json', {
        'registration_sha256': digest(REG), 'cases': len(public),
        'unique_public_sequences': len(fingerprints),
        'groups': dict(Counter(case['group'] for case in public)),
        'public_sha256': digest(OUT / 'public/sequences.json'),
        'labels_sha256': digest(OUT / 'labels/sequences.json'),
    })
    return {'generated': len(public),
            'public_sha256': digest(OUT / 'public/sequences.json')}


def worker(target):
    sys.addaudithook(screen.prediction_read_guard)
    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
    pools = threadpool_info()
    require(pools and all(pool['num_threads'] == 1 for pool in pools),
            'Unexpected numeric thread count')
    reg = verify_sources()
    generation = load(OUT / 'generation.json')
    public_path = OUT / 'public/sequences.json'
    require(generation['registration_sha256'] == digest(REG)
            and generation['public_sha256'] == digest(public_path),
            'Generation binding differs')
    cases = load(public_path)['cases']
    tracker = private_tracker(TRACKER_ARMS[1])
    base_cfg = tracker.TrackingConfig()
    require(base_cfg.innovation_gate_d2 == 9.21
            and reg['candidate']['tracker_config'] == base_cfg.__dict__,
            'Runtime tracker configuration differs')
    camera = screen.PublicCamera(fixtures.mechanism.K, 128, 128, 0.02)
    inverse = fixtures.mechanism.INVERSE
    results, case_times = [], []
    checked = 0
    stream_hashes = {}
    for case in cases:
        start = time.monotonic()
        deadline = start + reg['resource_limits']['case_budget_s']
        predictions = {}
        for source in ('baseline', 'refined'):
            frames = case[f'{source}_frames']
            checked += screen.validate_measurements(frames, camera, inverse)
            predictions[source] = {
                'source': source,
                'tracking': tracker.track_camera(frames, 5.0, base_cfg),
            }
        refined = case['refined_frames']
        original_refined_hash = sha256(encode(refined)).hexdigest()
        effective_frames, receipts = screen.augment(
            case['baseline_frames'], refined, case['measurement_sources'],
            inverse, scale=EFFECTIVE_SCALE)
        require(sha256(encode(refined)).hexdigest() == original_refined_hash,
                'Tracker-internal covariance preparation mutated public measurements')
        checked += screen.validate_measurements(effective_frames, camera, inverse)
        guarded = guard.track_camera_window_guard(
            refined, effective_frames, 5.0, base_cfg, tracker)
        raw_tracking = guarded['raw_effective_tracking']
        guarded_tracking = guarded['tracking']
        predictions[GATE_ARM] = {
            'source': 'refined',
            'tracking': guarded_tracking,
            'raw_diagnostic_tracking': raw_tracking,
            'refined_diagnostic_tracking': guarded['refined_tracking'],
            'covariance_guard_receipt': guarded['selection_receipt'],
            'effective_filter_frames': effective_frames,
            'covariance_intervention': receipts,
            'covariance_guard_policy': reg['candidate']['policy'],
            'effective_covariance_scale': EFFECTIVE_SCALE,
            'effective_filter_input_sha256': sha256(encode(effective_frames)).hexdigest(),
        }
        stream_hashes[case['id']] = {
            source: sha256(encode(case[f'{source}_frames'])).hexdigest()
            for source in ('baseline', 'refined')}
        require(time.monotonic() <= deadline,
                f'Per-case budget exceeded for {case["id"]}')
        case_times.append(time.monotonic() - start)
        results.append((case['id'], predictions))
    save(target, {
        'kind': 'internal_covariance_ambiguity_guard_predictions_v1',
        'registration_sha256': digest(REG), 'public_sha256': digest(public_path),
        'arms': list(ARMS), 'raw_diagnostic_arm': RAW_ARM,
        'effective_covariance_scale': EFFECTIVE_SCALE,
        'cases': dict(results), 'observation_stream_sha256_by_case': stream_hashes,
        'strict_measurements_checked': checked, 'labels_opened': False,
        'project_images_used': False, 'association_solver_runs': 0,
    })
    save(Path(target).with_suffix('.resources.json'), {
        'max_case_s': max(case_times), 'sum_case_s': sum(case_times),
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'threads': [pool['num_threads'] for pool in pools],
        'address_space_limits': list(resource.getrlimit(resource.RLIMIT_AS)),
    })


def predict(replay=False):
    verify_sources()
    require(not (OUT / 'evaluation.json').exists(), 'Scoring already started')
    target = OUT / ('predictions_replay.json' if replay else 'predictions.json')
    require(not target.exists(), 'Never overwrite predictions')
    env = dict(os.environ)
    env.update({'PYTHONPATH': f'{ROOT / "dualstar_assoc"}:{ROOT / "scripts"}',
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})
    reg = load(REG)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), 'worker',
                    '--output', str(target)], cwd=ROOT, env=env, check=True,
                   timeout=reg['resource_limits']['worker_timeout_s'])
    verify_sources()
    prediction = load(target); generation = load(OUT / 'generation.json')
    resources = load(target.with_suffix('.resources.json'))
    require(resources['max_case_s'] <= reg['resource_limits']['case_budget_s']
            and resources['peak_rss_bytes'] < reg['resource_limits']['address_space_bytes'],
            'Resource gate failed')
    require(prediction['registration_sha256'] == digest(REG)
            and prediction['public_sha256'] == generation['public_sha256']
            and prediction['arms'] == list(ARMS)
            and prediction['effective_covariance_scale'] == EFFECTIVE_SCALE,
            'Prediction binding or candidate differs')
    if replay:
        require(target.read_bytes() == (OUT / 'predictions.json').read_bytes(),
                'Prediction replay differs byte for byte')
        save(OUT / 'prediction_replay.json',
             {'equal': True, 'predictions_sha256': digest(target)})
    else:
        save(OUT / 'prediction_lock.json', {
            'registration_sha256': digest(REG),
            'generation_sha256': digest(OUT / 'generation.json'),
            'public_sha256': digest(OUT / 'public/sequences.json'),
            'predictions_sha256': digest(target),
            'resources_sha256': digest(target.with_suffix('.resources.json')),
            'labels_opened': False,
        })
    return {'replay': replay, 'predictions_sha256': digest(target), **resources}


def score():
    return screen.score()


def main():
    bind_screen()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'generate', 'predict',
                                          'replay', 'score', 'worker'))
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.stage == 'register': result = register_guard()
    elif args.stage == 'generate': result = generate()
    elif args.stage == 'predict': result = predict(False)
    elif args.stage == 'replay': result = predict(True)
    elif args.stage == 'score': result = score()
    else:
        require(args.output is not None, 'Worker output path is required')
        worker(Path(args.output)); result = {'worker_output': args.output}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
