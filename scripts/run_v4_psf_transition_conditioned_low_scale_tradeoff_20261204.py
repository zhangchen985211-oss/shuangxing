"""Fresh calibration-aware screen of smaller transition covariance scales."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
import v4_psf_transition_conditioned_low_scale_fixtures_20261204 as fixtures
from v4_psf_transition_conditioned_low_scale_20261204 import (
    SCALES, augment, configuration,
)
from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_low_scale_tradeoff_synthetic_v1'
SCREEN = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_confirmation_synthetic_v1'
REG = OUT / 'registration.json'
SCALE_ARMS = {
    'transition_scale_005': 0.05,
    'transition_scale_010': 0.10,
    'transition_scale_020': 0.20,
    'transition_scale_025': 0.25,
}
ARMS = ('baseline', 'refined', *SCALE_ARMS)
TRANSITION_GROUPS = (
    'supported_to_fallback',
    'fallback_to_supported',
    'supported_fallback_supported',
    'alternating_support',
    'irregular_timestamps',
)
CALIBRATION = {
    'population': 'known-origin detections with nonzero baseline-refined displacement in supported transition-adjacent frames',
    'mahalanobis2_68_27_threshold': 2.29574892890,
    'mahalanobis2_95_threshold': 5.99146454711,
    'coverage_68_27_absolute_tolerance': 0.06,
    'coverage_95_absolute_tolerance': 0.03,
    'mean_gaussian_nll_delta_vs_refined_max': 0.10,
    'nll_units': 'nats_per_2d_measurement; lower_is_better',
    'clustered_uncertainty_intervals': False,
    'selection': 'smallest scale that passes all tracking and calibration gates; candidate requires a later fresh confirmation',
}
SOURCES = (
    'scripts/v4_psf_transition_conditioned_low_scale_20261204.py',
    'scripts/v4_psf_transition_conditioned_low_scale_fixtures_20261204.py',
    'scripts/run_v4_psf_transition_conditioned_low_scale_tradeoff_20261204.py',
    'scripts/v4_psf_transition_conditioned_scale_20261204.py',
    'scripts/v4_psf_temporal_fixtures_20261203.py',
    'scripts/v4_psf_temporal_metrics_20261203.py',
    'scripts/v4_psf_temporal_guard_20261203.py',
    'scripts/run_v4_psf_transition_conditioned_scale_confirmation_20261204.py',
    'scripts/run_v4_psf_transition_conditioned_scale_sweep_20261204.py',
    'reports/verify_v4_psf_transition_conditioned_low_scale_tradeoff_20261204.py',
    'reports/verify_v4_psf_transition_conditioned_scale_confirmation_20261204.py',
    'reports/verify_v4_psf_transition_conditioned_scale_sweep_20261204.py',
    'reports/verify_v4_psf_temporal_guard_study_20261203.py',
    'dualstar_assoc/tests/test_psf_transition_conditioned_low_scale_20261204.py',
    'dualstar_assoc/tests/test_psf_transition_conditioned_scale_confirmation_20261204.py',
    'dualstar_assoc/tests/test_psf_transition_conditioned_scale_20261204.py',
    'dualstar_assoc/tests/test_psf_transition_conditioned_scale_sweep_20261204.py',
    'dualstar_assoc/tests/test_psf_temporal_metrics_20261203.py',
    'dualstar_assoc/tests/test_psf_temporal_guard_20261203.py',
)
SCREEN_ARTIFACTS = (
    'registration.json', 'generation.json', 'prediction_lock.json',
    'prediction_replay.json', 'evaluation.json', 'evaluation_lock.json',
    'independent_review.json', 'main_final_review.json',
    'calibration_exploratory_review.json',
)
CHI2_2D = {
    'coverage_68_27': 2.29574892890,
    'coverage_95': 5.99146454711,
}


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
    parent_reg = load(SCREEN / 'registration.json')
    parent_review = load(SCREEN / 'main_final_review.json')
    calibration_review = load(SCREEN / 'calibration_exploratory_review.json')
    independent = load(SCREEN / 'independent_review.json')
    require(independent['all_checks_passed']
            and all(parent_review['scale_gate_results'].values()),
            'The scale confirmation must pass before a lower-scale study')
    require(parent_review['decision'].startswith('run a fresh lower-scale tradeoff'),
            'Lower-scale study decision differs from reviewed evidence')
    require(calibration_review['confirmation_registration_sha256']
            == digest(SCREEN / 'registration.json')
            and calibration_review['confirmation_evaluation_sha256']
            == digest(SCREEN / 'evaluation.json')
            and calibration_review['sample_count'] > 0,
            'Exploratory calibration evidence is not bound to the confirmation cohort')
    pins = {
        str((SCREEN / name).relative_to(ROOT)): digest(SCREEN / name)
        for name in SCREEN_ARTIFACTS
    }
    for relative, expected in parent_reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Prior registered source changed: {relative}')
        pins[relative] = expected
    for relative in SOURCES:
        actual = digest(ROOT / relative)
        if relative in pins:
            require(pins[relative] == actual,
                    f'Inherited frozen source changed: {relative}')
        pins[relative] = actual
    return dict(sorted(pins.items()))


def register():
    require(not OUT.exists(), 'Do not overwrite a registered tradeoff study')
    plan = fixtures.plan()
    old_modules = (
        __import__('v4_psf_temporal_fixtures_20261203'),
        __import__('v4_psf_mode_disagreement_fixtures_20261203'),
        __import__('v4_psf_transition_conditioned_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_scale_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_scale_confirmation_fixtures_20261204'),
    )
    old_seeds = {case['seed'] for module in old_modules for case in module.plan()}
    require(len(plan) == 128
            and len({case['id'] for case in plan}) == 128
            and len({case['seed'] for case in plan}) == 128
            and not old_seeds & {case['seed'] for case in plan},
            'Low-scale cohort is incomplete or overlaps a prior namespace')
    require(SCALES == list(SCALE_ARMS.values()),
            'Fixture scale list differs from registered arms')
    save(REG, {
        'kind': 'prospective_transition_covariance_low_scale_calibration_tradeoff_v1',
        'scope': 'abstract_timestamped_2d_tracking_and_marginal_calibration; not_project_accuracy',
        'screen_registration_sha256': digest(SCREEN / 'registration.json'),
        'screen_main_review_sha256': digest(SCREEN / 'main_final_review.json'),
        'exploratory_calibration_review_sha256': digest(SCREEN / 'calibration_exploratory_review.json'),
        'source_sha256': source_pins(),
        'fixture_configuration': fixtures.configuration(),
        'uncertainty_rule': configuration(),
        'arms': list(ARMS),
        'scale_by_arm': SCALE_ARMS,
        'cases': 128,
        'plan_sha256': sha256(encode(plan)).hexdigest(),
        'transition_groups_for_primary_comparison': list(TRANSITION_GROUPS),
        'tracking_gate': {
            'point_metrics_exactly_unchanged_vs_refined': True,
            'strict_pure_complete_identity_gain_on_transition_groups': True,
            'no_per_case_pure_complete_loss': True,
            'no_per_case_association_fp_increase': True,
            'no_per_case_association_fn_increase': True,
            'no_per_case_impure_track_increase': True,
            'exact_replay_and_independent_recount': True,
        },
        'calibration_rule': CALIBRATION,
        'candidate_rule': 'smallest tested scale passing every registered tracking and calibration gate; candidate is provisional pending fresh confirmation',
        'resource_limits': {
            'threads': 1,
            'address_space_bytes': 2**31,
            'worker_timeout_s': 180.0,
            'case_budget_s': 20.0,
        },
        'limitations': [
            'Measurements and labels are generated by an abstract synthetic mechanism.',
            'The marginal Gaussian score does not model temporal or cross-target dependence.',
            'Per-measurement calibration gates are screening tolerances, not a calibration theorem.',
            'Passing this cohort does not update project metrics or production settings.',
        ],
        'stop': 'no post-score tuning, replacement samples, or production parameter changes',
        'project_truth_used': False,
        'project_images_used': 0,
        'association_solver_runs': 0,
    })
    return {'registration_sha256': digest(REG), 'cases': len(plan),
            'arms': list(ARMS), 'calibration': CALIBRATION}


def verify_sources():
    reg = load(REG)
    for relative, expected in reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen source or parent evidence changed: {relative}')
    require(fixtures.configuration() == reg['fixture_configuration']
            and configuration() == reg['uncertainty_rule'],
            'Fixture or uncertainty configuration changed')
    require(reg['arms'] == list(ARMS)
            and reg['scale_by_arm'] == SCALE_ARMS
            and reg['calibration_rule'] == CALIBRATION,
            'Registered low-scale arms or calibration rule changed')
    return reg


def generate():
    reg = verify_sources()
    plan = fixtures.plan()
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256'],
            'Low-scale sample plan changed')
    public, labels, fingerprints = [], {}, set()
    for case in plan:
        observation, truth = fixtures.render(case)
        fingerprint = sha256(encode({key: value for key, value in observation.items()
                                     if key not in ('id', 'group')})).hexdigest()
        require(fingerprint not in fingerprints,
                'Duplicate sequence; replacement sampling is prohibited')
        fingerprints.add(fingerprint)
        public.append(observation)
        labels[case['id']] = truth
    save(OUT / 'public/sequences.json', {'cases': public})
    save(OUT / 'labels/sequences.json', {'cases': labels})
    save(OUT / 'generation.json', {
        'registration_sha256': digest(REG),
        'cases': len(public),
        'unique_public_sequences': len(fingerprints),
        'groups': dict(Counter(case['group'] for case in public)),
        'public_sha256': digest(OUT / 'public/sequences.json'),
        'labels_sha256': digest(OUT / 'labels/sequences.json'),
    })
    return {'generated': len(public),
            'public_sha256': digest(OUT / 'public/sequences.json')}


def prediction_read_guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    require(not {'labels', 'scoring', 'private_truth', 'evaluation_only'} & set(path.parts),
            'Prediction worker cannot read labels')
    require(not path.is_relative_to(ROOT / 'data'),
            'Prediction worker cannot read project images')


def validate_measurements(frames, camera, inverse):
    checked = 0
    for frame in frames:
        for peak in frame['peaks']:
            _measurement(peak, camera, inverse)
            checked += 1
    return checked


def worker(target):
    from dualstar.f0_tracking import TrackingConfig

    sys.addaudithook(prediction_read_guard)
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
    cfg = tracker.TrackingConfig(**TrackingConfig().__dict__)
    camera = PublicCamera(fixtures.mechanism.K, 128, 128, 0.02)
    inverse = fixtures.mechanism.INVERSE
    results, case_times = [], []
    checked = 0
    for case in cases:
        start = time.monotonic()
        deadline = start + reg['resource_limits']['case_budget_s']
        predictions = {}
        for source in ('baseline', 'refined'):
            frames = case[f'{source}_frames']
            checked += validate_measurements(frames, camera, inverse)
            predictions[source] = {
                'source': source,
                'tracking': tracker.track_camera(frames, 5.0, cfg),
            }
        for arm, scale in SCALE_ARMS.items():
            augmented, receipts = augment(
                case['baseline_frames'], case['refined_frames'],
                case['measurement_sources'], inverse, scale=scale)
            checked += validate_measurements(augmented, camera, inverse)
            predictions[arm] = {
                'source': 'refined',
                'tracking': tracker.track_camera(augmented, 5.0, cfg),
                'tracking_frames': augmented,
                'covariance_intervention': receipts,
                'scale': scale,
            }
            require(time.monotonic() <= deadline,
                    f'Per-case budget exceeded for {case["id"]}/{arm}')
        case_times.append(time.monotonic() - start)
        results.append((case['id'], predictions))
    prediction = {
        'kind': 'low_scale_tradeoff_predictions_v1',
        'registration_sha256': digest(REG),
        'public_sha256': digest(public_path),
        'arms': list(ARMS),
        'scale_by_arm': SCALE_ARMS,
        'cases': dict(results),
        'strict_measurements_checked': checked,
        'labels_opened': False,
        'project_images_used': False,
        'association_solver_runs': 0,
    }
    save(target, prediction)
    save(Path(target).with_suffix('.resources.json'), {
        'max_case_s': max(case_times),
        'sum_case_s': sum(case_times),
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
    env.update({
        'PYTHONPATH': f'{ROOT / "dualstar_assoc"}:{ROOT / "scripts"}',
        'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
    })
    reg = load(REG)
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), 'worker',
         '--output', str(target)],
        cwd=ROOT, env=env, check=True,
        timeout=reg['resource_limits']['worker_timeout_s'])
    verify_sources()
    prediction = load(target)
    generation = load(OUT / 'generation.json')
    resources = load(target.with_suffix('.resources.json'))
    require(resources['max_case_s'] <= reg['resource_limits']['case_budget_s']
            and resources['peak_rss_bytes'] < reg['resource_limits']['address_space_bytes'],
            'Resource gate failed')
    require(prediction['registration_sha256'] == digest(REG)
            and prediction['public_sha256'] == generation['public_sha256']
            and prediction['arms'] == list(ARMS)
            and prediction['scale_by_arm'] == SCALE_ARMS,
            'Prediction binding or registered arms differ')
    if replay:
        require(target.read_bytes() == (OUT / 'predictions.json').read_bytes(),
                'Prediction replay differs byte for byte')
        save(OUT / 'prediction_replay.json', {
            'equal': True,
            'predictions_sha256': digest(target),
        })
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


def locked_inputs():
    reg = verify_sources()
    generation = load(OUT / 'generation.json')
    lock = load(OUT / 'prediction_lock.json')
    require(lock['registration_sha256'] == digest(REG)
            == generation['registration_sha256']
            and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == digest(OUT / 'public/sequences.json')
            == generation['public_sha256']
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'),
            'Prediction lock differs')
    replay = load(OUT / 'prediction_replay.json')
    require(replay['equal']
            and replay['predictions_sha256'] == lock['predictions_sha256']
            and digest(OUT / 'predictions_replay.json') == lock['predictions_sha256'],
            'Exact prediction replay is missing')
    require(digest(OUT / 'labels/sequences.json') == generation['labels_sha256'],
            'Synthetic labels changed')
    return (reg, load(OUT / 'public/sequences.json')['cases'],
            load(OUT / 'predictions.json')['cases'],
            load(OUT / 'labels/sequences.json')['cases'])


def totals(rows, arm):
    result = {}
    for key in ('point_counts', 'association_counts'):
        counts = {name: sum(row[arm][key][name] for row in rows)
                  for name in ('TP', 'FP', 'FN')}
        counts['precision'] = (
            counts['TP'] / (counts['TP'] + counts['FP'])
            if counts['TP'] + counts['FP'] else None)
        counts['recall'] = (
            counts['TP'] / (counts['TP'] + counts['FN'])
            if counts['TP'] + counts['FN'] else None)
        result[key] = counts
    result.update(
        pure_complete_identities=sum(
            len(row[arm]['pure_complete_identity_ids']) for row in rows),
        eligible_tracks=sum(row[arm]['eligible_tracks'] for row in rows),
        impure_eligible_tracks=sum(
            row[arm]['impure_eligible_tracks'] for row in rows),
        identity_switches_eligible=sum(
            row[arm]['identity_switches_eligible'] for row in rows),
    )
    return result


def tracking_diagnostics(rows, transition_rows, arm):
    pure_losses = [
        {'id': row['id'], 'lost': sorted(
            set(row['refined']['pure_complete_identity_ids'])
            - set(row[arm]['pure_complete_identity_ids']))}
        for row in rows
        if set(row['refined']['pure_complete_identity_ids'])
        - set(row[arm]['pure_complete_identity_ids'])
    ]
    fp_increases = [
        {'id': row['id'], 'increase': row[arm]['association_counts']['FP']
         - row['refined']['association_counts']['FP']}
        for row in rows
        if row[arm]['association_counts']['FP']
        > row['refined']['association_counts']['FP']
    ]
    fn_increases = [
        {'id': row['id'], 'increase': row[arm]['association_counts']['FN']
         - row['refined']['association_counts']['FN']}
        for row in rows
        if row[arm]['association_counts']['FN']
        > row['refined']['association_counts']['FN']
    ]
    impure_increases = [
        {'id': row['id'], 'increase': row[arm]['impure_eligible_tracks']
         - row['refined']['impure_eligible_tracks']}
        for row in rows
        if row[arm]['impure_eligible_tracks']
        > row['refined']['impure_eligible_tracks']
    ]
    gates = {
        'point_metrics_exactly_unchanged': (
            totals(rows, arm)['point_counts'] == totals(rows, 'refined')['point_counts']),
        'strict_identity_gain_on_transition_groups': (
            totals(transition_rows, arm)['pure_complete_identities']
            > totals(transition_rows, 'refined')['pure_complete_identities']),
        'no_per_case_pure_complete_losses': not pure_losses,
        'no_per_case_association_fp_increase': not fp_increases,
        'no_per_case_association_fn_increase': not fn_increases,
        'no_per_case_impure_track_increase': not impure_increases,
        'byte_identical_prediction_replay': True,
    }
    return {
        'gates': gates,
        'numerical_gate_passed': all(gates.values()),
        'per_case_pure_complete_losses': pure_losses,
        'per_case_association_fp_increases': fp_increases,
        'per_case_association_fn_increases': fn_increases,
        'per_case_impure_track_increases': impure_increases,
    }


def calibration_stats(public, labels, predictions, arm, expected_count=None):
    values, per_case = [], Counter()
    for case in public:
        label = labels[case['id']]
        truth = {
            row['frame']: {point['identity']: point['xy'] for point in row['points']}
            for row in label['truth_frames']
        }
        origins = label['origins']['refined']
        supported = [source['pair_fit_supported']
                     for source in case['measurement_sources']]
        transition_mask = [
            supported[index] and (
                (index > 0 and supported[index - 1] != supported[index])
                or (index + 1 < len(supported)
                    and supported[index + 1] != supported[index]))
            for index in range(len(supported))
        ]
        anchor_frames = predictions[case['id']]['transition_scale_025']['tracking_frames']
        for index, (frame, origin_row, apply) in enumerate(zip(
                case['refined_frames'], origins, transition_mask, strict=True)):
            if not apply:
                continue
            if arm == 'refined':
                candidate_frame = frame
            else:
                candidate_frame = predictions[case['id']][arm]['tracking_frames'][index]
            anchor_frame = anchor_frames[index]
            for slot, identity in enumerate(origin_row):
                if identity is None:
                    continue
                refined_location = frame['peaks'][slot].get('location')
                anchor_location = anchor_frame['peaks'][slot].get('location')
                output_location = candidate_frame['peaks'][slot].get('location')
                if not isinstance(refined_location, dict) \
                        or not isinstance(anchor_location, dict) \
                        or not isinstance(output_location, dict):
                    continue
                covariance_before = refined_location['covariance_px2']
                anchor_covariance = anchor_location['covariance_px2']
                if anchor_covariance == covariance_before:
                    continue
                covariance_after = output_location['covariance_px2']
                dx = float(refined_location['u']) - float(truth[frame['frame']][identity][0])
                dy = float(refined_location['v']) - float(truth[frame['frame']][identity][1])
                a = float(covariance_after[0][0])
                b = float(covariance_after[0][1])
                d = float(covariance_after[1][1])
                det = a * d - b * b
                require(det > 0 and a > 0 and d > 0,
                        'Calibration covariance is not positive definite')
                q = (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det
                nll = math.log(2 * math.pi) + 0.5 * math.log(det) + 0.5 * q
                values.append((q, nll))
                per_case[case['id']] += 1
    if expected_count is not None:
        require(len(values) == expected_count,
                f'Calibration population changed for {arm}')
    require(values, 'Calibration population is empty')
    return {
        'measurements': len(values),
        'cases_with_measurements': sum(count > 0 for count in per_case.values()),
        'mean_mahalanobis2': sum(q for q, _ in values) / len(values),
        'mean_gaussian_nll': sum(nll for _, nll in values) / len(values),
        'coverage_68_27': sum(q <= CHI2_2D['coverage_68_27'] for q, _ in values)
        / len(values),
        'coverage_95': sum(q <= CHI2_2D['coverage_95'] for q, _ in values)
        / len(values),
    }


def calibration_gates(stats, refined_stats):
    nll_delta = stats['mean_gaussian_nll'] - refined_stats['mean_gaussian_nll']
    gates = {
        'gaussian_nll_noninferior': (
            nll_delta <= CALIBRATION['mean_gaussian_nll_delta_vs_refined_max']),
        'coverage_68_27_within_tolerance': (
            abs(stats['coverage_68_27'] - 0.6827)
            <= CALIBRATION['coverage_68_27_absolute_tolerance']),
        'coverage_95_within_tolerance': (
            abs(stats['coverage_95'] - 0.95)
            <= CALIBRATION['coverage_95_absolute_tolerance']),
    }
    return {'gates': gates, 'nll_delta_vs_refined': nll_delta,
            'calibration_gate_passed': all(gates.values())}


def score():
    from v4_psf_temporal_metrics_20261203 import score_case

    reg, public, predictions, label_map = locked_inputs()
    labels = {case_id: label for case_id, label in label_map.items()}
    require(set(labels) == {case['id'] for case in public},
            'Labels do not cover the registered cases')
    rows = []
    for case in public:
        case_id = case['id']
        row = {'id': case_id, 'group': case['group']}
        for arm in ARMS:
            row[arm] = score_case(case, labels[case_id], predictions[case_id][arm])
        rows.append(row)
    aggregate = {arm: totals(rows, arm) for arm in ARMS}
    transition_rows = [row for row in rows
                       if row['group'] in TRANSITION_GROUPS]
    transition_summary = {arm: totals(transition_rows, arm) for arm in ARMS}
    tracking = {
        arm: tracking_diagnostics(rows, transition_rows, arm)
        for arm in SCALE_ARMS
    }
    refined_calibration = calibration_stats(
        public, labels, predictions, 'refined')
    calibration = {}
    for arm in SCALE_ARMS:
        scale_stats = calibration_stats(
            public, labels, predictions, arm,
            expected_count=refined_calibration['measurements'])
        calibration[arm] = {
            **scale_stats,
            **calibration_gates(scale_stats, refined_calibration),
        }
    combined = {
        arm: {
            'tracking_gates': tracking[arm]['gates'],
            'tracking_gate_passed': tracking[arm]['numerical_gate_passed'],
            'calibration_gates': calibration[arm]['gates'],
            'calibration_gate_passed': calibration[arm]['calibration_gate_passed'],
            'all_gates_passed': (
                tracking[arm]['numerical_gate_passed']
                and calibration[arm]['calibration_gate_passed']),
        }
        for arm in SCALE_ARMS
    }
    passing = [arm for arm in SCALE_ARMS if combined[arm]['all_gates_passed']]
    provisional = min(passing, key=lambda arm: SCALE_ARMS[arm]) if passing else None
    result = {
        'kind': 'transition_low_scale_tracking_calibration_tradeoff_evaluation_v1',
        'registration_sha256': digest(REG),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'cases': len(rows),
        'arms': list(ARMS),
        'scale_by_arm': SCALE_ARMS,
        'totals': aggregate,
        'transition_groups': list(TRANSITION_GROUPS),
        'transition_group_totals': transition_summary,
        'tracking_results': tracking,
        'calibration_population': {
            **CALIBRATION,
            'refined_reference': refined_calibration,
        },
        'calibration_results': calibration,
        'combined_gate_results': combined,
        'provisional_smallest_passing_scale': provisional,
        'rows': rows,
        'project_metrics_updated': False,
        'association_solver_runs': 0,
    }
    save(OUT / 'evaluation.json', result)
    save(OUT / 'evaluation_lock.json', {
        'registration_sha256': digest(REG),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'labels_sha256': digest(OUT / 'labels/sequences.json'),
        'screen_calibration_review_sha256': digest(
            SCREEN / 'calibration_exploratory_review.json'),
    })
    return {
        'cases': len(rows),
        'transition_group_totals': transition_summary,
        'refined_calibration': refined_calibration,
        'calibration_results': calibration,
        'combined_gate_results': combined,
        'provisional_smallest_passing_scale': provisional,
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(
        'register', 'generate', 'predict', 'replay', 'worker', 'score'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.mode == 'worker':
        if args.output is None:
            parser.error('worker mode requires --output')
        worker(args.output)
        return
    actions = {
        'register': register,
        'generate': generate,
        'predict': predict,
        'replay': lambda: predict(True),
        'score': score,
    }
    print(json.dumps(actions[args.mode](), ensure_ascii=False))


if __name__ == '__main__':
    main()
