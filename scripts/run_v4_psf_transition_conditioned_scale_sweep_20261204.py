"""Prospective scale sensitivity study for transition-conditioned covariance."""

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

from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
import v4_psf_transition_conditioned_scale_fixtures_20261204 as fixtures
from v4_psf_transition_conditioned_scale_20261204 import augment, configuration
from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_sweep_synthetic_v1'
PRIOR = ROOT / 'runs/20261204_v4_psf_transition_conditioned_synthetic_v1'
PUBLIC_REVIEW = ROOT / 'runs/20261204_v4_psf_public_transition_counterfactual_v4'
REG = OUT / 'registration.json'
SCALE_ARMS = {
    'transition_scale_025': 0.25,
    'transition_scale_050': 0.50,
    'transition_scale_100': 1.00,
}
ARMS = ('baseline', 'refined', *SCALE_ARMS)
TRANSITION_GROUPS = (
    'supported_to_fallback',
    'fallback_to_supported',
    'supported_fallback_supported',
    'alternating_support',
    'irregular_timestamps',
)
SOURCES = (
    'scripts/v4_psf_transition_conditioned_scale_20261204.py',
    'scripts/v4_psf_transition_conditioned_scale_fixtures_20261204.py',
    'scripts/run_v4_psf_transition_conditioned_scale_sweep_20261204.py',
    'scripts/v4_psf_temporal_fixtures_20261203.py',
    'scripts/v4_psf_temporal_metrics_20261203.py',
    'scripts/v4_psf_temporal_guard_20261203.py',
    'reports/verify_v4_psf_transition_conditioned_scale_sweep_20261204.py',
    'reports/verify_v4_psf_temporal_guard_study_20261203.py',
    'dualstar_assoc/tests/test_psf_transition_conditioned_scale_20261204.py',
    'dualstar_assoc/tests/test_psf_transition_conditioned_scale_sweep_20261204.py',
    'dualstar_assoc/tests/test_psf_temporal_metrics_20261203.py',
    'dualstar_assoc/tests/test_psf_temporal_guard_20261203.py',
)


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
    previous = load(PRIOR / 'registration.json')
    prior_review = load(PRIOR / 'independent_review.json')
    public_review = load(PUBLIC_REVIEW / 'independent_review.json')
    require(prior_review['all_checks_passed']
            and prior_review['numerical_gate_passed'],
            'The preceding synthetic study must have passed independent review')
    require(public_review['all_checks_passed']
            and public_review['registration_sha256']
            == digest(PUBLIC_REVIEW / 'registration.json'),
            'The public structural review must be complete')
    pins = {
        str((PRIOR / name).relative_to(ROOT)): digest(PRIOR / name)
        for name in ('registration.json', 'evaluation.json', 'independent_review.json',
                     'evaluation_lock.json', 'prediction_lock.json')
    }
    pins.update({
        str((PUBLIC_REVIEW / name).relative_to(ROOT)): digest(PUBLIC_REVIEW / name)
        for name in ('registration.json', 'initial_lock.json', 'replay_lock.json',
                     'independent_review.json')
    })
    for relative, expected in previous['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Predecessor frozen source changed: {relative}')
        pins[relative] = expected
    for relative in SOURCES:
        pins[relative] = digest(ROOT / relative)
    for relative, expected in pins.items():
        require(digest(ROOT / relative) == expected,
                f'Frozen input changed: {relative}')
    return dict(sorted(pins.items()))


def register():
    require(not OUT.exists(), 'Do not overwrite a registered study')
    plan = fixtures.plan()
    temporal = __import__('v4_psf_temporal_fixtures_20261203')
    disagreement = __import__('v4_psf_mode_disagreement_fixtures_20261203')
    previous_scale_one = __import__('v4_psf_transition_conditioned_fixtures_20261204')
    prior_seeds = {case['seed'] for case in temporal.plan()}
    prior_seeds |= {case['seed'] for case in disagreement.plan()}
    prior_seeds |= {case['seed'] for case in previous_scale_one.plan()}
    require(len(plan) == 128
            and len({case['id'] for case in plan}) == 128
            and len({case['seed'] for case in plan}) == 128
            and not prior_seeds & {case['seed'] for case in plan},
            'Incomplete or overlapping sample namespace')
    groups = set(fixtures.mechanism.GROUPS)
    require(set(TRANSITION_GROUPS) <= groups,
            'A predeclared transition group is missing from the fixture')
    save(REG, {
        'kind': 'prospective_transition_conditioned_disagreement_covariance_scale_sweep_v1',
        'scope': 'abstract_timestamped_2d_tracking_uncertainty; not project_accuracy',
        'source_sha256': source_pins(),
        'fixture_configuration': fixtures.configuration(),
        'uncertainty_rule': configuration(),
        'arms': list(ARMS),
        'scale_by_arm': SCALE_ARMS,
        'cases': 128,
        'plan_sha256': sha256(encode(plan)).hexdigest(),
        'transition_groups_for_primary_comparison': list(TRANSITION_GROUPS),
        'prediction_boundary': 'public_two_stream_coordinates_and_covariances_only; labels_open_after_replay_lock',
        'metrics': {
            'point_match_radius_px': 0.35,
            'point_metrics_include_all_untracked_points': True,
            'identity_metrics_use_each_streams_actual_origins': True,
            'association_pair_metrics_are_separate_from_point_geometry': True,
            'each_scale_compared_independently_with_refined_arm': True,
        },
        'per_scale_diagnostic_gates': {
            'point_tp_fp_fn_exactly_unchanged_vs_refined': True,
            'strict_pure_complete_identity_gain_on_transition_groups': True,
            'no_per_case_pure_complete_loss': True,
            'no_per_case_association_fp_increase': True,
            'no_per_case_association_fn_increase': True,
            'no_per_case_impure_track_increase': True,
            'exact_replay_and_independent_recount': True,
        },
        'resource_limits': {
            'threads': 1,
            'address_space_bytes': 2**31,
            'worker_timeout_s': 180.0,
            'case_budget_s': 20.0,
        },
        'limitations': [
            'Both measurement estimates are dependent; the scaled delta outer product is not calibrated coverage.',
            'Only marginal 2x2 uncertainty is changed; full cross-target covariance is not modeled.',
            'Support status is imposed synthetically and does not estimate its project frequency.',
            'This cohort is a sensitivity screen; a promising scale needs a separately registered confirmation cohort.',
        ],
        'post_gate': 'report every scale; if a scale passes its predeclared gates, nominate it only for an independent synthetic confirmation; do not change production parameters from this cohort',
        'selection': 'no post-score tuning, scale selection claim, or replacement sampling in this cohort',
        'project_truth_used': False,
        'project_images_used': 0,
        'association_solver_runs': 0,
    })
    return {'registration_sha256': digest(REG), 'cases': len(plan),
            'arms': list(ARMS)}


def verify_sources():
    reg = load(REG)
    for name, expected in reg['source_sha256'].items():
        require(digest(ROOT / name) == expected,
                f'Frozen source/evidence changed: {name}')
    require(fixtures.configuration() == reg['fixture_configuration']
            and configuration() == reg['uncertainty_rule'],
            'Frozen fixture or uncertainty rule changed')
    require(reg['arms'] == list(ARMS)
            and reg['scale_by_arm'] == SCALE_ARMS,
            'Registered scale arms changed')
    return reg


def generate():
    reg = verify_sources()
    plan = fixtures.plan()
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256'],
            'Sample plan changed')
    public, labels, fingerprints = [], {}, set()
    for case in plan:
        observation, truth = fixtures.render(case)
        fingerprint = sha256(encode({key: value for key, value in observation.items()
                                     if key not in ('id', 'group')})).hexdigest()
        require(fingerprint not in fingerprints,
                'Duplicate sequence; this cohort does not replace samples')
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
            'Prediction worker cannot read labels or private geometry')
    require(not path.is_relative_to(ROOT / 'data'),
            'Prediction worker cannot read project images')


def _validate_measurements(frames, camera, inverse):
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
            'Generation lock differs')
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
            checked += _validate_measurements(frames, camera, inverse)
            predictions[source] = {
                'source': source,
                'tracking': tracker.track_camera(frames, 5.0, cfg),
            }
        for arm, scale in SCALE_ARMS.items():
            augmented, receipts = augment(
                case['baseline_frames'], case['refined_frames'],
                case['measurement_sources'], inverse, scale=scale)
            checked += _validate_measurements(augmented, camera, inverse)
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
        'kind': 'transition_conditioned_scale_sweep_predictions_v1',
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
    require(not (OUT / 'evaluation.json').exists(),
            'Scoring already started')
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
            'Prediction binding or arm list differs')
    if replay:
        require(target.read_bytes() == (OUT / 'predictions.json').read_bytes(),
                'Replay predictions differ byte for byte')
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
    return {'replay': replay,
            'predictions_sha256': digest(target),
            **resources}


def locked_inputs():
    reg = verify_sources()
    generation = load(OUT / 'generation.json')
    lock = load(OUT / 'prediction_lock.json')
    require(lock['registration_sha256'] == digest(REG)
            == generation['registration_sha256'],
            'Registration binding differs')
    require(lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == digest(OUT / 'public/sequences.json')
            == generation['public_sha256']
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'),
            'Prediction lock differs')
    replay = load(OUT / 'prediction_replay.json')
    require(replay['equal']
            and replay['predictions_sha256'] == lock['predictions_sha256']
            and digest(OUT / 'predictions_replay.json') == lock['predictions_sha256'],
            'Independent prediction replay is missing or differs')
    require(digest(OUT / 'labels/sequences.json') == generation['labels_sha256'],
            'Artificial labels changed')
    return (reg, load(OUT / 'public/sequences.json')['cases'],
            load(OUT / 'predictions.json')['cases'],
            load(OUT / 'labels/sequences.json')['cases'])


def totals(rows, arm):
    result = {}
    for key in ('point_counts', 'association_counts'):
        counts = {name: sum(row[arm][key][name] for row in rows)
                  for name in ('TP', 'FP', 'FN')}
        counts['precision'] = (counts['TP'] / (counts['TP'] + counts['FP'])
                               if counts['TP'] + counts['FP'] else None)
        counts['recall'] = (counts['TP'] / (counts['TP'] + counts['FN'])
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


def _per_scale_diagnostics(rows, transition_rows, arm):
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


def score():
    from v4_psf_temporal_metrics_20261203 import score_case

    reg, public, predictions, labels = locked_inputs()
    labels = {entry['id']: entry for entry in labels}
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
    transition_summary = {
        arm: totals(transition_rows, arm) for arm in ARMS
    }
    scale_results = {
        arm: _per_scale_diagnostics(rows, transition_rows, arm)
        for arm in SCALE_ARMS
    }
    result = {
        'kind': 'transition_conditioned_covariance_scale_sweep_evaluation_v1',
        'registration_sha256': digest(REG),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'cases': len(rows),
        'arms': list(ARMS),
        'scale_by_arm': SCALE_ARMS,
        'totals': aggregate,
        'transition_groups': list(TRANSITION_GROUPS),
        'transition_group_totals': transition_summary,
        'scale_results': scale_results,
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
    })
    return {key: value for key, value in result.items()
            if key not in ('rows', 'totals', 'transition_group_totals')}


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
