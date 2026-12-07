"""Fresh screen of transition covariance used only inside the tracker."""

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
import v4_psf_internal_filter_covariance_fixtures_20261204 as fixtures
from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker
from v4_psf_temporal_metrics_20261203 import score_case
from v4_psf_transition_conditioned_low_scale_20261204 import augment


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_persistent_fallback_gate_synthetic_v1'
REG = OUT / 'registration.json'
EFFECTIVE_SCALE = 0.10
GATE_ARM = 'filter_only_scale_010'
ARMS = ('baseline', 'refined', GATE_ARM)
TRANSITION_GROUPS = (
    'supported_to_fallback', 'fallback_to_supported',
    'supported_fallback_supported', 'alternating_support',
    'irregular_timestamps',
)
CALIBRATION = {
    'population': 'known-origin detections with nonzero baseline-refined displacement in supported transition-adjacent frames',
    'mahalanobis2_68_27_threshold': 2.29574892890,
    'mahalanobis2_95_threshold': 5.99146454711,
    'reported_measurement_covariance_changed': False,
    'calibration_rule': 'recompute marginal localization score from the unchanged public refined observations; report separately from the tracker-internal effective covariance',
}
SOURCES = (
    'scripts/v4_psf_internal_filter_covariance_fixtures_20261204.py',
    'scripts/run_v4_psf_internal_covariance_screen_20261204.py',
    'scripts/v4_psf_transition_conditioned_low_scale_20261204.py',
    'scripts/v4_psf_transition_conditioned_scale_20261204.py',
    'scripts/v4_psf_transition_conditioned_scale_confirmation_fixtures_20261204.py',
    'scripts/v4_psf_temporal_fixtures_20261203.py',
    'scripts/v4_psf_temporal_metrics_20261203.py',
    'scripts/v4_psf_temporal_guard_20261203.py',
    'scripts/v4_motion_covariance_probe_20261203.py',
    'dualstar_assoc/dualstar/f0_tracking.py',
    'dualstar_assoc/dualstar/f0.py',
    'dualstar_assoc/dualstar/geometry/essential.py',
    'dualstar_assoc/dualstar/io/v4_reader.py',
    'dualstar_assoc/dualstar/io/v4_tracklets.py',
    'reports/verify_v4_psf_temporal_guard_study_20261203.py',
    'reports/verify_v4_psf_transition_conditioned_scale_sweep_20261204.py',
    'reports/verify_v4_psf_internal_covariance_screen_20261204.py',
)
PARENT_ARTIFACTS = (
    'registration.json', 'generation.json', 'prediction_lock.json',
    'evaluation.json', 'evaluation_lock.json', 'independent_review.json',
    'gate_miss_attribution.json', 'main_final_review.json',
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
    parent_reg = load(PARENT / 'registration.json')
    parent_review = load(PARENT / 'main_final_review.json')
    parent_independent = load(PARENT / 'independent_review.json')
    require(parent_independent['all_checks_passed'] is True
            and parent_review['independent_checks_passed'] is True
            and parent_review['next_study']['candidate']
            == 'Keep reported measurement covariance fixed but test a transition-conditioned effective covariance used only inside the Kalman association/update filter, starting from the previously screened scale 0.10.',
            'The parent review does not authorize this prospective diagnostic')
    pins = {}
    for name in PARENT_ARTIFACTS:
        path = PARENT / name
        require(path.is_file(), f'Missing parent evidence: {name}')
        pins[str(path.relative_to(ROOT))] = digest(path)
    for relative, expected in parent_reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Parent frozen source changed: {relative}')
        pins[relative] = expected
    for relative in SOURCES:
        actual = digest(ROOT / relative)
        if relative in pins:
            require(pins[relative] == actual,
                    f'Inherited frozen source changed: {relative}')
        pins[relative] = actual
    return dict(sorted(pins.items()))


def register():
    require(not OUT.exists(), 'Do not overwrite a registered internal-covariance study')
    plan = fixtures.plan()
    old_modules = (
        __import__('v4_psf_temporal_fixtures_20261203'),
        __import__('v4_psf_transition_conditioned_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_scale_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_scale_confirmation_fixtures_20261204'),
        __import__('v4_psf_transition_conditioned_low_scale_fixtures_20261204'),
        __import__('v4_psf_transition_gate_fixtures_20261204'),
        __import__('v4_psf_persistent_fallback_gate_fixtures_20261204'),
    )
    old_seeds = {case['seed'] for module in old_modules for case in module.plan()}
    require(len(plan) == 128
            and len({case['id'] for case in plan}) == 128
            and len({case['seed'] for case in plan}) == 128
            and not old_seeds & {case['seed'] for case in plan},
            'Internal-covariance cohort is incomplete or overlaps prior synthetic cohorts')
    base_config = private_tracker(TRACKER_ARMS[1]).TrackingConfig()
    require(base_config.innovation_gate_d2 == 9.21,
            'Frozen tracker configuration differs')
    save(REG, {
        'kind': 'prospective_tracker_internal_transition_covariance_screen_v1',
        'scope': 'abstract_timestamped_2d_tracking; public observation coordinates and reported measurement covariance frozen; not_project_accuracy',
        'parent_registration_sha256': digest(PARENT / 'registration.json'),
        'parent_main_review_sha256': digest(PARENT / 'main_final_review.json'),
        'parent_artifact_sha256': {
            name: digest(PARENT / name) for name in PARENT_ARTIFACTS},
        'source_sha256': source_pins(),
        'fixture_configuration': fixtures.configuration(),
        'arms': list(ARMS),
        'candidate': {
            'arm': GATE_ARM,
            'tracker_config': base_config.__dict__,
            'effective_covariance_scale': EFFECTIVE_SCALE,
            'effective_covariance_use': 'tracker input only; refine coordinates unchanged; covariance_px2 and covariance_tangent_rad2 of the public observation stream unchanged',
            'addition': 'scale * outer(refined_xy - baseline_xy, refined_xy - baseline_xy) on supported transition-adjacent frames',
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
        'calibration_rule': CALIBRATION,
        'resource_limits': {
            'threads': 1,
            'address_space_bytes': 2**31,
            'worker_timeout_s': 180.0,
            'case_budget_s': 20.0,
        },
        'limitations': [
            'Observations and labels are generated by an abstract synthetic mechanism.',
            'The marginal Gaussian score does not model temporal or cross-target dependence.',
            'The tracker-internal covariance addition is a filter weighting screen, not a calibrated posterior covariance claim.',
            'Passing this cohort does not update project metrics or production settings.',
        ],
        'stop': 'no post-score tuning, replacement samples, or production parameter changes',
        'project_truth_used': False,
        'project_images_used': 0,
        'association_solver_runs': 0,
    })
    return {'registration_sha256': digest(REG), 'cases': len(plan),
            'candidate': {'effective_covariance_scale': EFFECTIVE_SCALE,
                          'tracker_config': base_config.__dict__}}


def verify_sources():
    reg = load(REG)
    for relative, expected in reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen study source or parent evidence changed: {relative}')
    require(fixtures.configuration() == reg['fixture_configuration']
            and reg['arms'] == list(ARMS)
            and reg['candidate']['arm'] == GATE_ARM
            and reg['candidate']['effective_covariance_scale'] == EFFECTIVE_SCALE
            and reg['calibration_rule'] == CALIBRATION,
            'Registered fixture or candidate differs')
    for name, expected in reg['parent_artifact_sha256'].items():
        require(digest(PARENT / name) == expected,
                f'Parent evidence changed: {name}')
    return reg


def generate():
    reg = verify_sources()
    plan = fixtures.plan()
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256'],
            'Gate-screen sample plan changed')
    public, labels, fingerprints = [], {}, set()
    for case in plan:
        observation, truth = fixtures.render(case)
        fingerprint = sha256(encode({key: value for key, value in observation.items()
                                     if key not in ('id', 'group')})).hexdigest()
        require(fingerprint not in fingerprints, 'Duplicate public sequence')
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
    base_cfg = tracker.TrackingConfig()
    require(base_cfg.innovation_gate_d2 == 9.21
            and reg['candidate']['tracker_config'] == base_cfg.__dict__
            and reg['candidate']['effective_covariance_scale'] == EFFECTIVE_SCALE,
            'Runtime tracker configuration differs from registration')
    camera = PublicCamera(fixtures.mechanism.K, 128, 128, 0.02)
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
            checked += validate_measurements(frames, camera, inverse)
            predictions[source] = {
                'source': source,
                'tracking': tracker.track_camera(frames, 5.0, base_cfg),
            }
        refined = case['refined_frames']
        original_refined_hash = sha256(encode(refined)).hexdigest()
        effective_frames, receipts = augment(
            case['baseline_frames'], refined, case['measurement_sources'],
            inverse, scale=EFFECTIVE_SCALE)
        require(sha256(encode(refined)).hexdigest() == original_refined_hash,
                'Tracker-internal covariance preparation mutated public measurements')
        checked += validate_measurements(effective_frames, camera, inverse)
        predictions[GATE_ARM] = {
            'source': 'refined',
            'tracking': tracker.track_camera(effective_frames, 5.0, base_cfg),
            'effective_filter_frames': effective_frames,
            'covariance_intervention': receipts,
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
    prediction = {
        'kind': 'internal_covariance_screen_predictions_v1',
        'registration_sha256': digest(REG),
        'public_sha256': digest(public_path),
        'arms': list(ARMS),
        'effective_covariance_scale': EFFECTIVE_SCALE,
        'cases': dict(results),
        'observation_stream_sha256_by_case': stream_hashes,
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
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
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
            and prediction['effective_covariance_scale'] == EFFECTIVE_SCALE,
            'Prediction binding or candidate differs')
    if replay:
        require(target.read_bytes() == (OUT / 'predictions.json').read_bytes(),
                'Prediction replay differs byte for byte')
        save(OUT / 'prediction_replay.json', {
            'equal': True, 'predictions_sha256': digest(target)})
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
        counts['precision'] = counts['TP'] / (counts['TP'] + counts['FP']) \
            if counts['TP'] + counts['FP'] else None
        counts['recall'] = counts['TP'] / (counts['TP'] + counts['FN']) \
            if counts['TP'] + counts['FN'] else None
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


def calibration_stats(public, labels):
    values = []
    for case in public:
        label = labels[case['id']]
        truth = {
            frame['frame']: {point['identity']: point['xy']
                             for point in frame['points']}
            for frame in label['truth_frames']}
        origins = label['origins']['refined']
        support = [row['pair_fit_supported'] for row in case['measurement_sources']]
        mask = [support[i] and (
            (i > 0 and support[i - 1] != support[i])
            or (i + 1 < len(support) and support[i + 1] != support[i]))
            for i in range(len(support))]
        for baseline, refined, origin_row, apply in zip(
                case['baseline_frames'], case['refined_frames'], origins, mask, strict=True):
            if not apply:
                continue
            for slot, identity in enumerate(origin_row):
                if identity is None:
                    continue
                old = baseline['peaks'][slot].get('location')
                loc = refined['peaks'][slot].get('location')
                if not isinstance(old, dict) or not isinstance(loc, dict):
                    continue
                shift = math.hypot(float(old['u']) - float(loc['u']),
                                   float(old['v']) - float(loc['v']))
                if shift <= 1e-12:
                    continue
                xy = truth[refined['frame']][identity]
                dx, dy = float(loc['u']) - float(xy[0]), float(loc['v']) - float(xy[1])
                cov = loc['covariance_px2']
                a, b, d = float(cov[0][0]), float(cov[0][1]), float(cov[1][1])
                det = a * d - b * b
                require(a > 0 and d > 0 and det > 0,
                        'Refined localization covariance is not positive definite')
                q = (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det
                nll = math.log(2 * math.pi) + 0.5 * math.log(det) + 0.5 * q
                values.append((q, nll))
    require(values, 'Transition calibration population is empty')
    return {
        'measurements': len(values),
        'mean_mahalanobis2': sum(q for q, _ in values) / len(values),
        'mean_gaussian_nll': sum(nll for _, nll in values) / len(values),
        'coverage_68_27': sum(q <= 2.29574892890 for q, _ in values) / len(values),
        'coverage_95': sum(q <= 5.99146454711 for q, _ in values) / len(values),
    }


def event_counts(public_by_id, predictions, rows, arm):
    result = {}
    row_groups = {row['id']: row['group'] for row in rows}
    for group in sorted({row['group'] for row in rows}):
        counts = Counter()
        for sid, case in public_by_id.items():
            if row_groups[sid] != group:
                continue
            for event in predictions[sid][arm]['tracking']['events']:
                key = event['kind']
                if key == 'break':
                    key += ':' + str(event.get('reason'))
                counts[key] += 1
        result[group] = dict(sorted(counts.items()))
    return result


def score():
    reg, public, predictions, labels = locked_inputs()
    rows = []
    for case in public:
        row = {'id': case['id'], 'group': case['group']}
        for arm in ARMS:
            row[arm] = score_case(case, labels[case['id']], predictions[case['id']][arm])
        rows.append(row)
    aggregate = {arm: totals(rows, arm) for arm in ARMS}
    transition_rows = [row for row in rows if row['group'] in TRANSITION_GROUPS]
    transition_aggregate = {arm: totals(transition_rows, arm) for arm in ARMS}
    pure_losses = [
        {'id': row['id'], 'lost': sorted(
            set(row['refined']['pure_complete_identity_ids'])
            - set(row[GATE_ARM]['pure_complete_identity_ids']))}
        for row in rows
        if set(row['refined']['pure_complete_identity_ids'])
        - set(row[GATE_ARM]['pure_complete_identity_ids'])]
    fp_increases = [
        {'id': row['id'], 'increase': row[GATE_ARM]['association_counts']['FP']
         - row['refined']['association_counts']['FP']}
        for row in rows
        if row[GATE_ARM]['association_counts']['FP']
        > row['refined']['association_counts']['FP']]
    fn_increases = [
        {'id': row['id'], 'increase': row[GATE_ARM]['association_counts']['FN']
         - row['refined']['association_counts']['FN']}
        for row in rows
        if row[GATE_ARM]['association_counts']['FN']
        > row['refined']['association_counts']['FN']]
    impure_increases = [
        {'id': row['id'], 'increase': row[GATE_ARM]['impure_eligible_tracks']
         - row['refined']['impure_eligible_tracks']}
        for row in rows
        if row[GATE_ARM]['impure_eligible_tracks']
        > row['refined']['impure_eligible_tracks']]
    gates = {
        'point_metrics_exactly_unchanged': (
            aggregate[GATE_ARM]['point_counts'] == aggregate['refined']['point_counts']),
        'strict_identity_gain_on_transition_groups': (
            transition_aggregate[GATE_ARM]['pure_complete_identities']
            > transition_aggregate['refined']['pure_complete_identities']),
        'no_per_case_pure_complete_losses': not pure_losses,
        'no_per_case_association_fp_increase': not fp_increases,
        'no_per_case_association_fn_increase': not fn_increases,
        'no_per_case_impure_track_increase': not impure_increases,
        'byte_identical_prediction_replay': True,
    }
    calibration = calibration_stats(public, labels)
    public_by_id = {case['id']: case for case in public}
    evaluation = {
        'kind': 'internal_covariance_screen_evaluation_v1',
        'registration_sha256': digest(REG),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'labels_sha256': digest(OUT / 'labels/sequences.json'),
        'arms': list(ARMS),
        'effective_covariance_scale': EFFECTIVE_SCALE,
        'rows': rows,
        'totals': aggregate,
        'transition_groups': list(TRANSITION_GROUPS),
        'transition_group_totals': transition_aggregate,
        'tracking_result': {
            'gates': gates,
            'all_gates_passed': all(gates.values()),
            'per_case_pure_complete_losses': pure_losses,
            'per_case_association_fp_increases': fp_increases,
            'per_case_association_fn_increases': fn_increases,
            'per_case_impure_track_increases': impure_increases,
        },
        'event_counts_by_group': {
            arm: event_counts(public_by_id, predictions, rows, arm) for arm in ARMS},
        'marginal_measurement_calibration': {
            'refined': calibration,
            GATE_ARM: calibration,
            'identical_by_construction': True,
        },
        'observation_stream_sha256_by_case': load(OUT / 'predictions.json')
        ['observation_stream_sha256_by_case'],
        'project_metrics_updated': False,
        'association_solver_runs': 0,
    }
    save(OUT / 'evaluation.json', evaluation)
    save(OUT / 'evaluation_lock.json', {
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
        'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
        'labels_sha256': digest(OUT / 'labels/sequences.json'),
        'registration_sha256': digest(REG),
    })
    return {'evaluation_sha256': digest(OUT / 'evaluation.json'),
            'tracking_gates': gates,
            'transition_group_totals': transition_aggregate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'generate', 'predict',
                                          'replay', 'score', 'worker'))
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.stage == 'register':
        result = register()
    elif args.stage == 'generate':
        result = generate()
    elif args.stage == 'predict':
        result = predict(False)
    elif args.stage == 'replay':
        result = predict(True)
    elif args.stage == 'score':
        result = score()
    else:
        require(args.output is not None, 'Worker output path is required')
        worker(Path(args.output))
        result = {'worker_output': args.output}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
