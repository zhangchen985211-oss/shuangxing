"""Frozen calibration/validation study on independent artificial PSF images."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import chi2

import v4_joint_psf_fixtures_20261203 as fixtures
from v4_joint_psf_model_20261203 import configuration
from v4_joint_psf_predict_20261203 import ARMS, MODES, encode


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261203_v4_joint_psf_synthetic_mechanism_v1'
REG = OUT / 'registration.json'
ENV = '/home/ps/anaconda3/envs/shuangxing/bin/python'
SOURCES = (
    'scripts/v4_joint_psf_fixtures_20261203.py', 'scripts/v4_joint_psf_model_20261203.py',
    'scripts/v4_joint_psf_predict_20261203.py', 'scripts/run_v4_joint_psf_mechanism_20261203.py',
    'dualstar_assoc/dualstar/f0.py',
    'scripts/v4_cu_f0_doublefit_full_tracking_worker_20261124.py',
    'scripts/v4_cu_f0_doublefit_worker_20261124.py',
    'scripts/v4_cu_f0_doublefit_localization_20261124.py',
    'scripts/probe_v4_cu_f0_psf_toy_20261124.py',
    'dualstar_assoc/tests/test_joint_psf_fixtures_20261203.py',
    'dualstar_assoc/tests/test_joint_psf_model_20261203.py',
    'dualstar_assoc/tests/test_joint_psf_mechanism_scoring_20261203.py',
)
Q90, Q95 = float(chi2.ppf(.9, 4)), float(chi2.ppf(.95, 4))
GATE = {'primary_separations_px': [2.75, 3.5], 'hit_radius_px': .35,
        'minimum_primary_resolved_rate': .75, 'minimum_gain_over_frozen_frontend': .05,
        'maximum_single_false_splits_both_modes': 0, 'maximum_wrong_accepted_stress_cases_both_modes': 0,
        'minimum_primary_covariance_cases': 40, 'minimum_primary_coverage95': .90,
        'minimum_primary_coverage90': .85, 'minimum_shape_coverage95_if_n_ge_10': .80,
        'maximum_learned_variance_scale': 4., 'calibration_minimum_accepted_pairs': 20}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and not path.is_symlink(), f'Unexpected artifact: {path}')
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(value))


def verify_sources():
    registration = load(REG)
    require(all(digest(ROOT / p) == expected for p, expected in registration['source_sha256'].items()),
            'Registered source changed; do not continue this study')
    return registration


def register():
    plans = {split: fixtures.plan(split) for split in ('calibration', 'validation', 'smoke')}
    seeds = [case['seed'] for plan in plans.values() for case in plan]
    require(len(seeds) == len(set(seeds)), 'Fixture streams overlap across splits')
    source_sha = {p: digest(ROOT / p) for p in SOURCES}
    prior = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
    prior_files = ['predictions/predictions_frozen.json', 'scoring/initial_evaluation.json']
    save(REG, {'kind': 'artificial_joint_psf_mechanism_registration_v1',
               'scope': 'artificial_image_mechanism_only_not_project_accuracy_or_recall',
               'source_sha256': source_sha, 'model': configuration(), 'gate': GATE,
               'arms': list(ARMS), 'proposal_modes': list(MODES),
               'plan_sha256': {s: sha256(encode(p)).hexdigest() for s, p in plans.items()},
               'planned_cases': {s: len(p) for s, p in plans.items()},
               'calibration': 'one variance multiplier per arm from natural-mode accepted paired images; '
                              '95th-percentile joint NEES / chi2_4_95; clamp to [1,4]; no point/gate changes',
               'validation': 'freeze calibration and all pixel predictions before reading validation labels',
               'primary': 'natural-mode pair images at preselected separations; all such images remain in denominator',
               'uncertainty': 'one full four-dimensional center error per accepted image; raw and scaled coverage',
               'stress': 'second proposal derived from image without requiring a second local maximum; '
                         'single/triple/unequal-width failures remain separate',
               'smoke_review': 'Independent smoke exposed missing second proposals. Keep all natural images in '
                               'the denominator and compare with the existing frozen two-PSF frontend. '
                               'New joint fits fall back to that frontend after rejection or no seed pair.',
               'prior_artifacts_sha256': {p: digest(prior / p) for p in prior_files},
               'project_truth_access': False, 'release_authorized': False,
               'post_gate': 'only public frontend smoke may be considered; no automatic full validation batch'})
    return {'registration_sha256': digest(REG), 'planned_cases': {s: len(p) for s, p in plans.items()}}


def generate():
    registration = verify_sources()
    manifest = {'registration_sha256': digest(REG), 'splits': {}}
    all_images, all_seeds = set(), set()
    for split, prefix in (('calibration', 'C'), ('validation', 'V')):
        plan = fixtures.plan(split)
        require(sha256(encode(plan)).hexdigest() == registration['plan_sha256'][split], 'Fixture plan differs')
        ids, images, labels = [], [], {}
        for index, case in enumerate(plan, 1):
            image, truth = fixtures.render(case)
            sid = f'{prefix}{index:04d}'
            fingerprint = sha256(image.tobytes()).hexdigest()
            require(fingerprint not in all_images and case['seed'] not in all_seeds, 'Duplicate artificial sample')
            require(not truth['saturated'] and image.shape == (37, 37) and image.dtype == np.uint16,
                    'Unexpected artificial image; no replacement sampling is allowed')
            all_images.add(fingerprint)
            all_seeds.add(case['seed'])
            ids.append(sid)
            images.append(image)
            labels[sid] = truth
        public_file = OUT / f'public/{split}.npz'
        public_file.parent.mkdir(parents=True, exist_ok=True)
        with public_file.open('xb') as stream:
            np.savez_compressed(stream, images=np.stack(images), case_ids=np.asarray(ids))
        truth_file = OUT / f'labels/{split}.json'
        save(truth_file, labels)
        manifest['splits'][split] = {'cases': len(ids), 'roster': ids, 'public_sha256': digest(public_file),
                                     'labels_sha256': digest(truth_file)}
    save(OUT / 'generation.json', manifest)
    return {'generated': {s: row['cases'] for s, row in manifest['splits'].items()},
            'images_unique_across_both_splits': len(all_images)}


def locked_prediction(split):
    verify_sources()
    path = OUT / f'{split}_predictions.json'
    lock = load(OUT / f'{split}_prediction_lock.json')
    generation = load(OUT / 'generation.json')
    public = OUT / f'public/{split}.npz'
    require(lock['registration_sha256'] == digest(REG) and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['predictions_sha256'] == digest(path)
            and lock['public_sha256'] == generation['splits'][split]['public_sha256'] == digest(public),
            'Predictions are not bound to frozen inputs')
    prediction = load(path)
    require([r['case_id'] for r in prediction['rows']] == generation['splits'][split]['roster']
            and prediction['label_files_opened'] is False and prediction['private_truth_opened'] is False
            and prediction['config_sha256'] == lock['config_sha256'] == digest(OUT / f'{split}_config.json'),
            'Prediction roster, label boundary or config differs')
    if split == 'validation':
        check_calibration_lock()
        require(load(OUT / 'validation_config.json')['calibration_sha256'] == digest(OUT / 'calibration.json'),
                'Validation predictions do not bind the frozen calibration')
    return prediction


def check_calibration_lock():
    lock = load(OUT / 'calibration_lock.json')
    require(lock['calibration_sha256'] == digest(OUT / 'calibration.json')
            and lock['registration_sha256'] == digest(REG)
            and lock['calibration_prediction_lock_sha256'] == digest(OUT / 'calibration_prediction_lock.json'),
            'Frozen calibration changed')


def predict(split, replay=False):
    verify_sources()
    generation = load(OUT / 'generation.json')
    require(digest(OUT / f'public/{split}.npz') == generation['splits'][split]['public_sha256'],
            'Public image archive changed')
    scales = {a: 1. for a in ARMS}
    if split == 'validation':
        check_calibration_lock()
        calibration = load(OUT / 'calibration.json')
        require(calibration['calibration_predictions_sha256'] == digest(OUT / 'calibration_predictions.json'),
                'Calibration prediction binding differs')
        scales = {a: calibration['arms'][a]['variance_scale'] for a in ARMS}
    config = {'variance_scales': scales, 'registration_sha256': digest(REG), 'split': split}
    if split == 'validation':
        config['calibration_sha256'] = digest(OUT / 'calibration.json')
    config_path = OUT / f'{split}_config.json'
    if not replay:
        save(config_path, config)
    else:
        require(load(config_path) == config, 'Replay calibration/config differs')
    config_sha = digest(config_path)
    target = OUT / f'{split}_predictions{"_replay" if replay else ""}.json'
    env = dict(os.environ)
    env.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT / 'dualstar_assoc'), str(ROOT / 'scripts')))
    started = time.monotonic()
    subprocess.run([ENV, str(ROOT / 'scripts/v4_joint_psf_predict_20261203.py'),
                    '--public', str(OUT / f'public/{split}.npz'), '--config', str(config_path),
                    '--output', str(target)], cwd=ROOT, env=env, check=True)
    elapsed = time.monotonic() - started
    verify_sources()
    require(digest(config_path) == config_sha and load(target)['config_sha256'] == config_sha,
            'Used worker configuration does not match the locked configuration')
    if replay:
        require(digest(target) == digest(OUT / f'{split}_predictions.json'), 'Independent pixel replay differs')
    else:
        save(OUT / f'{split}_prediction_lock.json', {
            'registration_sha256': digest(REG), 'generation_sha256': digest(OUT / 'generation.json'),
            'public_sha256': generation['splits'][split]['public_sha256'],
            'predictions_sha256': digest(target), 'config_sha256': digest(config_path), 'labels_opened_by_worker': False})
        save(OUT / f'{split}_execution.json', {'elapsed_wall_s': elapsed, 'predictions_sha256': digest(target)})
    return {'split': split, 'replay_equal': replay, 'elapsed_wall_s': round(elapsed, 3), 'sha256': digest(target)}


def score_pair(prediction, points):
    """Use an unordered correspondence only in scoring; retain 4x4 covariance."""
    if not prediction['accepted'] or len(points) != 2:
        return None
    estimate, truth = np.asarray(prediction['points_px']), np.asarray(points)
    order = min(permutations((0, 1)), key=lambda p: (float(np.sum((estimate - truth[list(p)])**2)), p))
    error = estimate - truth[list(order)]
    flat = error.ravel()
    covariance = np.asarray(prediction['joint_center_covariance_px2'])
    require(covariance.shape == (4, 4) and np.linalg.eigvalsh(covariance)[0] > 0, 'Invalid saved joint covariance')
    scaled = np.asarray(prediction.get('calibrated_joint_center_covariance_px2', covariance))
    return {'resolved': bool(np.max(np.linalg.norm(error, axis=1)) <= GATE['hit_radius_px']),
            'max_error_px': float(np.max(np.linalg.norm(error, axis=1))),
            'rms_error_px': float(math.sqrt(np.mean(np.sum(error**2, axis=1)))),
            'error_xy': error.tolist(), 'raw_nees4': float(flat @ np.linalg.solve(covariance, flat)),
            'calibrated_nees4': float(flat @ np.linalg.solve(scaled, flat))}


def read_labels_after_lock(split):
    prediction = locked_prediction(split)
    generation = load(OUT / 'generation.json')
    truth_file = OUT / f'labels/{split}.json'
    require(digest(truth_file) == generation['splits'][split]['labels_sha256'], 'Artificial labels changed')
    labels = load(truth_file)
    require(list(labels.keys()) == sorted(generation['splits'][split]['roster']), 'Label roster differs')
    return prediction, labels


def calibration_document():
    prediction, labels = read_labels_after_lock('calibration')
    arms = {}
    for arm in ARMS:
        errors = []
        for row in prediction['rows']:
            truth = labels[row['case_id']]
            if truth['kind'] != 'pair':
                continue
            scored = score_pair(row['modes']['natural']['arms'][arm], truth['points_px'])
            if scored is not None:
                errors.append(scored['raw_nees4'])
        raw_scale = float(np.quantile(errors, .95, method='higher') / Q95) if errors else None
        scale = float(np.clip(raw_scale, 1., 4.)) if raw_scale is not None else 4.
        arms[arm] = {'cases': len(errors), 'raw_variance_scale': raw_scale, 'variance_scale': scale,
                     'scale_exceeds_cap': raw_scale is None or raw_scale > 4.,
                     'enough_calibration_pairs': len(errors) >= GATE['calibration_minimum_accepted_pairs']}
    report = {'kind': 'frozen_natural_pair_covariance_calibration_v1', 'registration_sha256': digest(REG),
              'calibration_predictions_sha256': digest(OUT / 'calibration_predictions.json'),
              'calibration_labels_sha256': digest(OUT / 'labels/calibration.json'), 'arms': arms}
    return report


def calibrate():
    report = calibration_document()
    save(OUT / 'calibration.json', report)
    save(OUT / 'calibration_lock.json', {'calibration_sha256': digest(OUT / 'calibration.json'),
                                       'registration_sha256': digest(REG),
                                       'calibration_prediction_lock_sha256': digest(OUT / 'calibration_prediction_lock.json')})
    return report


def coverage(rows):
    n = len(rows)
    if not n:
        return {'n': 0, 'raw_coverage95': None, 'coverage95': None, 'coverage90': None,
                'coverage95_wilson95': None, 'median_raw_nees4': None}
    hits = sum(r['calibrated_nees4'] <= Q95 for r in rows)
    rate = hits / n
    z = 1.959963984540054
    center = (rate + z*z / (2*n)) / (1 + z*z/n)
    half = z * math.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {'n': n, 'raw_coverage95': sum(r['raw_nees4'] <= Q95 for r in rows) / n,
            'coverage95': rate, 'coverage90': sum(r['calibrated_nees4'] <= Q90 for r in rows) / n,
            'coverage95_wilson95': [center-half, center+half],
            'median_raw_nees4': float(np.median([r['raw_nees4'] for r in rows]))}


def multiple_source_claim_is_wrong(result, truth_points):
    """Count a wrong multiple-source output even if no pair was accepted."""
    n = result['final_detection_count']
    if n < 2:
        return False
    if n != len(truth_points):
        return True
    estimate, truth = np.asarray(result['final_points_px']), np.asarray(truth_points)
    maximum_error = min(max(np.linalg.norm(a - b) for a, b in zip(estimate, truth[list(order)]))
                        for order in permutations(range(n)))
    return bool(maximum_error > GATE['hit_radius_px'])


def evaluation():
    prediction, labels = read_labels_after_lock('validation')
    calibration = load(OUT / 'calibration.json')
    summaries = {}
    for mode in MODES:
        summaries[mode] = {}
        for arm in ARMS:
            pairs, primary, accepted_primary, singles, stress = [], [], [], [], []
            strata, reasons, paths, by_separation, path_coverage = {}, Counter(), Counter(), {}, {}
            for row in prediction['rows']:
                truth = labels[row['case_id']]
                proposal = row['modes'][mode]
                result = proposal['arms'][arm]
                reasons.update([result['reason'] or 'accepted'])
                paths.update([result.get('fit_path', 'independent_f0')])
                scored = score_pair(result, truth['points_px'])
                item = {'case_id': row['case_id'], 'eligible_seed_pair': proposal['eligible_seed_pair'],
                        'accepted': result['accepted'], 'scored': scored,
                        'final_detection_count': result['final_detection_count'],
                        'fit_path': result.get('fit_path', 'independent_f0')}
                if truth['kind'] == 'pair':
                    pairs.append(item)
                    key = str(truth['nominal_separation_px'])
                    bucket = by_separation.setdefault(key, {'n': 0, 'eligible': 0, 'accepted': 0, 'resolved': 0})
                    bucket['n'] += 1
                    bucket['eligible'] += proposal['eligible_seed_pair']
                    bucket['accepted'] += result['accepted']
                    bucket['resolved'] += bool(scored and scored['resolved'])
                    if truth['nominal_separation_px'] in GATE['primary_separations_px']:
                        primary.append(item)
                        if scored is not None:
                            accepted_primary.append(scored)
                            strata.setdefault(truth['shape'], []).append(scored)
                            path_coverage.setdefault(item['fit_path'], []).append(scored)
                elif truth['kind'] == 'single':
                    singles.append(item)
                else:
                    item['kind'] = truth['kind']
                    item['wrong_accept'] = multiple_source_claim_is_wrong(result, truth['points_px'])
                    stress.append(item)
            accepted = [r['scored'] for r in pairs if r['scored'] is not None]
            summaries[mode][arm] = {
                'pair_images': len(pairs), 'resolved_pair_images': sum(bool(r['scored'] and r['scored']['resolved']) for r in pairs),
                'primary_images': len(primary), 'primary_eligible_images': sum(r['eligible_seed_pair'] for r in primary),
                'primary_resolved_images': sum(bool(r['scored'] and r['scored']['resolved']) for r in primary),
                'primary_resolved_rate': sum(bool(r['scored'] and r['scored']['resolved']) for r in primary)/len(primary),
                'accepted_pair_images': len(accepted),
                'accepted_pair_rms_error_px': float(np.sqrt(np.mean([r['rms_error_px']**2 for r in accepted]))) if accepted else None,
                'single_images': len(singles), 'single_false_splits': sum(r['final_detection_count'] >= 2 for r in singles),
                'stress_images': len(stress), 'stress_accepted': sum(r['accepted'] for r in stress),
                'stress_wrong_accepts': sum(r['wrong_accept'] for r in stress),
                'primary_covariance': coverage(accepted_primary),
                'primary_covariance_by_shape': {key: coverage(value) for key, value in sorted(strata.items())},
                'primary_covariance_by_fit_path': {key: coverage(value) for key, value in sorted(path_coverage.items())},
                'pair_results_by_separation': by_separation, 'fit_path_counts': dict(sorted(paths.items())),
                'reason_counts': dict(sorted(reasons.items())), 'primary_rows': primary, 'stress_rows': stress}
    candidate = summaries['natural']['shared_shape']
    baseline = summaries['natural']['frozen_two_psf']
    for mode in MODES:
        base = {r['case_id']: bool(r['scored'] and r['scored']['resolved'])
                for r in summaries[mode]['frozen_two_psf']['primary_rows']}
        for arm in ARMS:
            rows = summaries[mode][arm]['primary_rows']
            gained = [r['case_id'] for r in rows if r['scored'] and r['scored']['resolved'] and not base[r['case_id']]]
            lost = [r['case_id'] for r in rows if base[r['case_id']] and not (r['scored'] and r['scored']['resolved'])]
            summaries[mode][arm]['primary_gained_vs_frozen'] = gained
            summaries[mode][arm]['primary_lost_vs_frozen'] = lost
    covariance = candidate['primary_covariance']
    checks = {
        'primary_recovery': candidate['primary_resolved_rate'] >= GATE['minimum_primary_resolved_rate'],
        'gain_over_frozen_frontend': candidate['primary_resolved_rate'] - baseline['primary_resolved_rate']
                                     >= GATE['minimum_gain_over_frozen_frontend'],
        'no_primary_regression': candidate['primary_lost_vs_frozen'] == [],
        'no_single_false_splits': all(summaries[m]['shared_shape']['single_false_splits'] == 0 for m in MODES),
        'no_wrong_stress_accepts': all(summaries[m]['shared_shape']['stress_wrong_accepts'] == 0 for m in MODES),
        'enough_covariance_cases': covariance['n'] >= GATE['minimum_primary_covariance_cases'],
        'coverage95': covariance['coverage95'] is not None and covariance['coverage95'] >= GATE['minimum_primary_coverage95'],
        'coverage90': covariance['coverage90'] is not None and covariance['coverage90'] >= GATE['minimum_primary_coverage90'],
        'shape_coverage95': all(v['n'] < 10 or v['coverage95'] >= GATE['minimum_shape_coverage95_if_n_ge_10']
                                for v in candidate['primary_covariance_by_shape'].values()),
        'calibration_did_not_exceed_cap': not calibration['arms']['shared_shape']['scale_exceeds_cap'],
        'enough_calibration_pairs': calibration['arms']['shared_shape']['enough_calibration_pairs']}
    return {'kind': 'artificial_joint_psf_mechanism_evaluation_v1', 'registration_sha256': digest(REG),
            'validation_predictions_sha256': digest(OUT / 'validation_predictions.json'),
            'validation_labels_sha256': digest(OUT / 'labels/validation.json'),
            'calibration_sha256': digest(OUT / 'calibration.json'), 'summaries': summaries,
            'checks': checks, 'failed_checks': [k for k, passed in checks.items() if not passed],
            'decision': 'PROCEED_TO_PUBLIC_FRONTEND_SMOKE' if all(checks.values()) else 'DO_NOT_ADVANCE_THIS_MODEL',
            'project_images_used': 0, 'project_truth_archives_opened': 0,
            'project_association_solver_runs': 0, 'new_project_accuracy_scores': 0,
            'limitations': ['These are artificial images, not an end-to-end project validation.',
                           'Covariance coverage is conditional on accepted pairs and uses four correlated center coordinates per image.',
                           'Second-proposal stress cases do not estimate the natural false-alarm distribution.',
                           'No independence is claimed between the two proposal modes on the same image.',
                           'False single splits count all outputs with at least two usable detections even when pair fitting was refused.',
                           'Stress errors count incorrect multiple-source outputs; zero/one-point outputs remain refusals for this check.',
                           'Shared PSF shape and background-noise estimates need checking on public project pixels.']}


def verify():
    verify_sources()
    check_calibration_lock()
    require(calibration_document() == load(OUT / 'calibration.json'), 'Independent calibration replay differs')
    expected = load(OUT / 'evaluation.json')
    require(evaluation() == expected, 'Independent synthetic evaluation replay differs')
    prior = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
    require(all(digest(prior / p) == value for p, value in load(REG)['prior_artifacts_sha256'].items()),
            'Prior project predictions or scores changed')
    return {'decision': expected['decision'], 'score_replay_equal': True,
            'evaluation_sha256': digest(OUT / 'evaluation.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'generate', 'predict-calibration', 'calibrate',
                                       'predict-validation', 'score', 'verify', 'replay-calibration', 'replay-validation'))
    mode = parser.parse_args().mode
    if mode == 'register':
        result = register()
    elif mode == 'generate':
        result = generate()
    elif mode.startswith('predict-') or mode.startswith('replay-'):
        result = predict(mode.split('-')[1], replay=mode.startswith('replay-'))
    elif mode == 'calibrate':
        result = calibrate()
    elif mode == 'score':
        result = evaluation()
        save(OUT / 'evaluation.json', result)
        result = {k: result[k] for k in ('decision', 'checks', 'failed_checks')}
    else:
        result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
