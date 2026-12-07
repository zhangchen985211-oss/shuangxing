"""Register and evaluate one frozen fallback policy on new artificial images."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from v4_joint_psf_predict_20261203 import encode
from v4_joint_psf_model_20261203 import configuration as model_configuration
from v4_psf_guarded_fallback_20261203 import configuration as policy_configuration
from v4_psf_guarded_worker_20261203 import ARMS, MODES
import v4_psf_guarded_fixtures_20261203 as fixtures
import v4_joint_psf_fixtures_20261203 as previous_fixtures
from run_v4_joint_psf_mechanism_20261203 import (
    score_pair, multiple_source_claim_is_wrong, coverage,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261203_v4_psf_guarded_fallback_synthetic_v1'
PREVIOUS = ROOT / 'runs/20261203_v4_joint_psf_synthetic_mechanism_v1'
REG = OUT / 'registration.json'
PYTHON = '/home/ps/anaconda3/envs/shuangxing/bin/python'
PRIMARY_SEPARATIONS = (2.75, 3.5)
HIT_RADIUS = .35
NEW_SOURCES = (
    'scripts/v4_psf_guarded_fallback_20261203.py', 'scripts/v4_psf_guarded_worker_20261203.py',
    'scripts/v4_psf_guarded_fixtures_20261203.py', 'scripts/run_v4_psf_guarded_study_20261203.py',
    'dualstar_assoc/tests/test_psf_guarded_fallback_20261203.py',
    'dualstar_assoc/tests/test_psf_guarded_fixtures_20261203.py',
    'dualstar_assoc/tests/test_psf_guarded_scoring_20261203.py',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and not path.is_symlink(), f'Unexpected artifact {path}')
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(value))


def register():
    previous = load(PREVIOUS / 'registration.json')
    sources = dict(previous['source_sha256'])
    for relative, expected in sources.items():
        require(digest(ROOT / relative) == expected, f'Frozen old source changed: {relative}')
    sources.update({p: digest(ROOT / p) for p in NEW_SOURCES})
    calibration = load(PREVIOUS / 'calibration.json')
    require(load(PREVIOUS / 'calibration_lock.json')['calibration_sha256'] == digest(PREVIOUS / 'calibration.json'),
            'Previous calibration changed')
    plans = {s: fixtures.plan(s) for s in ('validation', 'smoke')}
    new_seeds = {r['seed'] for plan in plans.values() for r in plan}
    old_seeds = {r['seed'] for s in ('calibration', 'validation', 'smoke') for r in previous_fixtures.plan(s)}
    require(not old_seeds & new_seeds and len(new_seeds) == sum(map(len, plans.values())), 'Sample streams overlap')
    preserve = [PREVIOUS / p for p in ('registration.json', 'calibration.json', 'calibration_lock.json',
                                      'validation_predictions.json', 'validation_prediction_lock.json',
                                      'evaluation.json', 'failure_attribution.json')]
    project = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
    preserve += [project / p for p in ('predictions/predictions_frozen.json', 'scoring/initial_evaluation.json')]
    save(REG, {'kind': 'guarded_fallback_fixed_policy_synthetic_registration_v1',
               'scope': 'artificial_images_only; not_project_accuracy_or_recall',
               'source_sha256': dict(sorted(sources.items())), 'preserve_sha256': {
                   str(p.relative_to(ROOT)): digest(p) for p in preserve},
               'fixture_configuration': fixtures.configuration(),
               'plan_sha256': {s: sha256(encode(p)).hexdigest() for s, p in plans.items()},
               'planned_cases': {s: len(p) for s, p in plans.items()},
               'variance_scales': {a: row['variance_scale'] for a, row in calibration['arms'].items()},
               'variance_scale_policy': 'reuse_previous_calibration_without_reestimation',
               'model': model_configuration(), 'policy': policy_configuration(),
               'arms': list(ARMS), 'modes': list(MODES),
               'primary_separations_px': list(PRIMARY_SEPARATIONS), 'hit_radius_px': HIT_RADIUS,
               'gate': {'primary_resolved_rate_min': .75, 'primary_loss_vs_control_max': 0,
                        'primary_gain_vs_frozen_frontend_min': .05,
                        'all_pair_net_loss_vs_control_max': 0,
                        'natural_point_TP_loss_vs_control_max': 0, 'natural_point_FP_increase_vs_control_max': 0,
                        'single_false_splits_each_mode_max': 0, 'wrong_stress_multioutputs_each_mode_max': 0,
                        'accepted_original_joint_results_changed_max': 0,
                        'primary_covariance_cases_min': 40, 'coverage95_min': .9, 'coverage90_min': .85,
                        'coverage95_per_shape_min_when_n_ge_10': .8},
               'generation_qa': 'all_planned_cases; no_replacement; fresh_geometry_and_noise',
               'prediction_boundary': 'only pixels and opaque IDs; lock every prediction before scoring labels',
               'rejections': 'retained_in_all_denominators; output_count_zero_is_not_a_true_positive',
               'failure_policy': 'stop_if_gate_fails; no_retuning_or_sample_replacement_in_this_batch',
               'post_gate': 'review_public_frontend_integration_before_a_separate_public_smoke',
               'project_truth_access': False, 'release_authorized': False})
    return {'registration_sha256': digest(REG), 'cases': {s: len(p) for s, p in plans.items()}}


def verify_inputs():
    reg = load(REG)
    for relative, expected in {**reg['source_sha256'], **reg['preserve_sha256']}.items():
        require(digest(ROOT / relative) == expected, f'Frozen input changed: {relative}')
    return reg


def generate():
    reg = verify_inputs()
    plan = fixtures.plan('validation')
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256']['validation'], 'Fixture plan changed')
    images, labels, roster, fingerprints = [], {}, [], set()
    for index, case in enumerate(plan, 1):
        image, truth = fixtures.render(case)
        fingerprint = sha256(image.tobytes()).hexdigest()
        require(fingerprint not in fingerprints and not truth['saturated'], 'Duplicate or saturated image; no replacement')
        require(image.shape == (37, 37) and image.dtype == np.uint16, 'Artificial image differs')
        sid = f'G{index:04d}'
        fingerprints.add(fingerprint)
        roster.append(sid)
        images.append(image)
        labels[sid] = truth
    public = OUT / 'public/validation.npz'
    public.parent.mkdir(parents=True, exist_ok=True)
    with public.open('xb') as stream:
        np.savez_compressed(stream, images=np.stack(images), case_ids=np.asarray(roster))
    save(OUT / 'labels/validation.json', labels)
    save(OUT / 'generation.json', {'registration_sha256': digest(REG), 'roster': roster,
                                  'public_sha256': digest(public),
                                  'labels_sha256': digest(OUT / 'labels/validation.json'),
                                  'case_count': len(roster), 'unique_image_sha256_count': len(fingerprints)})
    return {'generated': len(roster), 'duplicates': 0}


def predict(replay=False):
    reg = verify_inputs()
    generation = load(OUT / 'generation.json')
    require(generation['registration_sha256'] == digest(REG), 'Generation binding differs')
    public = OUT / 'public/validation.npz'
    require(digest(public) == generation['public_sha256'], 'Public input changed')
    config = {'variance_scales': reg['variance_scales'], 'registration_sha256': digest(REG)}
    cfg_path = OUT / 'config.json'
    if replay:
        require(load(cfg_path) == config, 'Replay config differs')
    else:
        save(cfg_path, config)
    cfg_sha = digest(cfg_path)
    target = OUT / ('predictions_replay.json' if replay else 'predictions.json')
    env = dict(os.environ)
    env.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT / 'dualstar_assoc'), str(ROOT / 'scripts')))
    start = time.monotonic()
    subprocess.run([PYTHON, str(ROOT / 'scripts/v4_psf_guarded_worker_20261203.py'),
                    '--public', str(public), '--config', str(cfg_path), '--output', str(target)], env=env, cwd=ROOT, check=True)
    elapsed = time.monotonic() - start
    verify_inputs()
    require(digest(cfg_path) == cfg_sha == load(target)['config_sha256'], 'Used configuration binding differs')
    if replay:
        require(target.read_bytes() == (OUT / 'predictions.json').read_bytes(), 'Prediction replay differs')
        save(OUT / 'prediction_replay.json', {'equal': True, 'predictions_sha256': digest(target)})
    else:
        save(OUT / 'prediction_lock.json', {'registration_sha256': digest(REG), 'generation_sha256': digest(OUT / 'generation.json'),
                                           'public_sha256': digest(public), 'config_sha256': cfg_sha,
                                           'predictions_sha256': digest(target), 'labels_opened_by_worker': False})
        save(OUT / 'execution.json', {'wall_s': elapsed, 'prediction_sha256': digest(target)})
    return {'replay': replay, 'wall_s': round(elapsed, 3), 'predictions_sha256': digest(target)}


def point_counts(estimated, truth):
    estimated, truth = np.asarray(estimated, dtype=float), np.asarray(truth, dtype=float)
    n, m = len(estimated), len(truth)
    if not n or not m:
        return {'TP': 0, 'FP': n, 'FN': m}
    distances = np.linalg.norm(estimated[:, None] - truth[None, :], axis=2)
    valid = distances <= HIT_RADIUS
    costs = np.where(valid, distances / HIT_RADIUS, 1+n+m)
    a, b = linear_sum_assignment(costs)
    tp = int(valid[a, b].sum())
    return {'TP': tp, 'FP': n-tp, 'FN': m-tp}


def frozen_predictions_and_labels():
    reg = verify_inputs()
    lock, generation = load(OUT / 'prediction_lock.json'), load(OUT / 'generation.json')
    require(lock['registration_sha256'] == generation['registration_sha256'] == digest(REG)
            and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['config_sha256'] == digest(OUT / 'config.json')
            and lock['public_sha256'] == generation['public_sha256'] == digest(OUT / 'public/validation.npz'),
            'Locked prediction binding differs')
    pred = load(OUT / 'predictions.json')
    require(pred['config_sha256'] == lock['config_sha256'] and pred['public_sha256'] == lock['public_sha256']
            and pred['label_files_opened'] is False and pred['project_truth_opened'] is False
            and [r['case_id'] for r in pred['rows']] == generation['roster'], 'Prediction boundary/roster differs')
    label_file = OUT / 'labels/validation.json'
    require(digest(label_file) == generation['labels_sha256'], 'Artificial labels changed')
    labels = load(label_file)
    require(list(labels) == generation['roster'], 'Artificial label roster differs')
    return reg, pred, labels


def summarize(pred, labels, mode, arm):
    pair_rows, primary, covariances, by_shape, selections, points = [], [], [], {}, Counter(), Counter()
    singles, stress, by_separation = [], [], {}
    for row in pred['rows']:
        truth = labels[row['case_id']]
        result = row['modes'][mode]['arms'][arm]
        require(result['final_detection_count'] == len(result['final_points_px']), 'Output count differs')
        scored = score_pair(result, truth['points_px'])
        counts = point_counts(result['final_points_px'], truth['points_px'])
        points.update(counts)
        item = {'case_id': row['case_id'], 'kind': truth['kind'],
                'resolved': bool(scored and scored['resolved']), 'accepted_pair': result['accepted'],
                'final_detection_count': result['final_detection_count'], 'point_counts': counts,
                'selection': result.get('selection'), 'fit_path': result['fit_path']}
        selections.update([result.get('selection', result['fit_path'])])
        if truth['kind'] == 'pair':
            pair_rows.append(item)
            bucket = by_separation.setdefault(str(truth['nominal_separation_px']), {'n': 0, 'resolved': 0})
            bucket['n'] += 1
            bucket['resolved'] += item['resolved']
            if truth['nominal_separation_px'] in PRIMARY_SEPARATIONS:
                primary.append(item)
                if scored is not None:
                    covariances.append(scored)
                    by_shape.setdefault(truth['shape'], []).append(scored)
        elif truth['kind'] == 'single':
            singles.append(item)
        else:
            item['wrong_multioutput'] = multiple_source_claim_is_wrong(result, truth['points_px'])
            stress.append(item)
    tp, fp, fn = (points[k] for k in ('TP', 'FP', 'FN'))
    return {'pair_images': len(pair_rows), 'resolved_pair_images': sum(r['resolved'] for r in pair_rows),
            'primary_images': len(primary), 'primary_resolved_images': sum(r['resolved'] for r in primary),
            'primary_resolved_rate': sum(r['resolved'] for r in primary) / len(primary),
            'single_images': len(singles), 'single_false_splits': sum(r['final_detection_count'] >= 2 for r in singles),
            'stress_images': len(stress), 'stress_wrong_multioutputs': sum(r['wrong_multioutput'] for r in stress),
            'points': {'TP': tp, 'FP': fp, 'FN': fn, 'precision': tp/(tp+fp) if tp+fp else None,
                       'recall': tp/(tp+fn) if tp+fn else None},
            'primary_covariance': coverage(covariances),
            'covariance_by_shape': {s: coverage(rows) for s, rows in sorted(by_shape.items())},
            'selection_counts': dict(sorted(selections.items())), 'by_separation': by_separation,
            'primary_rows': primary, 'pair_rows': pair_rows, 'single_rows': singles, 'stress_rows': stress}


def paired(before, after, key='primary_rows'):
    a, b = ({r['case_id']: r['resolved'] for r in summary[key]} for summary in (before, after))
    require(list(a) == list(b), 'Paired denominator/roster differs')
    return {'gained': [sid for sid in a if not a[sid] and b[sid]],
            'lost': [sid for sid in a if a[sid] and not b[sid]]}


def evaluation():
    reg, pred, labels = frozen_predictions_and_labels()
    summaries = {mode: {arm: summarize(pred, labels, mode, arm) for arm in ARMS} for mode in MODES}
    comparisons = {mode: {'primary_vs_control': paired(s['legacy_fallback'], s['guarded_fallback']),
                          'all_pair_vs_control': paired(s['legacy_fallback'], s['guarded_fallback'], 'pair_rows')}
                   for mode, s in summaries.items()}
    changed_joint = []
    for row in pred['rows']:
        for mode in MODES:
            control = row['modes'][mode]['arms']['legacy_fallback']
            result = row['modes'][mode]['arms']['guarded_fallback']
            if control['accepted'] and control['fit_path'] == 'new_two_seed_joint_fit':
                preserved = {k: v for k, v in result.items() if k != 'selection'}
                if preserved != control:
                    changed_joint.append([row['case_id'], mode])
    natural = summaries['natural']
    base, control, new = (natural[a] for a in ARMS)
    cov = new['primary_covariance']
    checks = {
        'primary_recovery': new['primary_resolved_rate'] >= .75,
        'no_primary_loss_vs_control': comparisons['natural']['primary_vs_control']['lost'] == [],
        'gain_vs_frozen_frontend': new['primary_resolved_rate'] - base['primary_resolved_rate'] >= .05,
        'no_all_pair_net_loss': new['resolved_pair_images'] >= control['resolved_pair_images'],
        'no_natural_point_TP_loss': new['points']['TP'] >= control['points']['TP'],
        'no_natural_point_FP_increase': new['points']['FP'] <= control['points']['FP'],
        'no_single_false_splits': all(s['guarded_fallback']['single_false_splits'] == 0 for s in summaries.values()),
        'no_wrong_stress_multioutputs': all(s['guarded_fallback']['stress_wrong_multioutputs'] == 0 for s in summaries.values()),
        'accepted_joint_results_preserved': not changed_joint,
        'enough_covariance_cases': cov['n'] >= 40,
        'coverage95': cov['coverage95'] is not None and cov['coverage95'] >= .9,
        'coverage90': cov['coverage90'] is not None and cov['coverage90'] >= .85,
        'coverage_by_shape': all(v['n'] < 10 or v['coverage95'] >= .8 for v in new['covariance_by_shape'].values())}
    return {'kind': 'guarded_fallback_synthetic_evaluation_v1', 'registration_sha256': digest(REG),
            'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
            'labels_sha256': digest(OUT / 'labels/validation.json'),
            'summaries': summaries, 'comparisons': comparisons, 'changed_accepted_joint_results': changed_joint,
            'checks': checks, 'failed_checks': [key for key, passed in checks.items() if not passed],
            'decision': 'PASS_SYNTHETIC_FALLBACK_GATE_PENDING_PUBLIC_INTEGRATION' if all(checks.values()) else 'STOP_GUARDED_FALLBACK_V1',
            'project_images_used': 0, 'project_truth_opened': False, 'new_project_scores': 0,
            'limitations': ['Synthetic pixel precision/recall are not project association metrics.',
                           'Coverage is conditional on accepted pairs.',
                           'Proposal modes share the same images; stress false splits are not a natural false-alarm estimate.',
                           'A reused, previously calibrated covariance scale has not been refit on this validation cohort.']}


def verify():
    seal = load(OUT / 'evaluation_lock.json')
    require(seal['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and seal['registration_sha256'] == digest(REG)
            and seal['prediction_lock_sha256'] == digest(OUT / 'prediction_lock.json'),
            'Evaluation lock differs')
    report = evaluation()
    require(report == load(OUT / 'evaluation.json'), 'Independent evaluation replay differs')
    return {'decision': report['decision'], 'score_replay_equal': True, 'evaluation_sha256': digest(OUT / 'evaluation.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'generate', 'predict', 'replay', 'score', 'verify'))
    mode = parser.parse_args().mode
    if mode == 'register':
        result = register()
    elif mode == 'generate':
        result = generate()
    elif mode in ('predict', 'replay'):
        result = predict(replay=mode == 'replay')
    elif mode == 'score':
        result = evaluation()
        save(OUT / 'evaluation.json', result)
        save(OUT / 'evaluation_lock.json', {'evaluation_sha256': digest(OUT / 'evaluation.json'),
                                           'registration_sha256': digest(REG),
                                           'prediction_lock_sha256': digest(OUT / 'prediction_lock.json')})
        result = {k: result[k] for k in ('decision', 'checks', 'failed_checks')}
    else:
        result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
