"""Prospective synthetic study of supported refinements with all points kept."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

import v4_psf_preserve_fixtures_20261203 as fixtures
import v4_joint_psf_fixtures_20261203 as first_fixtures
import v4_psf_guarded_fixtures_20261203 as guarded_fixtures
from v4_psf_preserve_measurements_20261203 import configuration
from v4_psf_preserve_worker_20261203 import ARMS, MODES
from v4_joint_psf_predict_20261203 import encode
from run_v4_psf_guarded_study_20261203 import point_counts, paired
from run_v4_joint_psf_mechanism_20261203 import score_pair, coverage


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261203_v4_psf_preserve_measurements_v1'
REG = OUT / 'registration.json'
GUARDED = ROOT / 'runs/20261203_v4_psf_guarded_fallback_synthetic_v1'
FIRST = ROOT / 'runs/20261203_v4_joint_psf_synthetic_mechanism_v1'
PYTHON = '/home/ps/anaconda3/envs/shuangxing/bin/python'
NEW_SOURCES = ('scripts/v4_psf_preserve_measurements_20261203.py', 'scripts/v4_psf_preserve_worker_20261203.py',
               'scripts/v4_psf_preserve_fixtures_20261203.py', 'scripts/run_v4_psf_preserve_study_20261203.py',
               'dualstar_assoc/tests/test_psf_preserve_measurements_20261203.py',
               'dualstar_assoc/tests/test_psf_preserve_scoring_20261203.py')


def require(ok, message):
    if not ok:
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
    previous = load(GUARDED / 'registration.json')
    sources = dict(previous['source_sha256'])
    for name, expected in sources.items():
        require(digest(ROOT / name) == expected, f'Old source changed: {name}')
    sources.update({p: digest(ROOT / p) for p in NEW_SOURCES})
    preserved = dict(previous['preserve_sha256'])
    for name in ('registration.json', 'prediction_lock.json', 'predictions.json', 'evaluation.json',
                 'evaluation_lock.json', 'loss_attribution.json'):
        p = GUARDED / name
        preserved[str(p.relative_to(ROOT))] = digest(p)
    plans = {s: fixtures.plan(s) for s in ('validation', 'smoke')}
    seeds = {c['seed'] for plan in plans.values() for c in plan}
    older = {c['seed'] for s in ('calibration', 'validation', 'smoke') for c in first_fixtures.plan(s)}
    older |= {c['seed'] for s in ('validation', 'smoke') for c in guarded_fixtures.plan(s)}
    require(not seeds & older and len(seeds) == sum(map(len, plans.values())), 'Old/new fixture streams overlap')
    save(REG, {'kind': 'preserve_measurements_supported_refinement_registration_v1',
               'scope': 'prospective_artificial_pixel_study_not_project_association_scores',
               'source_sha256': dict(sorted(sources.items())), 'preserve_sha256': preserved,
               'policy': configuration(), 'fixture_configuration': fixtures.configuration(),
               'planned_cases': {s: len(p) for s, p in plans.items()},
               'plan_sha256': {s: sha256(encode(p)).hexdigest() for s, p in plans.items()},
               'arms': list(ARMS), 'modes': list(MODES), 'variance_scales': previous['variance_scales'],
               'calibration_policy': 'reuse_frozen_previous_scales; no_reestimation',
               'extra_proposal_policy': 'supported_natural_output_has_priority; otherwise_publish_only_accepted_joint_alternative; '
                                        'unsupported_alternative_returns_natural_measurements',
               'output_semantics': {'accepted': 'legacy_pair_eligibility_not_model_confirmation',
                                    'model_support': 'measurement_support_field_only',
                                    'published_coordinates': 'arm_final_points_px_not_attempted_row_seeds'},
               'prediction_boundary': 'pixels_and_opaque_ids_only; lock_before_scoring_labels',
               'metrics': {'point_matching_radius_px': .35, 'primary_separations_px': [2.75, 3.5],
                           'partial_correct_measurements': 'TP retained, missing sources FN, count completeness separate',
                           'model_support': 'metadata only; unverified outputs remain in all TP/FP/FN'},
               'gate': {'natural_TP_strict_gain_min': 1, 'natural_FP_increase_max': 0,
                        'natural_precision_and_recall_must_not_decrease': True,
                        'natural_per_image_TP_loss_max': 0, 'natural_per_image_FP_increase_max': 0,
                        'all_ordinary_pair_success_loss_max': 0, 'natural_detection_count_changes_max': 0,
                        'extra_FP_increase_vs_natural_max': 0, 'extra_TP_loss_vs_natural_max': 0,
                        'single_FP_increase_max': 0, 'unsupported_extra_proposals_published_max': 0,
                        'primary_covariance_n_min': 40, 'coverage95_min': .9, 'coverage90_min': .85,
                        'source_count_completeness': 'reported_without_zero_incompleteness_gate'},
               'post_gate': 'review_scope_for_public_frontend_smoke; no_automatic_project_score_or_replacement',
               'stop': 'no_retuning_or_replacement_after_scoring_this_cohort',
               'project_images_used': 0, 'project_truth_access': False, 'release_authorized': False})
    return {'registration_sha256': digest(REG), 'planned_cases': {s: len(p) for s, p in plans.items()}}


def verify_inputs():
    reg = load(REG)
    for name, expected in {**reg['source_sha256'], **reg['preserve_sha256']}.items():
        require(digest(ROOT / name) == expected, f'Frozen source/artifact changed: {name}')
    return reg


def generate():
    reg = verify_inputs()
    plan = fixtures.plan('validation')
    require(sha256(encode(plan)).hexdigest() == reg['plan_sha256']['validation'], 'Sample plan changed')
    images, labels, roster, fingerprints = [], {}, [], set()
    for index, case in enumerate(plan, 1):
        image, truth = fixtures.render(case)
        fingerprint = sha256(image.tobytes()).hexdigest()
        require(fingerprint not in fingerprints and not truth['saturated'], 'Duplicate/saturated sample; do not replace')
        require(image.dtype == np.uint16 and image.shape == (37, 37), 'Artificial image shape differs')
        sid = f'P{index:04d}'
        images.append(image); roster.append(sid); labels[sid] = truth; fingerprints.add(fingerprint)
    public = OUT / 'public/validation.npz'
    public.parent.mkdir(parents=True, exist_ok=True)
    with public.open('xb') as stream:
        np.savez_compressed(stream, images=np.stack(images), case_ids=np.asarray(roster))
    save(OUT / 'labels/validation.json', labels)
    save(OUT / 'generation.json', {'registration_sha256': digest(REG), 'cases': len(roster), 'roster': roster,
                                  'unique_images': len(fingerprints), 'public_sha256': digest(public),
                                  'labels_sha256': digest(OUT / 'labels/validation.json')})
    return {'generated': len(roster), 'duplicates': 0}


def predict(replay=False):
    reg = verify_inputs()
    generation = load(OUT / 'generation.json')
    require(generation['registration_sha256'] == digest(REG), 'Generation binding differs')
    public = OUT / 'public/validation.npz'
    require(digest(public) == generation['public_sha256'], 'Public pixels changed')
    cfg = {'variance_scales': reg['variance_scales'], 'registration_sha256': digest(REG)}
    config_path = OUT / 'config.json'
    if not replay:
        save(config_path, cfg)
    else:
        require(load(config_path) == cfg, 'Replay config differs')
    cfg_sha = digest(config_path)
    target = OUT / ('predictions_replay.json' if replay else 'predictions.json')
    env = dict(os.environ)
    env.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT / 'dualstar_assoc'), str(ROOT / 'scripts')))
    started = time.monotonic()
    subprocess.run([PYTHON, str(ROOT / 'scripts/v4_psf_preserve_worker_20261203.py'), '--public', str(public),
                    '--config', str(config_path), '--output', str(target)], cwd=ROOT, env=env, check=True)
    elapsed = time.monotonic()-started
    verify_inputs()
    require(digest(config_path) == cfg_sha == load(target)['config_sha256'], 'Used worker config binding differs')
    if replay:
        require(digest(target) == digest(OUT / 'predictions.json'), 'Independent pixel replay differs')
        save(OUT / 'prediction_replay.json', {'equal': True, 'predictions_sha256': digest(target)})
    else:
        save(OUT / 'prediction_lock.json', {'registration_sha256': digest(REG), 'generation_sha256': digest(OUT / 'generation.json'),
                                           'public_sha256': digest(public), 'config_sha256': cfg_sha,
                                           'predictions_sha256': digest(target), 'labels_opened_by_worker': False})
        save(OUT / 'execution.json', {'elapsed_wall_s': elapsed, 'prediction_sha256': digest(target)})
    return {'replay': replay, 'elapsed_wall_s': round(elapsed, 3), 'predictions_sha256': digest(target)}


def locked_inputs():
    reg = verify_inputs()
    lock, generation = load(OUT / 'prediction_lock.json'), load(OUT / 'generation.json')
    require(lock['registration_sha256'] == generation['registration_sha256'] == digest(REG)
            and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['config_sha256'] == digest(OUT / 'config.json')
            and lock['public_sha256'] == generation['public_sha256'] == digest(OUT / 'public/validation.npz'),
            'Prediction input lock differs')
    pred = load(OUT / 'predictions.json')
    require(load(OUT / 'config.json') == {'variance_scales': reg['variance_scales'], 'registration_sha256': digest(REG)}
            and generation['cases'] == reg['planned_cases']['validation'] == 488,
            'Used calibration or sample count differs from registration')
    require(pred['labels_opened'] is False and pred['project_truth_opened'] is False
            and pred['config_sha256'] == lock['config_sha256'] and pred['public_sha256'] == lock['public_sha256']
            and [r['case_id'] for r in pred['rows']] == generation['roster'], 'Prediction boundary/roster differs')
    require(digest(OUT / 'labels/validation.json') == generation['labels_sha256'], 'Artificial labels changed')
    labels = load(OUT / 'labels/validation.json')
    require(list(labels) == generation['roster'], 'Artificial truth roster differs')
    return reg, pred, labels


def classify_points(result, truth_points):
    counts = point_counts(result['final_points_px'], truth_points)
    return {**counts, 'fully_localized': counts['FP'] == counts['FN'] == 0,
            'correct_partial': counts['TP'] > 0 and counts['FP'] == 0 and counts['FN'] > 0,
            'count_complete': len(result['final_points_px']) == len(truth_points)}


def summarize(pred, labels, mode, arm):
    totals, selections, supports = Counter(), Counter(), Counter()
    by_kind = {}
    rows, primary, ordinary, covariances, by_support, by_shape = [], [], [], [], {}, {}
    for row in pred['rows']:
        sid = row['case_id']; truth = labels[sid]; result = row['modes'][mode]['arms'][arm]
        require(result['final_detection_count'] == len(result['final_points_px']), 'Output count differs')
        counts = classify_points(result, truth['points_px'])
        totals.update({k: counts[k] for k in ('TP', 'FP', 'FN')})
        by_kind.setdefault(truth['kind'], Counter()).update({k: counts[k] for k in ('TP', 'FP', 'FN')})
        selections.update([result.get('selection', result['fit_path'])])
        support = result.get('measurement_support', 'legacy_unspecified')
        supports.update([support])
        item = {'case_id': sid, 'kind': truth['kind'], 'shape': truth['shape'],
                'point_counts': {k: counts[k] for k in ('TP', 'FP', 'FN')},
                'resolved': counts['fully_localized'], 'correct_partial': counts['correct_partial'],
                'count_complete': counts['count_complete'], 'output_count': result['final_detection_count'],
                'measurement_support': support, 'selection': result.get('selection')}
        rows.append(item)
        if truth['kind'] == 'pair':
            ordinary.append(item)
            if truth['nominal_separation_px'] in (2.75, 3.5):
                primary.append(item)
                scored = score_pair(result, truth['points_px'])
                if scored is not None:
                    covariances.append(scored)
                    by_support.setdefault(support, []).append(scored)
                    by_shape.setdefault(truth['shape'], []).append(scored)
    tp, fp, fn = (totals[k] for k in ('TP', 'FP', 'FN'))
    return {'images': len(rows), 'points': {**dict(totals), 'precision': tp/(tp+fp) if tp+fp else None,
                                          'recall': tp/(tp+fn) if tp+fn else None},
            'fully_localized_images': sum(r['resolved'] for r in rows),
            'correct_partial_images': sum(r['correct_partial'] for r in rows),
            'count_complete_images': sum(r['count_complete'] for r in rows),
            'points_by_kind': {k: dict(v) for k, v in by_kind.items()},
            'ordinary_pair_images': len(ordinary), 'resolved_ordinary_pairs': sum(r['resolved'] for r in ordinary),
            'primary_images': len(primary), 'primary_resolved_images': sum(r['resolved'] for r in primary),
            'primary_covariance': coverage(covariances),
            'covariance_by_support': {k: coverage(v) for k, v in by_support.items()},
            'covariance_by_shape': {k: coverage(v) for k, v in by_shape.items()},
            'selection_counts': dict(selections), 'support_counts': dict(supports),
            'rows': rows, 'primary_rows': primary, 'ordinary_rows': ordinary}


def evaluation():
    reg, pred, labels = locked_inputs()
    summaries = {mode: {arm: summarize(pred, labels, mode, arm) for arm in ARMS} for mode in MODES}
    comparisons = {mode: {'primary': paired(s[ARMS[1]], s[ARMS[2]]),
                          'ordinary_pairs': paired(s[ARMS[1]], s[ARMS[2]], 'ordinary_rows')}
                   for mode, s in summaries.items()}
    changed_counts, changed_joint, unsupported_extra, point_regressions = [], [], [], []
    for row in pred['rows']:
        sid = row['case_id']
        control = row['modes']['natural']['arms'][ARMS[1]]
        natural = row['modes']['natural']['arms'][ARMS[2]]
        extra = row['modes']['second_proposal_stress']['arms'][ARMS[2]]
        if control['final_detection_count'] != natural['final_detection_count']:
            changed_counts.append(sid)
        if control['accepted'] and control['fit_path'] == 'new_two_seed_joint_fit':
            if control != {k: v for k, v in natural.items() if k not in ('selection', 'measurement_support', 'published_source')}:
                changed_joint.append(sid)
        if extra['final_points_px'] != natural['final_points_px']:
            proposal = row['modes']['second_proposal_stress']['arms'][ARMS[1]]
            if not (proposal['accepted'] and proposal['fit_path'] == 'new_two_seed_joint_fit'
                    and extra['selection'] == 'accept_image_supported_extra_proposal'):
                unsupported_extra.append(sid)
    for before, after in zip(summaries['natural'][ARMS[1]]['rows'], summaries['natural'][ARMS[2]]['rows'], strict=True):
        a, b = before['point_counts'], after['point_counts']
        if b['TP'] < a['TP'] or b['FP'] > a['FP']:
            point_regressions.append(before['case_id'])
    control = summaries['natural'][ARMS[1]]; natural = summaries['natural'][ARMS[2]]
    extra = summaries['second_proposal_stress'][ARMS[2]]; cov = natural['primary_covariance']
    checks = {'natural_TP_gain': natural['points']['TP'] > control['points']['TP'],
              'natural_FP_not_increased': natural['points']['FP'] <= control['points']['FP'],
              'natural_precision_not_decreased': natural['points']['precision'] >= control['points']['precision'],
              'natural_recall_not_decreased': natural['points']['recall'] >= control['points']['recall'],
              'no_per_image_point_regression': not point_regressions,
              'no_ordinary_pair_loss': not comparisons['natural']['ordinary_pairs']['lost'],
              'natural_counts_preserved': not changed_counts, 'accepted_joint_results_preserved': not changed_joint,
              'no_unsupported_extra_proposals': not unsupported_extra,
              'extra_TP_not_lower_than_natural': extra['points']['TP'] >= natural['points']['TP'],
              'extra_FP_not_higher_than_natural': extra['points']['FP'] <= natural['points']['FP'],
              'single_FP_not_increased': (natural['points_by_kind']['single']['FP'] <= control['points_by_kind']['single']['FP']
                                         and extra['points_by_kind']['single']['FP'] <= natural['points_by_kind']['single']['FP']),
              'enough_covariance_cases': cov['n'] >= 40,
              'coverage95': cov['coverage95'] is not None and cov['coverage95'] >= .9,
              'coverage90': cov['coverage90'] is not None and cov['coverage90'] >= .85}
    return {'kind': 'preserve_measurements_synthetic_evaluation_v1', 'registration_sha256': digest(REG),
            'prediction_lock_sha256': digest(OUT / 'prediction_lock.json'),
            'labels_sha256': digest(OUT / 'labels/validation.json'),
            'summaries': summaries, 'comparisons': comparisons,
            'changed_natural_counts': changed_counts, 'changed_accepted_joint_results': changed_joint,
            'unsupported_extra_proposals': unsupported_extra, 'natural_point_regressions': point_regressions,
            'checks': checks, 'failed_checks': [k for k, v in checks.items() if not v],
            'decision': 'PASS_PRESERVE_MEASUREMENTS_SYNTHETIC_GATE' if all(checks.values()) else 'STOP_PRESERVE_MEASUREMENTS_V1',
            'project_images_used': 0, 'project_truth_opened': False, 'project_scores_updated': False,
            'limitations': ['Synthetic localization scores do not establish project association precision or recall.',
                           'Unverified retained outputs are scored, but are not reclassified as model-supported.',
                           'Source-count completeness is reported separately; all missing targets remain FN.',
                           'Both proposal modes use the same images and are not independent cohorts.',
                           'Covariance coverage is conditional on accepted pairs and split by model support.']}


def verify():
    lock = load(OUT / 'evaluation_lock.json')
    require(lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and lock['registration_sha256'] == digest(REG)
            and lock['prediction_lock_sha256'] == digest(OUT / 'prediction_lock.json'), 'Evaluation lock differs')
    report = evaluation()
    require(report == load(OUT / 'evaluation.json'), 'Separate-process score replay differs')
    return {'decision': report['decision'], 'score_replay_equal': True, 'evaluation_sha256': digest(OUT / 'evaluation.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'generate', 'predict', 'replay', 'score', 'verify'))
    mode = parser.parse_args().mode
    if mode == 'register': result = register()
    elif mode == 'generate': result = generate()
    elif mode in ('predict', 'replay'): result = predict(replay=mode == 'replay')
    elif mode == 'score':
        result = evaluation()
        save(OUT / 'evaluation.json', result)
        save(OUT / 'evaluation_lock.json', {'evaluation_sha256': digest(OUT / 'evaluation.json'),
                                           'registration_sha256': digest(REG),
                                           'prediction_lock_sha256': digest(OUT / 'prediction_lock.json')})
        result = {k: result[k] for k in ('decision', 'checks', 'failed_checks')}
    else: result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
