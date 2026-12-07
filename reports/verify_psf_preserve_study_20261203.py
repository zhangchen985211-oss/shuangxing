"""Independent stdlib recount of preserved-measurement synthetic results."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from verify_psf_guarded_study_20261203 import counts, pair_error, Q90, Q95


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261203_v4_psf_preserve_measurements_v1'
OUT = ROOT / 'reports/20261203_psf_preserve_independent_recount.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    require(path.is_file() and not path.is_symlink(), f'Unexpected artifact: {path}')
    return sha256(path.read_bytes()).hexdigest()


def audit():
    reg = load(RUN / 'registration.json')
    for relative, expected in {**reg['source_sha256'], **reg['preserve_sha256']}.items():
        require(digest(ROOT / relative) == expected, f'Frozen source/artifact changed: {relative}')
    lock, generation, seal = (load(RUN / p) for p in ('prediction_lock.json', 'generation.json', 'evaluation_lock.json'))
    require(lock['registration_sha256'] == generation['registration_sha256'] == seal['registration_sha256']
            == digest(RUN / 'registration.json')
            and lock['generation_sha256'] == digest(RUN / 'generation.json')
            and lock['predictions_sha256'] == digest(RUN / 'predictions.json') == digest(RUN / 'predictions_replay.json')
            and seal['evaluation_sha256'] == digest(RUN / 'evaluation.json')
            and seal['prediction_lock_sha256'] == digest(RUN / 'prediction_lock.json')
            and lock['config_sha256'] == digest(RUN / 'config.json')
            and lock['public_sha256'] == generation['public_sha256'] == digest(RUN / 'public/validation.npz'),
            'Prediction/generation/evaluation locks or replay differ')
    require(load(RUN / 'config.json') == {'variance_scales': reg['variance_scales'], 'registration_sha256': digest(RUN / 'registration.json')},
            'Calibration differs from registration')
    require(digest(RUN / 'labels/validation.json') == generation['labels_sha256'], 'Artificial labels changed')
    pred, labels, evaluation = (load(RUN / p) for p in ('predictions.json', 'labels/validation.json', 'evaluation.json'))
    require(pred['labels_opened'] is False and pred['project_truth_opened'] is False
            and pred['config_sha256'] == lock['config_sha256'] and pred['public_sha256'] == lock['public_sha256']
            and [r['case_id'] for r in pred['rows']] == list(labels) == generation['roster']
            and len(labels) == 488 == reg['planned_cases']['validation'], 'Prediction boundary or denominator differs')
    recounted = {}
    for mode in reg['modes']:
        recounted[mode] = {}
        for arm in reg['arms']:
            total = {'TP': 0, 'FP': 0, 'FN': 0}
            partial, full, count_complete, primary_resolved, primary_n = 0, 0, 0, 0, 0
            covariances, point_rows = [], {}
            saved = evaluation['summaries'][mode][arm]
            saved_rows = {r['case_id']: r for r in saved['rows']}
            for row in pred['rows']:
                sid = row['case_id']; truth = labels[sid]; result = row['modes'][mode]['arms'][arm]
                points, targets = result['final_points_px'], truth['points_px']
                require(len(points) == result['final_detection_count'], 'Published point count differs')
                matched = counts(points, targets)
                point_rows[sid] = matched
                require(matched == saved_rows[sid]['point_counts'], f'Per-image independent recount differs: {sid}/{mode}/{arm}')
                for k, v in matched.items(): total[k] += v
                complete = matched['FP'] == matched['FN'] == 0
                incomplete = matched['TP'] > 0 and matched['FP'] == 0 and matched['FN'] > 0
                partial += incomplete; full += complete; count_complete += len(points) == len(targets)
                require(saved_rows[sid]['resolved'] == complete and saved_rows[sid]['correct_partial'] == incomplete,
                        'Completeness conflated with false localization')
                if truth['kind'] == 'pair' and truth['nominal_separation_px'] in (2.75, 3.5):
                    primary_n += 1
                    primary_resolved += complete
                    error = pair_error(result, targets)
                    if error is not None: covariances.append(error)
            require(total == {k: saved['points'][k] for k in total}
                    and partial == saved['correct_partial_images'] and full == saved['fully_localized_images']
                    and count_complete == saved['count_complete_images']
                    and primary_n == saved['primary_images'] == 144 and primary_resolved == saved['primary_resolved_images'],
                    'Aggregate point/completeness recount differs')
            cov = saved['primary_covariance']
            require(cov['n'] == len(covariances), 'Conditional covariance denominator differs')
            if covariances:
                require(cov['coverage95'] == sum(r['nees4'] <= Q95 for r in covariances)/len(covariances)
                        and cov['coverage90'] == sum(r['nees4'] <= Q90 for r in covariances)/len(covariances),
                        'Full-covariance coverage recount differs')
            recounted[mode][arm] = {'points': total, 'correct_partial_images': partial, 'fully_localized_images': full,
                                    'primary_resolved_images': primary_resolved, 'count_complete_images': count_complete,
                                    'point_rows': point_rows}
    regressions, changed_counts = [], []
    before = recounted['natural']['legacy_refinement_policy']['point_rows']
    after = recounted['natural']['preserve_measurements_policy']['point_rows']
    for sid in before:
        if after[sid]['TP'] < before[sid]['TP'] or after[sid]['FP'] > before[sid]['FP']: regressions.append(sid)
    for row in pred['rows']:
        a, b = (row['modes']['natural']['arms'][arm] for arm in ('legacy_refinement_policy', 'preserve_measurements_policy'))
        if a['final_detection_count'] != b['final_detection_count']: changed_counts.append(row['case_id'])
    require(regressions == evaluation['natural_point_regressions'] and changed_counts == evaluation['changed_natural_counts'],
            'Per-image preservation check differs')
    expected_decision = 'PASS_PRESERVE_MEASUREMENTS_SYNTHETIC_GATE' if all(evaluation['checks'].values()) else 'STOP_PRESERVE_MEASUREMENTS_V1'
    require(evaluation['decision'] == expected_decision
            and set(evaluation['failed_checks']) == {k for k, v in evaluation['checks'].items() if not v}, 'Gate decision differs')
    return {'status': 'PASS_INDEPENDENT_POINT_COMPLETENESS_AND_COVARIANCE_RECOUNT',
            'cases': 488, 'point_matching': 'stdlib_bitmask_maximum_matching',
            'covariance': 'stdlib_gaussian_elimination_on_full_4x4', 'decision': evaluation['decision'],
            'evaluation_sha256': digest(RUN / 'evaluation.json'),
            'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__).resolve(),
                              ROOT / 'reports/verify_psf_guarded_study_20261203.py')},
            'model_runs': 0, 'project_truth_access': False, 'image_arrays_loaded': 0, 'summaries': recounted}


if __name__ == '__main__':
    report = audit()
    payload = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    if len(sys.argv) == 1:
        with OUT.open('xb') as stream: stream.write(payload)
    else:
        require(sys.argv[1:] == ['verify'] and OUT.read_bytes() == payload, 'Independent recount replay differs')
    print(json.dumps({'status': report['status'], 'decision': report['decision'], 'sha256': sha256(payload).hexdigest()}, ensure_ascii=False))
