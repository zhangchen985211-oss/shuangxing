"""Independent stdlib recount of locked synthetic fallback predictions."""

from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261203_v4_psf_guarded_fallback_synthetic_v1'
OUT = ROOT / 'reports/20261203_psf_guarded_independent_recount.json'
Q90, Q95 = 7.779440339734858, 9.487729036781154


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and not path.is_symlink(), f'Unexpected input {path}')
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def counts(estimate, truth):
    @lru_cache(None)
    def best(index, used):
        if index == len(estimate):
            return 0
        choices = [best(index+1, used)]
        for j, point in enumerate(truth):
            if not used & (1 << j) and math.dist(estimate[index], point) <= .35:
                choices.append(1 + best(index+1, used | (1 << j)))
        return max(choices)
    tp = best(0, 0)
    return {'TP': tp, 'FP': len(estimate)-tp, 'FN': len(truth)-tp}


def nees(error, covariance):
    matrix = [list(row) + [value] for row, value in zip(covariance, error)]
    n = len(error)
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(matrix[j][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        require(abs(matrix[i][i]) > 1e-30, 'Singular saved covariance')
        scale = matrix[i][i]
        matrix[i] = [v / scale for v in matrix[i]]
        for j in range(n):
            if j != i:
                factor = matrix[j][i]
                matrix[j] = [a-factor*b for a, b in zip(matrix[j], matrix[i])]
    return sum(e * matrix[i][-1] for i, e in enumerate(error))


def pair_error(result, points):
    if not result['accepted'] or len(points) != 2:
        return None
    estimate = result['points_px']
    order = min(permutations((0, 1)), key=lambda p: (sum(math.dist(a, points[j])**2 for a, j in zip(estimate, p)), p))
    errors = [[a-b for a, b in zip(estimate[i], points[j])] for i, j in enumerate(order)]
    error = [v for xy in errors for v in xy]
    covariance = result.get('calibrated_joint_center_covariance_px2', result['joint_center_covariance_px2'])
    return {'resolved': max(math.hypot(*xy) for xy in errors) <= .35,
            'nees4': nees(error, covariance)}


def wrong_multi(result, truth):
    estimate = result['final_points_px']
    if len(estimate) < 2:
        return False
    return counts(estimate, truth)['TP'] != len(estimate) or len(estimate) != len(truth)


def audit():
    registration = load(RUN / 'registration.json')
    for relative, expected in {**registration['source_sha256'], **registration['preserve_sha256']}.items():
        require(digest(ROOT / relative) == expected, f'Frozen source/artifact changed: {relative}')
    lock, generation, seal = (load(RUN / p) for p in ('prediction_lock.json', 'generation.json', 'evaluation_lock.json'))
    require(lock['registration_sha256'] == generation['registration_sha256'] == seal['registration_sha256']
            == digest(RUN / 'registration.json')
            and lock['generation_sha256'] == digest(RUN / 'generation.json')
            and seal['prediction_lock_sha256'] == digest(RUN / 'prediction_lock.json')
            and seal['evaluation_sha256'] == digest(RUN / 'evaluation.json')
            and lock['predictions_sha256'] == digest(RUN / 'predictions.json') == digest(RUN / 'predictions_replay.json')
            and lock['config_sha256'] == digest(RUN / 'config.json')
            and lock['public_sha256'] == generation['public_sha256'] == digest(RUN / 'public/validation.npz'),
            'Prediction/generation/evaluation locks or independent pixel replay differ')
    require(digest(RUN / 'labels/validation.json') == generation['labels_sha256'], 'Artificial labels changed')
    prediction, labels, evaluation = (load(RUN / p) for p in ('predictions.json', 'labels/validation.json', 'evaluation.json'))
    require(prediction['label_files_opened'] is False and prediction['project_truth_opened'] is False
            and prediction['config_sha256'] == lock['config_sha256']
            and [r['case_id'] for r in prediction['rows']] == generation['roster'] == list(labels)
            and len(labels) == 488, 'Prediction boundary or denominator differs')
    summaries = {}
    for mode in registration['modes']:
        summaries[mode] = {}
        for arm in registration['arms']:
            primary, total, single_errors, stress_errors, accepted_primary = {}, {'TP': 0, 'FP': 0, 'FN': 0}, 0, 0, []
            pair_count, pair_resolved = 0, 0
            for row in prediction['rows']:
                sid = row['case_id']
                truth, result = labels[sid], row['modes'][mode]['arms'][arm]
                require(result['final_detection_count'] == len(result['final_points_px']), 'Output count differs')
                for name, value in counts(result['final_points_px'], truth['points_px']).items():
                    total[name] += value
                error = pair_error(result, truth['points_px'])
                if truth['kind'] == 'pair':
                    pair_count += 1
                    pair_resolved += bool(error and error['resolved'])
                    if truth['nominal_separation_px'] in (2.75, 3.5):
                        primary[sid] = bool(error and error['resolved'])
                        if error is not None:
                            accepted_primary.append(error)
                elif truth['kind'] == 'single':
                    single_errors += result['final_detection_count'] >= 2
                else:
                    stress_errors += wrong_multi(result, truth['points_px'])
            current = {'primary_images': len(primary), 'primary_resolved_images': sum(primary.values()),
                       'pair_images': pair_count, 'resolved_pair_images': pair_resolved,
                       'single_false_splits': single_errors, 'stress_wrong_multioutputs': stress_errors,
                       'points': total}
            saved = evaluation['summaries'][mode][arm]
            require(all(current[k] == saved[k] for k in current if k != 'points')
                    and current['points'] == {k: saved['points'][k] for k in total}, f'Independent point recount differs: {mode}/{arm}')
            cov = saved['primary_covariance']
            require(cov['n'] == len(accepted_primary), 'Coverage denominator differs')
            if accepted_primary:
                require(cov['coverage95'] == sum(r['nees4'] <= Q95 for r in accepted_primary)/len(accepted_primary)
                        and cov['coverage90'] == sum(r['nees4'] <= Q90 for r in accepted_primary)/len(accepted_primary),
                        'Independent full-covariance coverage recount differs')
            current['primary_outcomes'] = primary
            summaries[mode][arm] = current
        before, after = (summaries[mode][a]['primary_outcomes'] for a in ('legacy_fallback', 'guarded_fallback'))
        saved = evaluation['comparisons'][mode]['primary_vs_control']
        require(saved['gained'] == [s for s in before if not before[s] and after[s]]
                and saved['lost'] == [s for s in before if before[s] and not after[s]], 'Paired primary recount differs')
    for row in prediction['rows']:
        for mode in registration['modes']:
            before, after = (row['modes'][mode]['arms'][a] for a in ('legacy_fallback', 'guarded_fallback'))
            if before['accepted'] and before['fit_path'] == 'new_two_seed_joint_fit':
                require(before == {k: v for k, v in after.items() if k != 'selection'}, 'Accepted original joint fit changed')
    require(evaluation['failed_checks'] == [k for k, v in evaluation['checks'].items() if not v]
            and evaluation['decision'] == ('PASS_SYNTHETIC_FALLBACK_GATE_PENDING_PUBLIC_INTEGRATION'
                if all(evaluation['checks'].values()) else 'STOP_GUARDED_FALLBACK_V1'), 'Recorded decision differs')
    return {'status': 'PASS_INDEPENDENT_STDLIB_POINT_AND_COVARIANCE_RECOUNT',
            'samples': 488, 'prediction_pixel_replay_equal': True, 'point_matcher': 'bitmask_maximum_matching',
            'covariance_check': 'gaussian_elimination_on_saved_full_4x4_covariance',
            'decision': evaluation['decision'], 'failed_checks': evaluation['failed_checks'],
            'project_truth_opened': False, 'image_arrays_loaded': 0, 'fitter_runs': 0,
            'source_sha256': digest(Path(__file__).resolve()), 'evaluation_sha256': digest(RUN / 'evaluation.json'),
            'summaries': summaries}


if __name__ == '__main__':
    report = audit()
    payload = (json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
    if len(sys.argv) == 1:
        with OUT.open('xb') as stream:
            stream.write(payload)
    else:
        require(sys.argv[1:] == ['verify'] and OUT.read_bytes() == payload, 'Independent recount replay differs')
    print(json.dumps({'status': report['status'], 'decision': report['decision'],
                      'sha256': sha256(payload).hexdigest()}, ensure_ascii=False))
