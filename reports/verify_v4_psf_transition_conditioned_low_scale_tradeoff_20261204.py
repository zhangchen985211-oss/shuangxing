"""Independent metric, covariance, and calibration recount for low scales."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_low_scale_tradeoff_synthetic_v1'
SCREEN = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_confirmation_synthetic_v1'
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
CHI2_2D = {'coverage_68_27': 2.29574892890,
           'coverage_95': 5.99146454711}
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


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def totals(rows):
    result = {}
    for arm in ARMS:
        metrics = {}
        for key in ('point_counts', 'association_counts'):
            counts = {name: sum(row[arm][key][name] for row in rows)
                      for name in ('TP', 'FP', 'FN')}
            counts['precision'] = (
                counts['TP'] / (counts['TP'] + counts['FP'])
                if counts['TP'] + counts['FP'] else None)
            counts['recall'] = (
                counts['TP'] / (counts['TP'] + counts['FN'])
                if counts['TP'] + counts['FN'] else None)
            metrics[key] = counts
        metrics.update(
            pure_complete_identities=sum(
                len(row[arm]['pure_complete_identity_ids']) for row in rows),
            eligible_tracks=sum(row[arm]['eligible_tracks'] for row in rows),
            impure_eligible_tracks=sum(
                row[arm]['impure_eligible_tracks'] for row in rows),
            identity_switches_eligible=sum(
                row[arm]['identity_switches_eligible'] for row in rows),
        )
        result[arm] = metrics
    return result


def transition_mask(case):
    support = [row['pair_fit_supported'] for row in case['measurement_sources']]
    require(len(support) == len(case['refined_frames'])
            and all(type(value) is bool for value in support),
            'Public support status does not cover all frames')
    return [support[index] and (
        (index > 0 and support[index - 1] != support[index])
        or (index + 1 < len(support) and support[index + 1] != support[index]))
        for index in range(len(support))]


def calibration_stats(public, labels, predictions, arm):
    values, per_case = [], set()
    for case in public:
        label = labels[case['id']]
        truth = {
            frame['frame']: {point['identity']: point['xy']
                             for point in frame['points']}
            for frame in label['truth_frames']
        }
        origins = label['origins']['refined']
        mask = transition_mask(case)
        anchor_frames = predictions[case['id']]['transition_scale_025']['tracking_frames']
        for index, (frame, origin_row, apply) in enumerate(zip(
                case['refined_frames'], origins, mask, strict=True)):
            if not apply:
                continue
            output_frame = (frame if arm == 'refined' else
                            predictions[case['id']][arm]['tracking_frames'][index])
            anchor_frame = anchor_frames[index]
            for slot, identity in enumerate(origin_row):
                if identity is None:
                    continue
                refined_location = frame['peaks'][slot].get('location')
                anchor_location = anchor_frame['peaks'][slot].get('location')
                output_location = output_frame['peaks'][slot].get('location')
                if not all(isinstance(location, dict) for location in
                           (refined_location, anchor_location, output_location)):
                    continue
                if (anchor_location['covariance_px2']
                        == refined_location['covariance_px2']):
                    continue
                xy = truth[frame['frame']][identity]
                dx = float(refined_location['u']) - float(xy[0])
                dy = float(refined_location['v']) - float(xy[1])
                covariance = output_location['covariance_px2']
                a, b = float(covariance[0][0]), float(covariance[0][1])
                d = float(covariance[1][1])
                determinant = a * d - b * b
                require(a > 0 and d > 0 and determinant > 0,
                        'Calibration covariance is not positive definite')
                q = (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / determinant
                nll = math.log(2 * math.pi) + 0.5 * math.log(determinant) + 0.5 * q
                values.append((q, nll))
                per_case.add(case['id'])
    require(values, 'Calibration population is empty')
    return {
        'measurements': len(values),
        'cases_with_measurements': len(per_case),
        'mean_mahalanobis2': sum(q for q, _ in values) / len(values),
        'mean_gaussian_nll': sum(nll for _, nll in values) / len(values),
        'coverage_68_27': sum(q <= CHI2_2D['coverage_68_27'] for q, _ in values)
        / len(values),
        'coverage_95': sum(q <= CHI2_2D['coverage_95'] for q, _ in values)
        / len(values),
    }


def main():
    sys.path.insert(0, str(ROOT / 'reports'))
    from verify_v4_psf_temporal_guard_study_20261203 import recount
    from verify_v4_psf_transition_conditioned_scale_sweep_20261204 import verify_augmented

    registration, generation, lock = (
        read(OUT / filename) for filename in
        ('registration.json', 'generation.json', 'prediction_lock.json'))
    require(registration['kind']
            == 'prospective_transition_covariance_low_scale_calibration_tradeoff_v1'
            and registration['cases'] == 128
            and registration['arms'] == list(ARMS)
            and registration['scale_by_arm'] == SCALE_ARMS
            and registration['transition_groups_for_primary_comparison']
            == list(TRANSITION_GROUPS)
            and registration['calibration_rule'] == CALIBRATION,
            'Unexpected low-scale tradeoff registration')
    require(registration['screen_registration_sha256']
            == digest(SCREEN / 'registration.json')
            and registration['exploratory_calibration_review_sha256']
            == digest(SCREEN / 'calibration_exploratory_review.json'),
            'Low-scale study is detached from its registered motivation')
    for relative, expected in registration['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen study input changed: {relative}')
    require(generation['registration_sha256'] == lock['registration_sha256']
            == digest(OUT / 'registration.json')
            and generation['cases'] == generation['unique_public_sequences'] == 128
            and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == generation['public_sha256']
            == digest(OUT / 'public/sequences.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'),
            'Generation or prediction lock differs')
    require(generation['labels_sha256'] == digest(OUT / 'labels/sequences.json')
            and (OUT / 'predictions.json').read_bytes()
            == (OUT / 'predictions_replay.json').read_bytes(),
            'Synthetic labels or exact replay differ')
    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256']
            == digest(OUT / 'prediction_lock.json')
            and evaluation_lock['labels_sha256']
            == digest(OUT / 'labels/sequences.json')
            and evaluation_lock['screen_calibration_review_sha256']
            == digest(SCREEN / 'calibration_exploratory_review.json'),
            'Evaluation lock differs')

    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    prediction_doc = read(OUT / 'predictions.json')
    predictions = prediction_doc['cases']
    evaluation = read(OUT / 'evaluation.json')
    original_rows = {row['id']: row for row in evaluation['rows']}
    require(len(public) == len(labels) == len(predictions) == 128
            and prediction_doc['arms'] == list(ARMS)
            and prediction_doc['scale_by_arm'] == SCALE_ARMS
            and not prediction_doc['labels_opened']
            and not prediction_doc['project_images_used'],
            'Prediction boundary or sample count differs')

    rows, changed, applied, strict_count = [], {arm: 0 for arm in SCALE_ARMS}, [], 0
    max_disagreement = 0.0
    for case in public:
        case_id = case['id']
        pred = predictions[case_id]
        row = {'id': case_id, 'group': case['group']}
        for arm in ('baseline', 'refined'):
            row[arm] = recount(case, labels[case_id], pred[arm])
        for source in ('baseline', 'refined'):
            strict_count += sum(len(frame['peaks'])
                                for frame in case[f'{source}_frames'])
        for arm, scale in SCALE_ARMS.items():
            count, frames, disagreement = verify_augmented(case, pred[arm], scale)
            changed[arm] += count
            applied.extend((case_id, frame) for frame in frames)
            max_disagreement = max(max_disagreement, disagreement)
            strict_count += sum(len(frame['peaks'])
                                for frame in pred[arm]['tracking_frames'])
            row[arm] = recount(case, labels[case_id], pred[arm])
        for arm in ARMS:
            for key, value in row[arm].items():
                require(original_rows[case_id][arm][key] == value,
                        f'Independent tracking recount differs: {case_id}/{arm}/{key}')
        for arm in SCALE_ARMS:
            require(row['refined']['point_counts'] == row[arm]['point_counts'],
                    f'Point metric changed: {case_id}/{arm}')
        rows.append(row)

    aggregate = totals(rows)
    transition_rows = [row for row in rows
                       if row['group'] in TRANSITION_GROUPS]
    transition_aggregate = totals(transition_rows)
    require(aggregate == evaluation['totals']
            and transition_aggregate == evaluation['transition_group_totals'],
            'Independent tracking aggregates differ')
    require(evaluation['arms'] == list(ARMS)
            and evaluation['scale_by_arm'] == SCALE_ARMS
            and evaluation['transition_groups'] == list(TRANSITION_GROUPS)
            and evaluation['project_metrics_updated'] is False
            and evaluation['association_solver_runs'] == 0,
            'Evaluation provenance differs')

    tracking_results, calibration_results, combined = {}, {}, {}
    refined_calibration = calibration_stats(public, labels, predictions, 'refined')
    require(evaluation['calibration_population']['refined_reference']
            == refined_calibration,
            'Independent refined calibration reference differs')
    for arm in SCALE_ARMS:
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
                aggregate[arm]['point_counts'] == aggregate['refined']['point_counts']),
            'strict_identity_gain_on_transition_groups': (
                transition_aggregate[arm]['pure_complete_identities']
                > transition_aggregate['refined']['pure_complete_identities']),
            'no_per_case_pure_complete_losses': not pure_losses,
            'no_per_case_association_fp_increase': not fp_increases,
            'no_per_case_association_fn_increase': not fn_increases,
            'no_per_case_impure_track_increase': not impure_increases,
            'byte_identical_prediction_replay': True,
        }
        observed = evaluation['tracking_results'][arm]
        require(gates == observed['gates']
                and all(gates.values()) == observed['numerical_gate_passed'],
                f'Independent tracking gates differ: {arm}')
        require(pure_losses == observed['per_case_pure_complete_losses']
                and fp_increases == observed['per_case_association_fp_increases']
                and fn_increases == observed['per_case_association_fn_increases']
                and impure_increases == observed['per_case_impure_track_increases'],
                f'Independent regression attribution differs: {arm}')
        tracking_results[arm] = {'gates': gates,
                                 'numerical_gate_passed': all(gates.values())}

        stats = calibration_stats(public, labels, predictions, arm)
        require(stats['measurements'] == refined_calibration['measurements'],
                f'Calibration sample changed for {arm}')
        nll_delta = stats['mean_gaussian_nll'] - refined_calibration['mean_gaussian_nll']
        calibration_gates = {
            'gaussian_nll_noninferior': nll_delta <= 0.10,
            'coverage_68_27_within_tolerance': abs(stats['coverage_68_27'] - 0.6827) <= 0.06,
            'coverage_95_within_tolerance': abs(stats['coverage_95'] - 0.95) <= 0.03,
        }
        observed_cal = evaluation['calibration_results'][arm]
        require(stats == {key: observed_cal[key] for key in stats},
                f'Independent calibration metric differs: {arm}')
        require(nll_delta == observed_cal['nll_delta_vs_refined']
                and calibration_gates == observed_cal['gates']
                and all(calibration_gates.values())
                == observed_cal['calibration_gate_passed'],
                f'Independent calibration gates differ: {arm}')
        calibration_results[arm] = {
            **stats,
            'nll_delta_vs_refined': nll_delta,
            'gates': calibration_gates,
            'calibration_gate_passed': all(calibration_gates.values()),
        }
        combined[arm] = {
            'tracking_gate_passed': all(gates.values()),
            'calibration_gate_passed': all(calibration_gates.values()),
            'all_gates_passed': all(gates.values()) and all(calibration_gates.values()),
        }

    candidates = [arm for arm in SCALE_ARMS if combined[arm]['all_gates_passed']]
    provisional = min(candidates, key=lambda arm: SCALE_ARMS[arm]) if candidates else None
    require(combined == evaluation['combined_gate_results']
            and provisional == evaluation['provisional_smallest_passing_scale'],
            'Combined scale selection rule differs')
    require(strict_count == prediction_doc['strict_measurements_checked'],
            'Strict measurement denominator differs')
    resources = [read(OUT / filename) for filename in (
        'predictions.resources.json', 'predictions_replay.resources.json')]
    for item in resources:
        require(item['address_space_limits'] == [2**31, 2**31]
                and set(item['threads']) == {1}
                and item['max_case_s'] <= registration['resource_limits']['case_budget_s']
                and item['peak_rss_bytes']
                < registration['resource_limits']['address_space_bytes'],
                'Resource budget differs')

    result = {
        'kind': 'independent_transition_low_scale_calibration_tradeoff_review_v1',
        'all_checks_passed': True,
        'cases': len(rows),
        'transition_frames_checked': len(applied),
        'changed_covariances_by_arm': changed,
        'max_transition_disagreement_px': max_disagreement,
        'exact_prediction_replay': True,
        'all_tracking_rows_and_aggregates_recounted': True,
        'calibration_rows_and_aggregates_recounted': True,
        'transition_groups': list(TRANSITION_GROUPS),
        'totals': aggregate,
        'transition_group_totals': transition_aggregate,
        'refined_calibration': refined_calibration,
        'tracking_results': tracking_results,
        'calibration_results': calibration_results,
        'combined_gate_results': combined,
        'provisional_smallest_passing_scale': provisional,
        'screen_registration_sha256': digest(SCREEN / 'registration.json'),
        'screen_calibration_review_sha256': digest(
            SCREEN / 'calibration_exploratory_review.json'),
        'project_metrics_updated': False,
        'association_solver_runs': 0,
        'registration_sha256': digest(OUT / 'registration.json'),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
    }
    with (OUT / 'independent_review.json').open('xb') as stream:
        stream.write((json.dumps(result, sort_keys=True, indent=2,
                                 ensure_ascii=False, allow_nan=False) + '\n').encode())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
