"""Independently recount the covariance scale sweep and its intervention."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_sweep_synthetic_v1'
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


def close(a, b, tol=3e-12):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def summary(rows):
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


def expected_transition_mask(case):
    frames = case['refined_frames']
    sources = case['measurement_sources']
    require(len(frames) == len(sources),
            'Public source rows do not cover every frame')
    supported = []
    for frame, source in zip(frames, sources, strict=True):
        require(source['frame'] == frame['frame']
                and type(source['pair_fit_supported']) is bool,
                'Public support record does not match its observation frame')
        supported.append(source['pair_fit_supported'])
    return [
        supported[index] and (
            (index > 0 and supported[index - 1] != supported[index])
            or (index + 1 < len(supported)
                and supported[index + 1] != supported[index]))
        for index in range(len(supported))
    ]


def verify_augmented(case, prediction, expected_scale):
    baseline = case['baseline_frames']
    refined = case['refined_frames']
    augmented = prediction['tracking_frames']
    receipts = prediction['covariance_intervention']
    mask = expected_transition_mask(case)
    require(prediction['source'] == 'refined'
            and prediction['scale'] == expected_scale,
            'Scale arm source or registered scale differs')
    require(len(baseline) == len(refined) == len(augmented) == len(receipts)
            == len(mask), 'Frame count changed')
    changed, applied_frames, max_delta = 0, [], 0.0
    for old_frame, new_frame, out_frame, receipt, apply in zip(
            baseline, refined, augmented, receipts, mask, strict=True):
        metadata = lambda frame: {key: value for key, value in frame.items()
                                  if key != 'peaks'}
        require(metadata(old_frame) == metadata(new_frame) == metadata(out_frame),
                'Frame metadata changed')
        require(receipt['frame'] == new_frame['frame']
                and receipt['transition_applied'] is apply,
                'Frame transition receipt differs')
        require(len(old_frame['peaks']) == len(new_frame['peaks'])
                == len(out_frame['peaks']) == len(receipt['peaks']),
                'Detection slot count changed')
        if apply:
            applied_frames.append(new_frame['frame'])
        for slot, (old_peak, new_peak, out_peak, row) in enumerate(zip(
                old_frame['peaks'], new_frame['peaks'], out_frame['peaks'],
                receipt['peaks'], strict=True)):
            require(row['peak'] == slot, 'Detection slot receipt changed')
            nonlocation = lambda peak: {key: value for key, value in peak.items()
                                        if key != 'location'}
            require(nonlocation(old_peak) == nonlocation(new_peak)
                    == nonlocation(out_peak), 'Peak provenance changed')
            old_location = old_peak.get('location')
            new_location = new_peak.get('location')
            out_location = out_peak.get('location')
            has_location = isinstance(new_location, dict)
            require(isinstance(old_location, dict) == has_location
                    == isinstance(out_location, dict),
                    'Location presence changed')
            if not has_location:
                require(old_peak == new_peak == out_peak
                        and row['transition_applied'] is False
                        and row['delta_xy_px'] is None
                        and row['added_covariance_px2'] is None,
                        'Locationless detection was modified')
                continue

            dx = float(new_location['u']) - float(old_location['u'])
            dy = float(new_location['v']) - float(old_location['v'])
            require(close(row['delta_xy_px'][0], dx)
                    and close(row['delta_xy_px'][1], dy),
                    'Recorded stream disagreement differs')
            max_delta = max(max_delta, math.hypot(dx, dy))
            require(out_location['u'] == new_location['u']
                    and out_location['v'] == new_location['v'],
                    'Mean position changed')
            if not apply:
                require(row['transition_applied'] is False
                        and row['added_covariance_px2'] is None
                        and out_peak == new_peak,
                        'Stable or fallback-side measurement changed')
                continue

            require(row['transition_applied'] is True
                    and row['scale'] == expected_scale,
                    'Detection intervention receipt has the wrong scale')
            covariance = new_location['covariance_px2']
            expected_add = (
                (expected_scale * dx * dx, expected_scale * dx * dy),
                (expected_scale * dy * dx, expected_scale * dy * dy),
            )
            output_covariance = out_location['covariance_px2']
            receipt_add = row['added_covariance_px2']
            for i in range(2):
                for j in range(2):
                    require(close(receipt_add[i][j], expected_add[i][j]),
                            'Receipt outer product differs')
                    require(close(output_covariance[i][j],
                                  float(covariance[i][j]) + expected_add[i][j]),
                            'Covariance does not match the registered scale')
            require(close(output_covariance[0][1], output_covariance[1][0])
                    and output_covariance[0][0] > 0
                    and output_covariance[1][1] > 0
                    and output_covariance[0][0] * output_covariance[1][1]
                    - output_covariance[0][1] * output_covariance[1][0] > 0,
                    'Output marginal covariance is not positive definite')
            require(out_location['residual_rms_adu']
                    == new_location['residual_rms_adu'],
                    'Residual provenance changed')
            for field in ('bearing', 'tangent_basis', 'covariance_tangent_rad2'):
                require(field in out_location,
                        f'Derived measurement field is missing: {field}')
            changed += int(output_covariance != covariance)
    return changed, applied_frames, max_delta


def main():
    sys.path.insert(0, str(ROOT / 'reports'))
    from verify_v4_psf_temporal_guard_study_20261203 import recount

    registration, generation, lock = (
        read(OUT / name) for name in
        ('registration.json', 'generation.json', 'prediction_lock.json'))
    require(registration['kind']
            == 'prospective_transition_conditioned_disagreement_covariance_scale_sweep_v1'
            and registration['cases'] == 128,
            'Unexpected registered study')
    require(registration['arms'] == list(ARMS)
            and registration['scale_by_arm'] == SCALE_ARMS
            and registration['transition_groups_for_primary_comparison']
            == list(TRANSITION_GROUPS),
            'Registered scale plan differs from the independent verifier')
    for name, expected in registration['source_sha256'].items():
        require(digest(ROOT / name) == expected,
                f'Frozen source changed: {name}')
    require(generation['registration_sha256'] == lock['registration_sha256']
            == digest(OUT / 'registration.json'),
            'Registration binding differs')
    require(generation['cases'] == 128
            and generation['unique_public_sequences'] == 128
            and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == generation['public_sha256']
            == digest(OUT / 'public/sequences.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'),
            'Generation or prediction lock differs')
    require(generation['labels_sha256'] == digest(OUT / 'labels/sequences.json'),
            'Artificial labels changed')
    require((OUT / 'predictions.json').read_bytes()
            == (OUT / 'predictions_replay.json').read_bytes(),
            'Prediction replay differs byte for byte')
    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256']
            == digest(OUT / 'prediction_lock.json')
            and evaluation_lock['labels_sha256']
            == digest(OUT / 'labels/sequences.json'),
            'Evaluation lock differs')

    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    prediction_document = read(OUT / 'predictions.json')
    predictions = prediction_document['cases']
    evaluation = read(OUT / 'evaluation.json')
    original_rows = {row['id']: row for row in evaluation['rows']}
    require(len(public) == len(labels) == len(predictions) == 128
            and prediction_document['arms'] == list(ARMS)
            and prediction_document['scale_by_arm'] == SCALE_ARMS
            and not prediction_document['labels_opened']
            and not prediction_document['project_images_used'],
            'Prediction boundary or denominator differs')

    rows, applied_frames, max_delta, strict_count = [], [], 0.0, 0
    changed_by_arm = {arm: 0 for arm in SCALE_ARMS}
    for case in public:
        case_id = case['id']
        prediction = predictions[case_id]
        row = {'id': case_id, 'group': case['group']}
        for arm in ('baseline', 'refined'):
            row[arm] = recount(case, labels[case_id], prediction[arm])
        for source in ('baseline', 'refined'):
            strict_count += sum(len(frame['peaks'])
                                for frame in case[f'{source}_frames'])
        for arm, scale in SCALE_ARMS.items():
            changed, frames, disagreement = verify_augmented(
                case, prediction[arm], scale)
            changed_by_arm[arm] += changed
            applied_frames.extend((case_id, frame) for frame in frames)
            max_delta = max(max_delta, disagreement)
            strict_count += sum(len(frame['peaks'])
                                for frame in prediction[arm]['tracking_frames'])
            row[arm] = recount(case, labels[case_id], prediction[arm])
        for arm in ARMS:
            for key, value in row[arm].items():
                require(original_rows[case_id][arm][key] == value,
                        f'Independent metric differs: {case_id}/{arm}/{key}')
        for arm in SCALE_ARMS:
            require(row['refined']['point_counts'] == row[arm]['point_counts'],
                    f'Point metrics changed under covariance-only arm: {case_id}/{arm}')
        rows.append(row)

    totals = summary(rows)
    transition_rows = [row for row in rows
                       if row['group'] in TRANSITION_GROUPS]
    transition_totals = summary(transition_rows)
    require(totals == evaluation['totals']
            and transition_totals == evaluation['transition_group_totals'],
            'Independent aggregate differs')
    require(evaluation['arms'] == list(ARMS)
            and evaluation['scale_by_arm'] == SCALE_ARMS
            and evaluation['transition_groups'] == list(TRANSITION_GROUPS)
            and evaluation['project_metrics_updated'] is False
            and evaluation['association_solver_runs'] == 0,
            'Evaluation provenance differs')

    per_scale = {}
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
                totals[arm]['point_counts'] == totals['refined']['point_counts']),
            'strict_identity_gain_on_transition_groups': (
                transition_totals[arm]['pure_complete_identities']
                > transition_totals['refined']['pure_complete_identities']),
            'no_per_case_pure_complete_losses': not pure_losses,
            'no_per_case_association_fp_increase': not fp_increases,
            'no_per_case_association_fn_increase': not fn_increases,
            'no_per_case_impure_track_increase': not impure_increases,
            'byte_identical_prediction_replay': True,
        }
        observed = evaluation['scale_results'][arm]
        require(gates == observed['gates']
                and all(gates.values()) == observed['numerical_gate_passed'],
                f'Independent gate differs: {arm}')
        require(pure_losses == observed['per_case_pure_complete_losses']
                and fp_increases == observed['per_case_association_fp_increases']
                and fn_increases == observed['per_case_association_fn_increases']
                and impure_increases == observed['per_case_impure_track_increases'],
                f'Independent failure attribution differs: {arm}')
        per_scale[arm] = {
            'scale': SCALE_ARMS[arm],
            'changed_covariances_checked': changed_by_arm[arm],
            'totals': totals[arm],
            'transition_group_totals': transition_totals[arm],
            'gates': gates,
            'numerical_gate_passed': all(gates.values()),
        }

    require(strict_count == prediction_document['strict_measurements_checked'],
            'Strict measurement denominator differs')
    resources = [read(OUT / name) for name in (
        'predictions.resources.json', 'predictions_replay.resources.json')]
    for resource in resources:
        require(resource['address_space_limits'] == [2**31, 2**31]
                and set(resource['threads']) == {1}
                and resource['max_case_s']
                <= registration['resource_limits']['case_budget_s']
                and resource['peak_rss_bytes']
                < registration['resource_limits']['address_space_bytes'],
                'Resource budget differs')

    result = {
        'kind': 'independent_transition_conditioned_covariance_scale_review_v1',
        'all_checks_passed': True,
        'cases': len(rows),
        'transition_frames_checked': len(applied_frames),
        'changed_covariances_by_arm': changed_by_arm,
        'max_transition_disagreement_px': max_delta,
        'exact_prediction_replay': True,
        'all_rows_and_aggregates_recounted': True,
        'transition_groups': list(TRANSITION_GROUPS),
        'totals': totals,
        'transition_group_totals': transition_totals,
        'scale_results': per_scale,
        'any_scale_passed_all_numerical_gates': any(
            result['numerical_gate_passed'] for result in per_scale.values()),
        'project_metrics_updated': False,
        'association_solver_runs': 0,
        'registration_sha256': digest(OUT / 'registration.json'),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
    }
    output = OUT / 'independent_review.json'
    with output.open('xb') as stream:
        stream.write((json.dumps(result, sort_keys=True, indent=2,
                                 ensure_ascii=False, allow_nan=False) + '\n').encode())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
