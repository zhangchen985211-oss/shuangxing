"""Independent recount for the tracker-internal covariance screen."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_persistent_fallback_gate_synthetic_v1'
GATE_ARM = 'filter_only_scale_010'
EFFECTIVE_SCALE = 0.10
ARMS = ('baseline', 'refined', GATE_ARM)
TRANSITION_GROUPS = (
    'supported_to_fallback', 'fallback_to_supported',
    'supported_fallback_supported', 'alternating_support',
    'irregular_timestamps',
)
CHI2 = {'coverage_68_27': 2.29574892890,
        'coverage_95': 5.99146454711}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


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
                case['baseline_frames'], case['refined_frames'], origins, mask,
                strict=True):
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
                determinant = a * d - b * b
                require(a > 0 and d > 0 and determinant > 0,
                        'Covariance is not positive definite')
                q = (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / determinant
                nll = math.log(2 * math.pi) + 0.5 * math.log(determinant) + 0.5 * q
                values.append((q, nll))
    require(values, 'Calibration sample is empty')
    return {
        'measurements': len(values),
        'mean_mahalanobis2': sum(q for q, _ in values) / len(values),
        'mean_gaussian_nll': sum(nll for _, nll in values) / len(values),
        'coverage_68_27': sum(q <= CHI2['coverage_68_27'] for q, _ in values)
        / len(values),
        'coverage_95': sum(q <= CHI2['coverage_95'] for q, _ in values)
        / len(values),
    }


def event_counts(public_by_id, predictions, rows, arm):
    result = {}
    row_groups = {row['id']: row['group'] for row in rows}
    for group in sorted({row['group'] for row in rows}):
        counts = Counter()
        for sid in public_by_id:
            if row_groups[sid] != group:
                continue
            for event in predictions[sid][arm]['tracking']['events']:
                key = event['kind']
                if key == 'break':
                    key += ':' + str(event.get('reason'))
                counts[key] += 1
        result[group] = dict(sorted(counts.items()))
    return result


def regression_lists(rows):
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
    return pure_losses, fp_increases, fn_increases, impure_increases


def main():
    sys.path.insert(0, str(ROOT / 'reports'))
    from verify_v4_psf_temporal_guard_study_20261203 import recount
    from verify_v4_psf_transition_conditioned_scale_sweep_20261204 import verify_augmented
    from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker
    import v4_psf_internal_filter_covariance_fixtures_20261204 as fixtures

    reg = read(OUT / 'registration.json')
    require(reg['kind'] == 'prospective_tracker_internal_transition_covariance_screen_v1'
            and reg['cases'] == 128
            and reg['arms'] == list(ARMS)
            and reg['candidate']['arm'] == GATE_ARM
            and reg['candidate']['effective_covariance_scale'] == EFFECTIVE_SCALE
            and reg['candidate']['reported_measurement_covariance_changed'] is False,
            'Unexpected internal-covariance registration')
    base_config = reg['candidate']['tracker_config']
    require(base_config['innovation_gate_d2'] == 9.21,
            'Frozen tracker configuration differs')
    require(fixtures.configuration() == reg['fixture_configuration'],
            'Fixture definition changed')
    for relative, expected in reg['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen study source or parent evidence changed: {relative}')
    for name, expected in reg['parent_artifact_sha256'].items():
        require(digest(PARENT / name) == expected,
                f'Parent evidence hash differs: {name}')

    generation, lock = (read(OUT / name) for name in
                        ('generation.json', 'prediction_lock.json'))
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
            'Synthetic labels or replay differs')
    replay = read(OUT / 'prediction_replay.json')
    require(replay['equal'] is True
            and replay['predictions_sha256'] == lock['predictions_sha256'],
            'Prediction replay receipt differs')
    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256'] == digest(OUT / 'prediction_lock.json')
            and evaluation_lock['labels_sha256'] == digest(OUT / 'labels/sequences.json')
            and evaluation_lock['registration_sha256'] == digest(OUT / 'registration.json'),
            'Evaluation lock differs')

    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    prediction_doc = read(OUT / 'predictions.json')
    predictions = prediction_doc['cases']
    evaluation = read(OUT / 'evaluation.json')
    require(len(public) == len(labels) == len(predictions) == 128
            and evaluation['kind'] == 'internal_covariance_screen_evaluation_v1'
            and evaluation['effective_covariance_scale'] == EFFECTIVE_SCALE
            and prediction_doc['arms'] == list(ARMS)
            and prediction_doc['kind'] == 'internal_covariance_screen_predictions_v1'
            and prediction_doc['effective_covariance_scale'] == EFFECTIVE_SCALE
            and prediction_doc['labels_opened'] is False
            and prediction_doc['project_images_used'] is False
            and evaluation['project_metrics_updated'] is False
            and evaluation['association_solver_runs'] == 0,
            'Prediction or scoring boundary differs')
    public_by_id = {case['id']: case for case in public}
    actual_stream_hashes, rows = {}, []
    independent_tracker = private_tracker(TRACKER_ARMS[1])
    independent_tracker_config = independent_tracker.TrackingConfig()
    for case in public:
        sid = case['id']
        pred = predictions[sid]
        actual_stream_hashes[sid] = {
            source: sha256(encode(case[f'{source}_frames'])).hexdigest()
            for source in ('baseline', 'refined')}
        require(prediction_doc['observation_stream_sha256_by_case'][sid]
                == actual_stream_hashes[sid],
                f'Observation stream fingerprint differs: {sid}')
        require(pred['baseline']['source'] == 'baseline'
                and pred['refined']['source'] == pred[GATE_ARM]['source'] == 'refined',
                f'Prediction stream selection differs: {sid}')
        effective = {
            'source': pred[GATE_ARM]['source'],
            'scale': pred[GATE_ARM]['effective_covariance_scale'],
            'tracking_frames': pred[GATE_ARM]['effective_filter_frames'],
            'covariance_intervention': pred[GATE_ARM]['covariance_intervention'],
        }
        verify_augmented(case, effective, EFFECTIVE_SCALE)
        require(sha256(encode(effective['tracking_frames'])).hexdigest()
                == pred[GATE_ARM]['effective_filter_input_sha256'],
                f'Internal filter-input hash differs: {sid}')
        replayed_internal_tracking = independent_tracker.track_camera(
            effective['tracking_frames'], 5.0, independent_tracker_config)
        require(replayed_internal_tracking == pred[GATE_ARM]['tracking'],
                f'Internal-covariance tracking replay differs: {sid}')
        row = {'id': sid, 'group': case['group']}
        for arm in ARMS:
            row[arm] = recount(case, labels[sid], pred[arm])
            original = next(item for item in evaluation['rows'] if item['id'] == sid)
            for key, value in row[arm].items():
                require(original[arm][key] == value,
                        f'Independent row recount differs: {sid}/{arm}/{key}')
        require(row['refined']['point_counts'] == row[GATE_ARM]['point_counts'],
                f'Point metrics changed: {sid}')
        rows.append(row)

    aggregate = {arm: totals(rows, arm) for arm in ARMS}
    transition_rows = [row for row in rows if row['group'] in TRANSITION_GROUPS]
    transition_aggregate = {arm: totals(transition_rows, arm) for arm in ARMS}
    require(aggregate == evaluation['totals']
            and transition_aggregate == evaluation['transition_group_totals'],
            'Independent aggregate differs')
    pure_losses, fp_increases, fn_increases, impure_increases = regression_lists(rows)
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
    require(gates == evaluation['tracking_result']['gates']
            and all(gates.values()) == evaluation['tracking_result']['all_gates_passed']
            and pure_losses == evaluation['tracking_result']['per_case_pure_complete_losses']
            and fp_increases == evaluation['tracking_result']['per_case_association_fp_increases']
            and fn_increases == evaluation['tracking_result']['per_case_association_fn_increases']
            and impure_increases == evaluation['tracking_result']['per_case_impure_track_increases'],
            'Tracking gate or per-case regression list differs')

    calibration = calibration_stats(public, labels)
    require(evaluation['marginal_measurement_calibration']['refined'] == calibration
            and evaluation['marginal_measurement_calibration'][GATE_ARM] == calibration
            and evaluation['marginal_measurement_calibration']['identical_by_construction'] is True,
            'Independent measurement calibration differs')
    observed_events = {
        arm: event_counts(public_by_id, predictions, rows, arm) for arm in ARMS}
    require(evaluation['event_counts_by_group'] == observed_events,
            'Independent event counts differ')

    resources = read(OUT / 'predictions.resources.json')
    require(resources['address_space_limits'] == [2**31, 2**31]
            and set(resources['threads']) == {1}
            and resources['max_case_s'] <= reg['resource_limits']['case_budget_s']
            and resources['peak_rss_bytes'] < reg['resource_limits']['address_space_bytes'],
            'Prediction resource limits differ')
    result = {
        'kind': 'independent_internal_covariance_screen_review_v1',
        'all_checks_passed': True,
        'cases': len(rows),
        'exact_prediction_replay': True,
        'all_tracking_rows_and_aggregates_recounted': True,
        'all_observation_stream_fingerprints_recounted': True,
        'all_internal_covariance_interventions_recounted': True,
        'candidate_tracking_independently_replayed': True,
        'measurement_calibration_recounted': True,
        'event_counts_recounted': True,
        'tracking_gates': gates,
        'totals': aggregate,
        'transition_group_totals': transition_aggregate,
        'measurement_calibration': calibration,
        'registration_sha256': digest(OUT / 'registration.json'),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
        'project_metrics_updated': False,
        'association_solver_runs': 0,
    }
    review_path = OUT / 'independent_review.json'
    with review_path.open('xb') as stream:
        stream.write(encode(result))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
