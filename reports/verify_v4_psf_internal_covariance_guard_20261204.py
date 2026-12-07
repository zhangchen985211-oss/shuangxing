"""Independently verify the fixed-scale whole-window ambiguity guard."""

from hashlib import sha256
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_guard_synthetic_v1'
PARENT = ROOT / 'runs/20261204_v4_psf_internal_filter_covariance_confirmation_synthetic_v1'
GATE_ARM = 'ambiguity_guard_scale_010'
ARMS = ('baseline', 'refined', GATE_ARM)
EFFECTIVE_SCALE = 0.10
TRANSITION_GROUPS = (
    'supported_to_fallback', 'fallback_to_supported',
    'supported_fallback_supported', 'alternating_support',
    'irregular_timestamps',
)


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


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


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


def regression_lists(rows):
    losses = [
        {'id': row['id'], 'lost': sorted(
            set(row['refined']['pure_complete_identity_ids'])
            - set(row[GATE_ARM]['pure_complete_identity_ids']))}
        for row in rows
        if set(row['refined']['pure_complete_identity_ids'])
        - set(row[GATE_ARM]['pure_complete_identity_ids'])]
    fp = [
        {'id': row['id'], 'increase': row[GATE_ARM]['association_counts']['FP']
         - row['refined']['association_counts']['FP']}
        for row in rows
        if row[GATE_ARM]['association_counts']['FP']
        > row['refined']['association_counts']['FP']]
    fn = [
        {'id': row['id'], 'increase': row[GATE_ARM]['association_counts']['FN']
         - row['refined']['association_counts']['FN']}
        for row in rows
        if row[GATE_ARM]['association_counts']['FN']
        > row['refined']['association_counts']['FN']]
    impure = [
        {'id': row['id'], 'increase': row[GATE_ARM]['impure_eligible_tracks']
         - row['refined']['impure_eligible_tracks']}
        for row in rows
        if row[GATE_ARM]['impure_eligible_tracks']
        > row['refined']['impure_eligible_tracks']]
    return losses, fp, fn, impure


def bootstrap(evaluation, plan):
    by_group = {
        group: [row for row in evaluation['rows'] if row['group'] == group]
        for group in plan['groups']}
    require(all(len(rows) == 8 for rows in by_group.values()),
            'Unexpected transition-group sample size')
    rng = random.Random(plan['seed'])
    differences = []
    for _ in range(plan['replicates']):
        sampled = [rng.choice(by_group[group]) for group in plan['groups']
                   for _ in range(len(by_group[group]))]
        recalls = {}
        for arm in ('refined', GATE_ARM):
            tp = sum(row[arm]['association_counts']['TP'] for row in sampled)
            fn = sum(row[arm]['association_counts']['FN'] for row in sampled)
            recalls[arm] = tp / (tp + fn)
        differences.append(recalls[GATE_ARM] - recalls['refined'])
    ordered = sorted(differences)

    def quantile(probability):
        position = (len(ordered) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    point = evaluation['transition_group_totals']
    candidate = point[GATE_ARM]['association_counts']
    refined = point['refined']['association_counts']
    estimate = candidate['TP'] / (candidate['TP'] + candidate['FN']) \
        - refined['TP'] / (refined['TP'] + refined['FN'])
    interval = [quantile(0.025), quantile(0.975)]
    return {
        'kind': 'stratified_case_cluster_bootstrap_guard_confirmation_v1',
        'estimand': plan['estimand'], 'sampling_unit': plan['sampling_unit'],
        'groups': plan['groups'], 'replicates': plan['replicates'],
        'seed': plan['seed'], 'point_estimate': estimate,
        'confidence_interval_95_percentile': interval,
        'lower_bound_above_zero': interval[0] > 0,
    }


def main():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import run_v4_psf_internal_covariance_guard_20261204 as runner
    import v4_psf_internal_filter_covariance_guard_fixtures_20261204 as fixtures
    from v4_psf_internal_covariance_ambiguity_guard_20261204 import track_camera_window_guard
    from v4_psf_temporal_guard_20261203 import ARMS as TRACKER_ARMS, private_tracker
    from v4_psf_temporal_metrics_20261203 import score_case
    from verify_v4_psf_temporal_guard_study_20261203 import recount
    from verify_v4_psf_transition_conditioned_scale_sweep_20261204 import verify_augmented

    runner.bind_screen()
    registration = read(OUT / 'registration.json')
    require(registration['kind']
            == 'prospective_tracker_internal_covariance_ambiguity_guard_v1'
            and registration['arms'] == list(ARMS)
            and registration['candidate']['arm'] == GATE_ARM,
            'Unexpected guard registration')
    for relative, expected in registration['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen source changed: {relative}')
    for name, expected in registration['parent_artifact_sha256'].items():
        require(digest(PARENT / name) == expected,
                f'Parent evidence changed: {name}')
    require(fixtures.configuration() == registration['fixture_configuration'],
            'Guard fixture configuration changed')

    generation = read(OUT / 'generation.json')
    prediction_lock = read(OUT / 'prediction_lock.json')
    require(generation['registration_sha256'] == prediction_lock['registration_sha256']
            == digest(OUT / 'registration.json')
            and generation['cases'] == generation['unique_public_sequences'] == 128
            and prediction_lock['generation_sha256'] == digest(OUT / 'generation.json')
            and prediction_lock['public_sha256'] == generation['public_sha256']
            == digest(OUT / 'public/sequences.json')
            and prediction_lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and prediction_lock['resources_sha256'] == digest(OUT / 'predictions.resources.json')
            and generation['labels_sha256'] == digest(OUT / 'labels/sequences.json'),
            'Generation or prediction lock differs')
    require((OUT / 'predictions.json').read_bytes()
            == (OUT / 'predictions_replay.json').read_bytes(),
            'Prediction replay differs byte for byte')
    replay = read(OUT / 'prediction_replay.json')
    require(replay['equal'] is True
            and replay['predictions_sha256'] == prediction_lock['predictions_sha256'],
            'Replay receipt differs')

    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256'] == digest(OUT / 'prediction_lock.json')
            and evaluation_lock['labels_sha256'] == digest(OUT / 'labels/sequences.json'),
            'Evaluation lock differs')
    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    prediction_doc = read(OUT / 'predictions.json')
    predictions = prediction_doc['cases']
    evaluation = read(OUT / 'evaluation.json')
    require(len(public) == len(labels) == len(predictions) == 128
            and prediction_doc['arms'] == list(ARMS)
            and prediction_doc['raw_diagnostic_arm'] == registration['raw_diagnostic_arm']
            and prediction_doc['labels_opened'] is False
            and prediction_doc['project_images_used'] is False
            and evaluation['project_metrics_updated'] is False
            and evaluation['association_solver_runs'] == 0,
            'Prediction or scoring boundary differs')

    independent_tracker = private_tracker(TRACKER_ARMS[1])
    cfg = independent_tracker.TrackingConfig()
    rows = []
    for case in public:
        sid = case['id']; prediction = predictions[sid]
        guard_prediction = prediction[GATE_ARM]
        effective = {
            'source': 'refined', 'scale': EFFECTIVE_SCALE,
            'tracking_frames': guard_prediction['effective_filter_frames'],
            'covariance_intervention': guard_prediction['covariance_intervention'],
        }
        verify_augmented(case, effective, EFFECTIVE_SCALE)
        raw = independent_tracker.track_camera(
            effective['tracking_frames'], 5.0, cfg)
        require(raw == guard_prediction['raw_diagnostic_tracking'],
                f'Raw diagnostic replay differs: {sid}')
        refined = independent_tracker.track_camera(case['refined_frames'], 5.0, cfg)
        require(refined == guard_prediction['refined_diagnostic_tracking'],
                f'Refined diagnostic replay differs: {sid}')
        guarded = track_camera_window_guard(
            case['refined_frames'], effective['tracking_frames'], 5.0, cfg,
            independent_tracker)
        require(guarded['tracking'] == guard_prediction['tracking']
                and guarded['selection_receipt']
                == guard_prediction['covariance_guard_receipt'],
                f'Guard replay differs: {sid}')
        row = {'id': sid, 'group': case['group']}
        for arm in ARMS:
            row[arm] = recount(case, labels[sid], prediction[arm])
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
    losses, fp, fn, impure = regression_lists(rows)
    gates = {
        'point_metrics_exactly_unchanged': (
            aggregate[GATE_ARM]['point_counts'] == aggregate['refined']['point_counts']),
        'strict_identity_gain_on_transition_groups': (
            transition_aggregate[GATE_ARM]['pure_complete_identities']
            > transition_aggregate['refined']['pure_complete_identities']),
        'no_per_case_pure_complete_losses': not losses,
        'no_per_case_association_fp_increase': not fp,
        'no_per_case_association_fn_increase': not fn,
        'no_per_case_impure_track_increase': not impure,
        'byte_identical_prediction_replay': True,
    }
    require(aggregate == evaluation['totals']
            and transition_aggregate == evaluation['transition_group_totals']
            and gates == evaluation['tracking_result']['gates']
            and losses == evaluation['tracking_result']['per_case_pure_complete_losses']
            and fp == evaluation['tracking_result']['per_case_association_fp_increases']
            and fn == evaluation['tracking_result']['per_case_association_fn_increases']
            and impure == evaluation['tracking_result']['per_case_impure_track_increases'],
            'Independent aggregate or safety-gate result differs')
    calibration = runner.screen.calibration_stats(public, labels)
    require(evaluation['marginal_measurement_calibration']['refined'] == calibration
            and evaluation['marginal_measurement_calibration'][GATE_ARM] == calibration,
            'Independent measurement calibration differs')
    public_by_id = {case['id']: case for case in public}
    observed_events = {
        arm: runner.screen.event_counts(public_by_id, predictions, rows, arm)
        for arm in ARMS}
    require(evaluation['event_counts_by_group'] == observed_events,
            'Independent event counts differ')
    resources = read(OUT / 'predictions.resources.json')
    require(resources['address_space_limits'] == [2**31, 2**31]
            and set(resources['threads']) == {1}
            and resources['max_case_s'] <= registration['resource_limits']['case_budget_s']
            and resources['peak_rss_bytes'] < registration['resource_limits']['address_space_bytes'],
            'Prediction resource limits differ')

    stats = bootstrap(evaluation, registration['confirmation_analysis'])
    stats.update({
        'all_tracking_gates_passed': all(gates.values()),
        'candidate_confirmation_passed': (
            stats['lower_bound_above_zero'] and all(gates.values())),
        'registration_sha256': digest(OUT / 'registration.json'),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
    })
    stats_path = OUT / 'confirmation_statistics.json'
    stats_path.write_bytes(encode(stats))
    review = {
        'kind': 'independent_internal_covariance_ambiguity_guard_review_v1',
        'all_checks_passed': True,
        'cases': len(rows),
        'exact_prediction_replay': True,
        'all_tracking_rows_and_aggregates_recounted': True,
        'all_observation_stream_fingerprints_recounted': True,
        'all_internal_covariance_interventions_recounted': True,
        'raw_candidate_independently_replayed': True,
        'guard_independently_replayed': True,
        'measurement_calibration_recounted': True,
        'event_counts_recounted': True,
        'tracking_gates': gates,
        'totals': aggregate,
        'transition_group_totals': transition_aggregate,
        'measurement_calibration': calibration,
        'confirmation_statistics_sha256': digest(stats_path),
        'confirmation_statistics': stats,
        'registration_sha256': digest(OUT / 'registration.json'),
        'evaluation_sha256': digest(OUT / 'evaluation.json'),
        'project_metrics_updated': False,
        'association_solver_runs': 0,
    }
    (OUT / 'independent_review.json').write_bytes(encode(review))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
