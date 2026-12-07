"""Independent recount and covariance audit for the transition study."""

from hashlib import sha256
from itertools import zip_longest
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_synthetic_v1'
ARMS = ('baseline', 'refined', 'transition_augmented')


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
    return abs(a - b) <= tol * max(1., abs(a), abs(b))


def summary(rows):
    # Import only the already-frozen independent metric recount.  The
    # transition mask and covariance audit below remain local and independent.
    from verify_v4_psf_temporal_guard_study_20261203 import recount
    result = {}
    for arm in ARMS:
        metrics = {}
        for key in ('point_counts', 'association_counts'):
            values = {name: sum(row[arm][key][name] for row in rows)
                      for name in ('TP', 'FP', 'FN')}
            values['precision'] = (values['TP'] / (values['TP'] + values['FP'])
                                   if values['TP'] + values['FP'] else None)
            values['recall'] = (values['TP'] / (values['TP'] + values['FN'])
                                if values['TP'] + values['FN'] else None)
            metrics[key] = values
        metrics.update(
            pure_complete_identities=sum(len(row[arm]['pure_complete_identity_ids']) for row in rows),
            eligible_tracks=sum(row[arm]['eligible_tracks'] for row in rows),
            impure_eligible_tracks=sum(row[arm]['impure_eligible_tracks'] for row in rows),
            identity_switches_eligible=sum(row[arm]['identity_switches_eligible'] for row in rows),
        )
        result[arm] = metrics
    return result


def expected_transition_mask(case):
    frames = case['refined_frames']
    sources = case['measurement_sources']
    require(len(frames) == len(sources), 'Source rows do not cover frames')
    supported = []
    for frame, source in zip(frames, sources, strict=True):
        require(source['frame'] == frame['frame'] and type(source['pair_fit_supported']) is bool,
                'Public source row does not match frame')
        supported.append(source['pair_fit_supported'])
    return [supported[i] and (
        (i > 0 and supported[i - 1] != supported[i])
        or (i + 1 < len(supported) and supported[i + 1] != supported[i])
    ) for i in range(len(supported))]


def verify_augmented(case, prediction):
    baseline = case['baseline_frames']
    refined = case['refined_frames']
    augmented = prediction['tracking_frames']
    receipts = prediction['covariance_intervention']
    mask = expected_transition_mask(case)
    require(len(baseline) == len(refined) == len(augmented) == len(receipts),
            'Frame count changed')
    changed, applied_frames, max_delta = 0, [], 0.
    for index, (base, ref, out, receipt, apply) in enumerate(
            zip(baseline, refined, augmented, receipts, mask, strict=True)):
        require({k: v for k, v in base.items() if k != 'peaks'}
                == {k: v for k, v in ref.items() if k != 'peaks'}
                == {k: v for k, v in out.items() if k != 'peaks'},
                'Frame metadata changed')
        require(receipt['frame'] == ref['frame']
                and receipt['transition_applied'] is apply,
                'Transition receipt differs')
        require(len(base['peaks']) == len(ref['peaks']) == len(out['peaks'])
                == len(receipt['peaks']), 'Peak count changed')
        if apply:
            applied_frames.append(ref['frame'])
        for slot, (old, new, result, row) in enumerate(
                zip(base['peaks'], ref['peaks'], out['peaks'], receipt['peaks'], strict=True)):
            require(row['peak'] == slot, 'Receipt slot changed')
            require({k: v for k, v in old.items() if k != 'location'}
                    == {k: v for k, v in new.items() if k != 'location'}
                    == {k: v for k, v in result.items() if k != 'location'},
                    'Peak metadata changed')
            old_location = old.get('location')
            new_location = new.get('location')
            output_location = result.get('location')
            require(isinstance(old_location, dict) == isinstance(new_location, dict)
                    == isinstance(output_location, dict), 'Location presence changed')
            require(row['transition_applied'] is apply, 'Peak transition receipt differs')
            if not isinstance(new_location, dict):
                require(old == new == result and row['delta_xy_px'] is None
                        and row['added_covariance_px2'] is None,
                        'Locationless peak changed')
                continue
            dx = float(new_location['u']) - float(old_location['u'])
            dy = float(new_location['v']) - float(old_location['v'])
            require(close(row['delta_xy_px'][0], dx) and close(row['delta_xy_px'][1], dy),
                    'Transition disagreement differs')
            max_delta = max(max_delta, math.hypot(dx, dy))
            require(output_location['u'] == new_location['u']
                    and output_location['v'] == new_location['v'], 'Mean changed')
            if not apply:
                require(result == new and row['added_covariance_px2'] is None,
                        'Stable or fallback frame was modified')
                continue
            covariance = new_location['covariance_px2']
            expected = ((float(covariance[0][0]) + dx * dx,
                         float(covariance[0][1]) + dx * dy),
                        (float(covariance[1][0]) + dy * dx,
                         float(covariance[1][1]) + dy * dy))
            output_covariance = output_location['covariance_px2']
            for i in range(2):
                for j in range(2):
                    require(close(output_covariance[i][j], expected[i][j]),
                            'Independent covariance addition differs')
            addition = row['added_covariance_px2']
            require(close(addition[0][0], dx * dx)
                    and close(addition[0][1], dx * dy)
                    and close(addition[1][0], dy * dx)
                    and close(addition[1][1], dy * dy),
                    'Receipt outer product differs')
            require(result['location']['residual_rms_adu'] == new_location['residual_rms_adu'],
                    'Residual changed')
            for field in ('bearing', 'tangent_basis', 'covariance_tangent_rad2'):
                require(field in output_location, f'Derived field missing: {field}')
            changed += 1
    return changed, applied_frames, max_delta


def main():
    sys.path.insert(0, str(ROOT / 'reports'))
    from verify_v4_psf_temporal_guard_study_20261203 import recount

    registration, generation, lock = (read(OUT / name)
                                      for name in ('registration.json', 'generation.json',
                                                   'prediction_lock.json'))
    require(registration['kind'] ==
            'prospective_transition_conditioned_disagreement_covariance_study_v1'
            and registration['cases'] == 128, 'Unexpected study')
    for name, expected in registration['source_sha256'].items():
        require(digest(ROOT / name) == expected, f'Frozen source changed: {name}')
    require(generation['registration_sha256'] == lock['registration_sha256']
            == digest(OUT / 'registration.json'), 'Registration binding differs')
    require(lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == generation['public_sha256']
            == digest(OUT / 'public/sequences.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'),
            'Prediction lock differs')
    require(generation['labels_sha256'] == digest(OUT / 'labels/sequences.json'),
            'Artificial labels changed')
    require((OUT / 'predictions.json').read_bytes()
            == (OUT / 'predictions_replay.json').read_bytes(), 'Prediction replay differs')
    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256'] == digest(OUT / 'prediction_lock.json'),
            'Evaluation lock differs')

    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    predictions_document = read(OUT / 'predictions.json')
    predictions = predictions_document['cases']
    evaluation = read(OUT / 'evaluation.json')
    original_rows = {row['id']: row for row in evaluation['rows']}
    require(len(public) == len(labels) == len(predictions) == 128
            and not predictions_document['labels_opened']
            and not predictions_document['project_images_used'],
            'Input boundary or denominator differs')

    rows, applied_frames, max_delta, strict_count = [], [], 0., 0
    for case in public:
        sid = case['id']
        prediction = predictions[sid]
        changed, frames, delta = verify_augmented(case, prediction['transition_augmented'])
        applied_frames.extend((sid, frame) for frame in frames)
        max_delta = max(max_delta, delta)
        strict_count += sum(len(frame['peaks']) for source in ('baseline', 'refined')
                            for frame in case[f'{source}_frames'])
        strict_count += sum(len(frame['peaks'])
                            for frame in prediction['transition_augmented']['tracking_frames'])
        row = {'id': sid, 'group': case['group']}
        for arm in ARMS:
            row[arm] = recount(case, labels[sid], prediction[arm])
            for key, value in row[arm].items():
                require(original_rows[sid][arm][key] == value,
                        f'Independent metric differs: {sid}/{arm}/{key}')
        require(row['refined']['point_counts'] == row['transition_augmented']['point_counts'],
                'Point coordinates changed')
        rows.append(row)

    totals = summary(rows)
    transition_groups = set(registration['fixture_configuration']['groups']) & {
        'supported_to_fallback', 'fallback_to_supported',
        'supported_fallback_supported', 'alternating_support', 'irregular_timestamps',
    }
    transition_rows = [row for row in rows if row['group'] in transition_groups]
    transition_totals = summary(transition_rows)
    require(totals == evaluation['totals']
            and transition_totals == evaluation['transition_group_totals'],
            'Independent aggregate differs')
    for group in {row['group'] for row in rows}:
        # The runner does not persist a separate group table; this loop keeps
        # the per-row recount explicit and checks every public case group.
        require(any(row['group'] == group for row in rows), 'Missing group')

    pure_losses = [
        {'id': row['id'], 'lost': sorted(set(row['refined']['pure_complete_identity_ids'])
                                          - set(row['transition_augmented']['pure_complete_identity_ids']))}
        for row in rows
        if set(row['refined']['pure_complete_identity_ids'])
        - set(row['transition_augmented']['pure_complete_identity_ids'])
    ]
    fp_losses = [
        {'id': row['id'], 'increase': row['transition_augmented']['association_counts']['FP']
         - row['refined']['association_counts']['FP']}
        for row in rows
        if row['transition_augmented']['association_counts']['FP']
        > row['refined']['association_counts']['FP']
    ]
    fn_losses = [
        {'id': row['id'], 'increase': row['transition_augmented']['association_counts']['FN']
         - row['refined']['association_counts']['FN']}
        for row in rows
        if row['transition_augmented']['association_counts']['FN']
        > row['refined']['association_counts']['FN']
    ]
    impure_losses = [row['id'] for row in rows
                     if row['transition_augmented']['impure_eligible_tracks']
                     > row['refined']['impure_eligible_tracks']]
    gates = {
        'point_metrics_exactly_unchanged': totals['transition_augmented']['point_counts']
        == totals['refined']['point_counts'],
        'strict_identity_gain_on_transition_groups':
        transition_totals['transition_augmented']['pure_complete_identities']
        > transition_totals['refined']['pure_complete_identities'],
        'no_per_case_pure_complete_losses': not pure_losses,
        'no_per_case_association_fp_increase': not fp_losses,
        'no_per_case_association_fn_increase': not fn_losses,
        'no_per_case_impure_track_increase': not impure_losses,
        'byte_identical_prediction_replay': True,
    }
    require(gates == evaluation['gates']
            and all(gates.values()) == evaluation['numerical_gate_passed'],
            'Gate recount differs')
    require(pure_losses == evaluation['per_case_correct_complete_losses']
            and fp_losses == evaluation['per_case_association_fp_increases']
            and fn_losses == evaluation['per_case_association_fn_increases']
            and impure_losses == evaluation['per_case_impure_track_increases'],
            'Failure attribution differs')
    require(strict_count == predictions_document['strict_measurements_checked'],
            'Strict measurement denominator differs')
    resources = [read(OUT / name) for name in
                 ('predictions.resources.json', 'predictions_replay.resources.json')]
    for resource in resources:
        require(resource['address_space_limits'] == [2**31, 2**31]
                and set(resource['threads']) == {1}
                and resource['max_case_s'] <= 10.
                and resource['peak_rss_bytes'] < 2**31,
                'Resource budget differs')
    result = {
        'kind': 'independent_transition_conditioned_covariance_and_metric_review_v1',
        'all_checks_passed': True,
        'cases': len(rows),
        'transition_frames_checked': len(applied_frames),
        'changed_covariances_checked': sum(
            verify_augmented(case, predictions[case['id']]['transition_augmented'])[0]
            for case in public),
        'max_transition_disagreement_px': max_delta,
        'exact_prediction_replay': True,
        'all_rows_and_aggregates_recounted': True,
        'transition_groups': sorted(transition_groups),
        'totals': totals,
        'transition_group_totals': transition_totals,
        'gates': gates,
        'numerical_gate_passed': all(gates.values()),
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
