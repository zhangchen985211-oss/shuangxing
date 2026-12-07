"""Independent recount of the fresh covariance scale confirmation cohort."""

from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_confirmation_synthetic_v1'
SCREEN = ROOT / 'runs/20261204_v4_psf_transition_conditioned_scale_sweep_synthetic_v1'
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


def main():
    sys.path.insert(0, str(ROOT / 'reports'))
    from verify_v4_psf_temporal_guard_study_20261203 import recount
    from verify_v4_psf_transition_conditioned_scale_sweep_20261204 import (
        expected_transition_mask, summary, verify_augmented,
    )

    registration, generation, lock = (
        read(OUT / name) for name in
        ('registration.json', 'generation.json', 'prediction_lock.json'))
    require(registration['kind']
            == 'prospective_independent_transition_covariance_scale_confirmation_v1'
            and registration['cases'] == 128
            and registration['arms'] == list(ARMS)
            and registration['scale_by_arm'] == SCALE_ARMS
            and registration['transition_groups_for_primary_comparison']
            == list(TRANSITION_GROUPS),
            'Unexpected confirmation registration')
    require(registration['screen_registration_sha256']
            == digest(SCREEN / 'registration.json')
            and registration['screen_main_review_sha256']
            == digest(SCREEN / 'main_final_review.json'),
            'Confirmation is detached from the reviewed scale screen')
    for relative, expected in registration['source_sha256'].items():
        require(digest(ROOT / relative) == expected,
                f'Frozen confirmation source/evidence changed: {relative}')
    require(generation['registration_sha256'] == lock['registration_sha256']
            == digest(OUT / 'registration.json')
            and generation['cases'] == generation['unique_public_sequences'] == 128
            and lock['generation_sha256'] == digest(OUT / 'generation.json')
            and lock['public_sha256'] == generation['public_sha256']
            == digest(OUT / 'public/sequences.json')
            and lock['predictions_sha256'] == digest(OUT / 'predictions.json')
            and lock['resources_sha256'] == digest(OUT / 'predictions.resources.json'),
            'Confirmation input or prediction lock differs')
    require(generation['labels_sha256'] == digest(OUT / 'labels/sequences.json')
            and (OUT / 'predictions.json').read_bytes()
            == (OUT / 'predictions_replay.json').read_bytes(),
            'Labels or exact prediction replay differs')
    evaluation_lock = read(OUT / 'evaluation_lock.json')
    require(evaluation_lock['evaluation_sha256'] == digest(OUT / 'evaluation.json')
            and evaluation_lock['prediction_lock_sha256']
            == digest(OUT / 'prediction_lock.json')
            and evaluation_lock['labels_sha256']
            == digest(OUT / 'labels/sequences.json')
            and evaluation_lock['screen_review_sha256']
            == digest(SCREEN / 'main_final_review.json'),
            'Confirmation evaluation lock differs')

    public = read(OUT / 'public/sequences.json')['cases']
    labels = read(OUT / 'labels/sequences.json')['cases']
    predictions_document = read(OUT / 'predictions.json')
    predictions = predictions_document['cases']
    evaluation = read(OUT / 'evaluation.json')
    original_rows = {row['id']: row for row in evaluation['rows']}
    require(len(public) == len(labels) == len(predictions) == 128
            and predictions_document['arms'] == list(ARMS)
            and predictions_document['scale_by_arm'] == SCALE_ARMS
            and not predictions_document['labels_opened']
            and not predictions_document['project_images_used'],
            'Confirmation cohort boundary or denominator differs')

    rows, changed_by_arm, applied_frames = [], {arm: 0 for arm in SCALE_ARMS}, []
    strict_count = 0
    max_disagreement = 0.0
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
            max_disagreement = max(max_disagreement, disagreement)
            strict_count += sum(len(frame['peaks'])
                                for frame in prediction[arm]['tracking_frames'])
            row[arm] = recount(case, labels[case_id], prediction[arm])
        for arm in ARMS:
            for key, value in row[arm].items():
                require(original_rows[case_id][arm][key] == value,
                        f'Independent row recount differs: {case_id}/{arm}/{key}')
        for arm in SCALE_ARMS:
            require(row['refined']['point_counts'] == row[arm]['point_counts'],
                    f'Covariance arm changed point metrics: {case_id}/{arm}')
        rows.append(row)

    totals = summary(rows)
    transition_rows = [row for row in rows
                       if row['group'] in TRANSITION_GROUPS]
    transition_totals = summary(transition_rows)
    require(totals == evaluation['totals']
            and transition_totals == evaluation['transition_group_totals'],
            'Independent aggregate recount differs')
    require(evaluation['arms'] == list(ARMS)
            and evaluation['scale_by_arm'] == SCALE_ARMS
            and evaluation['transition_groups'] == list(TRANSITION_GROUPS)
            and evaluation['project_metrics_updated'] is False
            and evaluation['association_solver_runs'] == 0,
            'Confirmation evaluation metadata differs')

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
                f'Independent gate recount differs: {arm}')
        require(pure_losses == observed['per_case_pure_complete_losses']
                and fp_increases == observed['per_case_association_fp_increases']
                and fn_increases == observed['per_case_association_fn_increases']
                and impure_increases == observed['per_case_impure_track_increases'],
                f'Independent regression attribution differs: {arm}')
        per_scale[arm] = {
            'scale': SCALE_ARMS[arm],
            'changed_covariances_checked': changed_by_arm[arm],
            'totals': totals[arm],
            'transition_group_totals': transition_totals[arm],
            'gates': gates,
            'numerical_gate_passed': all(gates.values()),
        }
    require(strict_count == predictions_document['strict_measurements_checked'],
            'Strict measurement denominator differs')
    resources = [read(OUT / filename) for filename in (
        'predictions.resources.json', 'predictions_replay.resources.json')]
    for record in resources:
        require(record['address_space_limits'] == [2**31, 2**31]
                and set(record['threads']) == {1}
                and record['max_case_s']
                <= registration['resource_limits']['case_budget_s']
                and record['peak_rss_bytes']
                < registration['resource_limits']['address_space_bytes'],
                'Confirmation resource bounds differ')

    result = {
        'kind': 'independent_transition_covariance_scale_confirmation_review_v1',
        'all_checks_passed': True,
        'cases': len(rows),
        'transition_frames_checked': len(applied_frames),
        'changed_covariances_by_arm': changed_by_arm,
        'max_transition_disagreement_px': max_disagreement,
        'exact_prediction_replay': True,
        'all_rows_and_aggregates_recounted': True,
        'transition_groups': list(TRANSITION_GROUPS),
        'totals': totals,
        'transition_group_totals': transition_totals,
        'scale_results': per_scale,
        'any_scale_passed_all_numerical_gates': any(
            item['numerical_gate_passed'] for item in per_scale.values()),
        'screen_registration_sha256': digest(SCREEN / 'registration.json'),
        'screen_main_review_sha256': digest(SCREEN / 'main_final_review.json'),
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
