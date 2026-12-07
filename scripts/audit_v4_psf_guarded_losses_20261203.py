"""Explain the stopped fallback policy using locked synthetic records only."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from run_v4_psf_guarded_study_20261203 import (
    OUT, PREVIOUS, ROOT, frozen_predictions_and_labels, point_counts, encode,
)


def audit():
    _, prediction, labels = frozen_predictions_and_labels()
    groups = defaultdict(Counter)
    rejected = []
    counterfactual = Counter()
    for row in prediction['rows']:
        sid = row['case_id']
        truth = labels[sid]
        before, after = (row['modes']['natural']['arms'][a] for a in ('legacy_fallback', 'guarded_fallback'))
        a = point_counts(before['final_points_px'], truth['points_px'])
        b = point_counts(after['final_points_px'], truth['points_px'])
        key = (truth['kind'], truth['nominal_separation_px'], after['selection'])
        groups[key].update({'images': 1, **{f'{k}_before': v for k, v in a.items()},
                           **{f'{k}_after': v for k, v in b.items()}, 'TP_delta': b['TP']-a['TP']})
        if after['selection'] == 'reject_unsupported_fallback_pair':
            rejected.append({'case_id': sid, 'kind': truth['kind'], 'shape': truth['shape'],
                             'nominal_separation_px': truth['nominal_separation_px'], 'counts_before': a,
                             'reason': after['fallback_validation']['reason'],
                             'correct_partial_measurements': a['TP'] > 0 and a['FP'] == 0 and a['FN'] > 0})
        # A saved-record hypothesis check only: refine a fallback when the
        # current audit accepts; otherwise retain the original measurements.
        proposed = after if after['selection'] == 'publish_validated_fallback_pair' else before
        counterfactual.update(point_counts(proposed['final_points_px'], truth['points_px']))
    old_predictions = json.loads((PREVIOUS / 'validation_predictions.json').read_bytes())
    old_labels = json.loads((PREVIOUS / 'labels/validation.json').read_bytes())
    prior_triples = Counter()
    for row in old_predictions['rows']:
        truth = old_labels[row['case_id']]
        result = row['modes']['natural']['arms']['shared_shape']
        if truth['kind'] == 'triple' and result['final_detection_count'] >= 2:
            prior_triples.update(point_counts(result['final_points_px'], truth['points_px']))
            prior_triples['images'] += 1
    paths = [Path(__file__).resolve(), OUT / 'registration.json', OUT / 'prediction_lock.json',
             OUT / 'predictions.json', OUT / 'labels/validation.json', OUT / 'evaluation.json',
             PREVIOUS / 'validation_predictions.json', PREVIOUS / 'labels/validation.json']
    return {'kind': 'guarded_fallback_loss_attribution_saved_synthetic_records_v1',
            'scope': 'post_hoc_diagnosis_not_independent_validation_or_new_project_scores',
            'groups': [{'kind': kind, 'nominal_separation_px': separation, 'selection': selection, **dict(counts)}
                       for (kind, separation, selection), counts in sorted(groups.items(), key=lambda x: str(x[0]))],
            'natural_refused_regions': rejected,
            'refused_region_count': len(rejected),
            'refused_old_observations': {k: sum(r['counts_before'][k] for r in rejected) for k in ('TP', 'FP', 'FN')},
            'previous_natural_triple_multiple_outputs': dict(prior_triples),
            'interpretation_correction': 'The previous exact-source-count stress failures on natural triples were '
                'correct partial detections with a missing third source, not false point localizations. '
                'Removing such points can improve exact-count refusal statistics while reducing recall.',
            'counterfactual_keep_measurements_after_failed_audit': {
                'status': 'post_hoc_saved_record_hypothesis_only; not_adopted; requires_fresh_preregistration',
                'point_counts': dict(counterfactual),
                'selection': 'use_saved_validated_fallback_refinement_only_when_accepted; otherwise_keep_control_measurements'},
            'decision': 'KEEP_STOP; separate_point_validity_from_source_count_completeness_before_next_experiment',
            'new_fits': 0, 'project_images_used': 0, 'project_truth_opened': False,
            'input_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}}


if __name__ == '__main__':
    import sys
    payload = encode(audit())
    path = OUT / 'loss_attribution.json'
    if len(sys.argv) == 1:
        with path.open('xb') as stream:
            stream.write(payload)
    elif sys.argv[1:] == ['verify']:
        if path.read_bytes() != payload:
            raise ValueError('Loss attribution replay differs')
    else:
        raise SystemExit('usage: audit_v4_psf_guarded_losses_20261203.py [verify]')
    print(json.dumps({'status': 'LOCKED_SYNTHETIC_LOSS_ATTRIBUTION_PASS',
                      'sha256': sha256(payload).hexdigest()}, ensure_ascii=False))
