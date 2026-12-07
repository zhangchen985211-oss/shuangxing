"""Attribute failed synthetic gates from locked predictions, without refitting."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from run_v4_joint_psf_mechanism_20261203 import (
    OUT, ROOT, GATE, read_labels_after_lock, multiple_source_claim_is_wrong, score_pair,
    verify_sources, encode,
)


def audit():
    verify_sources()
    prediction, labels = read_labels_after_lock('validation')
    output = {}
    for mode in ('natural', 'second_proposal_stress'):
        failure_counts, new_fit_counts, examples, paired_errors = Counter(), Counter(), [], []
        primary_pair_results = {'frozen_two_psf': [], 'shared_shape': []}
        for row in prediction['rows']:
            truth = labels[row['case_id']]
            result = row['modes'][mode]['arms']['shared_shape']
            path = result['fit_path']
            is_wrong = ((truth['kind'] == 'single' and result['final_detection_count'] >= 2)
                        or (truth['kind'] not in ('single', 'pair')
                            and multiple_source_claim_is_wrong(result, truth['points_px'])))
            if is_wrong:
                key = (truth['kind'], path, result.get('joint_rejection_reason'))
                failure_counts[key] += 1
                examples.append({'case_id': row['case_id'], 'kind': truth['kind'], 'path': path,
                                 'joint_rejection_reason': result.get('joint_rejection_reason'),
                                 'final_detection_count': result['final_detection_count']})
            if path == 'new_two_seed_joint_fit':
                score = score_pair(result, truth['points_px'])
                new_fit_counts[(truth['kind'], 'resolved' if score and score['resolved'] else 'wrong')] += 1
            if truth['kind'] == 'pair' and truth['nominal_separation_px'] in GATE['primary_separations_px']:
                scored = {arm: score_pair(row['modes'][mode]['arms'][arm], truth['points_px'])
                          for arm in primary_pair_results}
                for arm, score in scored.items():
                    if score is not None:
                        primary_pair_results[arm].append(score)
                if all(scored.values()):
                    paired_errors.append([scored[arm]['rms_error_px']**2 for arm in primary_pair_results])
        output[mode] = {
            'failed_negative_and_stress_rows': examples,
            'failure_counts': [{'kind': kind, 'fit_path': path, 'joint_rejection_reason': reason, 'count': count}
                               for (kind, path, reason), count in sorted(failure_counts.items(), key=lambda x: str(x[0]))],
            'new_fit_outcomes': [{'kind': kind, 'outcome': status, 'count': count}
                                 for (kind, status), count in sorted(new_fit_counts.items())],
            'all_negative_and_stress_failures_in_fallback': all(r['path'].startswith('frozen_fallback') for r in examples),
            'common_accepted_primary_images': len(paired_errors),
            'common_accepted_primary_rms_error_px': dict(zip(primary_pair_results,
                                                             np.sqrt(np.mean(paired_errors, axis=0)).tolist()))}
    paths = [Path(__file__).resolve(), OUT / 'registration.json', OUT / 'validation_predictions.json',
             OUT / 'validation_prediction_lock.json', OUT / 'calibration.json', OUT / 'labels/validation.json',
             OUT / 'evaluation.json']
    return {'kind': 'synthetic_joint_psf_failed_gate_attribution_v1',
            'scope': 'post_hoc_saved_synthetic_records_no_new_fit', 'modes': output,
            'input_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths},
            'project_images_accessed': False, 'project_truth_accessed': False, 'new_fits': 0,
            'interpretation': 'All observed single/stress failures come from saved fallback outputs. '
                              'New joint fits succeeded on their accepted paired images; this is conditional on acceptance '
                              'and does not prove safe handling of other scenes.',
            'decision': 'KEEP_STOP; investigate fallback and model selection in a separately registered synthetic study'}


if __name__ == '__main__':
    import sys
    report = audit()
    payload = encode(report)
    path = OUT / 'failure_attribution.json'
    if len(sys.argv) == 1:
        with path.open('xb') as stream:
            stream.write(payload)
    elif sys.argv[1:] == ['verify']:
        if path.read_bytes() != payload:
            raise ValueError('Failed-gate attribution replay differs')
    else:
        raise SystemExit('usage: audit_v4_joint_psf_failures_20261203.py [verify]')
    print(json.dumps({'status': 'SAVED_SYNTHETIC_FAILURE_ATTRIBUTION_PASS',
                      'sha256': sha256(payload).hexdigest()}, ensure_ascii=False))
