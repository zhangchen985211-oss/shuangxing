"""Explain frozen refinement gains and inspect public integration interfaces."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from run_v4_psf_preserve_study_20261203 import OUT, ROOT, locked_inputs, point_counts, encode


def cross_correlation(covariance):
    covariance = np.asarray(covariance, dtype=float)
    def inverse_sqrt(block):
        values, vectors = np.linalg.eigh(block)
        if values[0] <= 0:
            raise ValueError('Saved covariance is not positive definite')
        return (vectors / np.sqrt(values)) @ vectors.T
    rho = np.linalg.norm(inverse_sqrt(covariance[:2, :2]) @ covariance[:2, 2:]
                         @ inverse_sqrt(covariance[2:, 2:]), 2)
    return float(rho)


def audit():
    _, pred, labels = locked_inputs()
    evaluation = json.loads((OUT / 'evaluation.json').read_bytes())
    gains, kept_unverified, extra, correlations = [], [], [], []
    gain_kinds, extra_kinds = Counter(), Counter()
    for row in pred['rows']:
        sid = row['case_id']; truth = labels[sid]
        before, after = (row['modes']['natural']['arms'][a]
                         for a in ('legacy_refinement_policy', 'preserve_measurements_policy'))
        a = point_counts(before['final_points_px'], truth['points_px'])
        b = point_counts(after['final_points_px'], truth['points_px'])
        if b['TP'] > a['TP'] or b['FP'] < a['FP']:
            gains.append({'case_id': sid, 'kind': truth['kind'], 'shape': truth['shape'],
                          'separation_px': truth['nominal_separation_px'], 'before': a, 'after': b})
            gain_kinds.update([truth['kind']])
        if after['selection'] == 'preserve_after_refinement_rejection':
            kept_unverified.append({'case_id': sid, 'kind': truth['kind'], 'point_counts': b,
                                    'reason': after['refinement_rejection']['reason']})
        if after['measurement_support'] == 'accepted_joint_model':
            correlations.append(cross_correlation(after['joint_center_covariance_px2']))
        alternative = row['modes']['second_proposal_stress']['arms']['preserve_measurements_policy']
        if alternative['selection'] == 'accept_image_supported_extra_proposal':
            alt_counts = point_counts(alternative['final_points_px'], truth['points_px'])
            extra.append({'case_id': sid, 'kind': truth['kind'], 'natural': b, 'alternative': alt_counts})
            extra_kinds.update([truth['kind']])
    pair = evaluation['comparisons']['natural']['ordinary_pairs']
    g, l = len(pair['gained']), len(pair['lost'])
    n = g+l
    paired_p = min(1., 2*sum(math.comb(n, k) for k in range(min(g, l)+1))/2**n) if n else 1.
    paths = [Path(__file__).resolve(), OUT / 'registration.json', OUT / 'predictions.json',
             OUT / 'prediction_lock.json', OUT / 'labels/validation.json', OUT / 'evaluation.json']
    interface_files = [ROOT / p for p in ('scripts/v4_fullwindow_refit_worker_20261126.py',
        'scripts/v4_cu_f0_doublefit_full_tracking_worker_20261124.py', 'dualstar_assoc/dualstar/f0_tracking.py',
        'dualstar_assoc/dualstar/io/v4_tracklets.py', 'dualstar_assoc/dualstar/io/v4_candidate.py')]
    return {'kind': 'preserve_measurements_locked_outcome_and_integration_audit_v1',
            'scope': 'post_lock_synthetic_diagnosis_and_source_interface_review',
            'natural_improved_images': gains, 'natural_gain_kinds': dict(gain_kinds),
            'kept_rejected_refinement_images': kept_unverified,
            'kept_rejected_refinement_point_counts': {k: sum(r['point_counts'][k] for r in kept_unverified)
                                                     for k in ('TP', 'FP', 'FN')},
            'supported_alternative_cases': extra, 'supported_alternative_kinds': dict(extra_kinds),
            'ordinary_pair_gain_count': g, 'ordinary_pair_loss_count': l,
            'ordinary_pair_two_sided_exact_p': paired_p,
            'supported_natural_joint_covariance_correlation': {'n': len(correlations),
                'median_canonical_correlation': float(np.median(correlations)), 'max_canonical_correlation': max(correlations),
                'meaning': 'nonzero cross-covariance exists between the two jointly fitted centers'},
            'integration_review': {
                'frames': 'existing frontend handles full images over 17 frames per camera, not an isolated two-source patch',
                'candidate_scope': 'new adapter must define disjoint local neighborhoods and proposal provenance without labels',
                'covariance': 'tracking and geometry consume per-localization 2x2 covariance; current full 4x4 covariance proof does not transfer automatically',
                'measurements': 'failure must retain original locations/flags and stable peak references',
                'next_step': 'isolated multi-source image adapter and covariance propagation checks, then separately registered public frontend smoke'},
            'new_fit_runs': 0, 'project_image_arrays_loaded': 0, 'project_truth_opened': False,
            'input_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths+interface_files}}


if __name__ == '__main__':
    import sys
    payload = encode(audit())
    path = OUT / 'outcome_integration_audit.json'
    if len(sys.argv) == 1:
        with path.open('xb') as stream: stream.write(payload)
    elif sys.argv[1:] == ['verify']:
        if path.read_bytes() != payload: raise ValueError('Outcome/integration audit replay differs')
    else:
        raise SystemExit('usage: audit_v4_psf_preserve_outcomes_20261203.py [verify]')
    print(json.dumps({'status': 'LOCKED_OUTCOME_AND_INTERFACE_AUDIT_PASS', 'sha256': sha256(payload).hexdigest()}))
