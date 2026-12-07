"""Require the same pixel model to support a fallback two-source claim.

An already accepted new joint fit is preserved. An explicit new-model
rejection is binding. An unaudited old fallback pair is a proposal for one
refit with the frozen shared-shape fitter. This module accepts no labels.
"""

from copy import deepcopy

import numpy as np

from v4_joint_psf_model_20261203 import predict_pair


def configuration():
    return {'name': 'validate_fallback_pair_with_frozen_shared_shape_v1',
            'accepted_joint_fit': 'preserve_exactly',
            'explicit_joint_rejection': 'binding_region_refusal_no_new_proposal_can_override_it',
            'fallback_pair': 'one_shared_shape_refit_from_image_derived_fallback_centers',
            'accepted_fallback_audit': 'publish_validated_centers_and_full_joint_covariance',
            'rejected_fallback_audit': 'refuse_region_and_do_not_restore_old_two_point_claim',
            'fallback_not_two_points': 'preserve_output_and_full_count',
            'fitter_and_quality_gates': 'unchanged_v4_joint_psf_model_20261203',
            'new_thresholds': False, 'covariance_scale': 'reuse_previously_frozen_shared_shape_scale',
            'audit_attempts_per_fallback_pair': 1}


def select_result(image, control, background_sigma, variance_scale):
    """Return a fresh result; never mutate the frozen control prediction."""
    if not np.isfinite(variance_scale) or not 1 <= variance_scale <= 4:
        raise ValueError('Expected previously frozen variance scale in [1,4]')
    if control['accepted'] and control['fit_path'] == 'new_two_seed_joint_fit':
        return {**deepcopy(control), 'selection': 'preserve_accepted_joint_fit'}
    if control['final_detection_count'] != 2:
        return {**deepcopy(control), 'selection': 'preserve_nonpair_output'}
    points = control['final_points_px']
    if len(points) != 2:
        raise ValueError('Fallback output count and coordinates disagree')
    if control.get('joint_rejection_reason') is not None:
        audit = {'accepted': False, 'reason': control['joint_rejection_reason'],
                 'new_fit_attempted': False, 'binding_original_rejection': True}
    else:
        if control['fit_path'] != 'frozen_fallback_no_seed_pair':
            raise ValueError('Only an unaudited fallback pair may be proposed for validation')
        audit = predict_pair(image, points, background_sigma, 'shared_shape')
    if not audit['accepted']:
        return {'accepted': False, 'reason': 'fallback_pair_not_supported',
                'fit_path': 'guarded_region_refusal', 'selection': 'reject_unsupported_fallback_pair',
                'final_detection_count': 0, 'final_points_px': [],
                'fallback_source_path': control['fit_path'],
                'original_joint_rejection_reason': control.get('joint_rejection_reason'),
                'fallback_validation': audit,
                'discarded_fallback_points_px': deepcopy(points)}
    covariance = np.asarray(audit['joint_center_covariance_px2'])
    return {**audit, 'fit_path': 'validated_fallback_joint_fit', 'selection': 'publish_validated_fallback_pair',
            'final_detection_count': 2, 'final_points_px': deepcopy(audit['points_px']),
            'fallback_source_path': control['fit_path'],
            'original_joint_rejection_reason': control.get('joint_rejection_reason'),
            'calibrated_joint_center_covariance_px2': (variance_scale * covariance).tolist(),
            'calibration_variance_scale': variance_scale}
