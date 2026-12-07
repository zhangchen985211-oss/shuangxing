"""Use supported joint refinements without deleting prior measurements.

Accepted image-supported coordinates replace the corresponding proposal.
Rejected or unsupported regions keep every prior observation and are marked
as such for downstream completeness/uncertainty handling.
"""

from copy import deepcopy

import numpy as np

from v4_joint_psf_model_20261203 import predict_pair


def configuration():
    return {'name': 'supported_joint_refine_preserve_measurements_v1',
            'accepted_joint_fit': 'preserve_exactly',
            'explicit_joint_rejection': 'keep_prior_points_and_mark_model_rejected',
            'unaudited_fallback_pair': 'audit_once_with_frozen_shared_shape_model',
            'audit_accept': 'replace_coordinates_keep_same_count_and_use_full_covariance',
            'audit_reject': 'keep_all_original_points_mark_unverified',
            'other_point_counts': 'preserve_exactly', 'source_count_completeness': 'score_separately',
            'fitter_and_gates': 'unchanged_v4_joint_psf_model_20261203',
            'threshold_changes': False, 'calibration_scale': 'previously_frozen_shared_shape_scale',
            'audit_attempts_per_unaudited_pair': 1}


def select_result(image, control, background_sigma, variance_scale):
    if not np.isfinite(variance_scale) or not 1 <= variance_scale <= 4:
        raise ValueError('Expected frozen variance scale in [1,4]')
    count = control['final_detection_count']
    points = control['final_points_px']
    if count != len(points):
        raise ValueError('Legacy output count and measurements disagree')
    if control['accepted'] and control['fit_path'] == 'new_two_seed_joint_fit':
        result = deepcopy(control)
        result['selection'] = 'preserve_accepted_joint_fit'
        result['measurement_support'] = 'accepted_joint_model'
        return result
    if count != 2:
        result = deepcopy(control)
        result['selection'] = 'preserve_nonpair_measurements'
        result['measurement_support'] = 'legacy_only_or_nonpair'
        return result
    if control.get('joint_rejection_reason') is not None:
        result = deepcopy(control)
        result.update(selection='preserve_after_joint_model_rejection',
                      measurement_support='joint_model_rejected; legacy_measurements_retained')
        return result
    if control['fit_path'] != 'frozen_fallback_no_seed_pair':
        raise ValueError('Only an unaudited legacy fallback pair may be refined')
    audit = predict_pair(image, points, background_sigma, 'shared_shape')
    if not audit['accepted']:
        result = deepcopy(control)
        result.update(selection='preserve_after_refinement_rejection',
                      measurement_support='unverified_legacy_measurements_retained',
                      refinement_rejection=audit)
        return result
    covariance = np.asarray(audit['joint_center_covariance_px2'])
    result = {**audit, 'fit_path': 'supported_fallback_refinement',
              'selection': 'replace_with_supported_refinement',
              'measurement_support': 'accepted_joint_model',
              'final_detection_count': count, 'final_points_px': deepcopy(audit['points_px']),
              'fallback_source_path': control['fit_path'],
              'calibrated_joint_center_covariance_px2': (variance_scale * covariance).tolist(),
              'calibration_variance_scale': variance_scale}
    if result['final_detection_count'] != count:
        raise AssertionError('A position refinement must preserve the number of observations')
    return result
