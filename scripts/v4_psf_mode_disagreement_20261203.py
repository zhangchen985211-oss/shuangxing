"""Add deterministic between-mode disagreement to refined marginal uncertainty.

For each same-slot pair of baseline/refined localizations, chart the pixel
displacement at the refined ray and add its outer product to that refined
measurement's pixel covariance. Recompute all derived ray/basis/tangent
fields. The estimate is unchanged. This is a frozen sensitivity hypothesis,
not a calibrated covariance-coverage claim: the two estimates are dependent
and their difference may be biased. The existing tracker consumes only 2x2
marginals, so no claim about preserving the full cross-target covariance is
made by this adapter.
"""

from copy import deepcopy
import math

import numpy as np

from dualstar.f0 import _bearing


def configuration():
    return {'name': 'refined_marginal_covariance_plus_between_mode_disagreement_outer_product_v1',
            'source_pairing': 'same_public_frame_and_detection_slot',
            'disagreement_chart': 'refined_camera_plus_z_projective_chart',
            'addition': 'covariance_px2_refined + delta_xy_px @ delta_xy_px.T',
            'scale': 1., 'reestimate_scale': False,
            'coordinates': 'keep_refined_exactly', 'all_other_peak_fields': 'preserve_exactly',
            'cross_target_joint_covariance_claim': False, 'coverage_guarantee': False,
            'purpose': '2x2_marginal_tracker_sensitivity_only'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    _require(result.shape == shape and np.isfinite(result).all(), f'Invalid {name}')
    return result


def augment(baseline_frames, refined_frames, inverse_k):
    """Return refined-coordinate frames and receipts; neither input is mutated."""
    inverse = _array(inverse_k, (3, 3), 'inverse_k')
    _require(abs(np.linalg.det(inverse)) > 0, 'inverse_k must be nonsingular')
    _require(isinstance(baseline_frames, list) and baseline_frames
             and len(baseline_frames) == len(refined_frames), 'Unequal or empty frame streams')
    output, receipts = deepcopy(refined_frames), []
    for old_frame, new_frame, updated in zip(baseline_frames, refined_frames, output, strict=True):
        _require({k: v for k, v in old_frame.items() if k != 'peaks'}
                 == {k: v for k, v in new_frame.items() if k != 'peaks'}, 'Frame metadata differs')
        old_peaks, new_peaks = old_frame['peaks'], new_frame['peaks']
        _require(len(old_peaks) == len(new_peaks), 'Detection count differs')
        row = []
        for slot, (old, new) in enumerate(zip(old_peaks, new_peaks, strict=True)):
            _require({k: v for k, v in old.items() if k != 'location'}
                     == {k: v for k, v in new.items() if k != 'location'}, 'Peak provenance differs')
            if not isinstance(old.get('location'), dict) or not isinstance(new.get('location'), dict):
                _require(old == new, 'Locationless detections must be identical in both streams')
                row.append({'peak': slot, 'delta_xy_px': None, 'added_covariance_px2': None})
                continue
            old_loc, new_loc = old['location'], new['location']
            point = _array([new_loc.get('u'), new_loc.get('v')], (2,), 'refined point')
            delta = point - _array([old_loc.get('u'), old_loc.get('v')], (2,), 'baseline point')
            covariance = _array(new_loc.get('covariance_px2'), (2, 2), 'refined pixel covariance')
            _require(np.array_equal(covariance, covariance.T) and np.linalg.eigvalsh(covariance)[0] > 0,
                     'Refined covariance must be SPD')
            added = np.outer(delta, delta)
            total = covariance + added
            total = .5*total + .5*total.T
            _require(np.linalg.eigvalsh(total)[0] > 0, 'Augmented covariance must be SPD')
            bearing, basis, tangent = _bearing(*point, total, inverse)
            tangent = .5*tangent + .5*tangent.T
            # Only edit the deep-copied output, never the caller's refined stream.
            updated['peaks'][slot]['location'].update(
                bearing=bearing.tolist(), tangent_basis=basis.tolist(),
                covariance_px2=total.tolist(), covariance_tangent_rad2=tangent.tolist())
            row.append({'peak': slot, 'delta_xy_px': delta.tolist(), 'added_covariance_px2': added.tolist()})
        receipts.append({'camera': new_frame.get('camera'), 'frame': new_frame['frame'], 'peaks': row})
    return output, receipts
