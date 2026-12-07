"""Scale between-mode disagreement at the supported side of a transition.

The public measurement-source record identifies frames where the pair-fit
support status changes.  A covariance outer product is applied only to a
supported frame adjacent to such a change.  Stable segments and the fallback
side are copied exactly.  This is a narrowly scoped sensitivity hypothesis;
the outer product is not a calibrated coverage guarantee and does not model
joint cross-target covariance.
"""

from copy import deepcopy

import numpy as np

from dualstar.f0 import _bearing


def configuration():
    return {
        'name': 'supported_transition_conditioned_refined_marginal_disagreement_scale_sweep_v1',
        'source_pairing': 'same_public_frame_and_detection_slot',
        'transition_definition': 'current_supported_and_adjacent_public_support_status_differs',
        'transition_radius_frames': 1,
        'apply_to': 'supported_side_of_observed_transition',
        'fallback_side': 'no_augmentation',
        'stable_segments': 'no_augmentation',
        'addition': 'covariance_px2_refined + scale * (delta_xy_px @ delta_xy_px.T)',
        'scales': [0.25, 0.5, 1.0],
        'scale_selection': 'fixed_before_generation; no_per_scale_post_score_tuning',
        'coordinates': 'keep_refined_exactly',
        'all_other_peak_fields': 'preserve_exactly',
        'cross_target_joint_covariance_claim': False,
        'coverage_guarantee': False,
        'purpose': '2x2_marginal_tracker_transition_sensitivity_only',
    }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    _require(result.shape == shape and np.isfinite(result).all(), f'Invalid {name}')
    return result


def _transition_mask(refined_frames, measurement_sources):
    _require(isinstance(measurement_sources, list)
             and len(measurement_sources) == len(refined_frames)
             and measurement_sources, 'Invalid measurement_sources')
    supported = []
    for index, (frame, source) in enumerate(zip(refined_frames, measurement_sources, strict=True)):
        _require(isinstance(source, dict), 'Each measurement source must be an object')
        _require(type(source.get('frame')) is int and source['frame'] == frame.get('frame'),
                 'Measurement source frame does not match observation frame')
        _require(type(source.get('pair_fit_supported')) is bool,
                 'pair_fit_supported must be boolean')
        supported.append(source['pair_fit_supported'])
    return [supported[index] and (
        (index > 0 and supported[index - 1] != supported[index])
        or (index + 1 < len(supported) and supported[index + 1] != supported[index])
    ) for index in range(len(supported))]


def transition_mask(refined_frames, measurement_sources):
    """Return the public-source transition mask without exposing labels."""
    return _transition_mask(refined_frames, measurement_sources)


def augment(baseline_frames, refined_frames, measurement_sources, inverse_k, *, scale):
    """Return refined-coordinate frames and receipts; neither input is mutated."""
    inverse = _array(inverse_k, (3, 3), 'inverse_k')
    _require(abs(np.linalg.det(inverse)) > 0, 'inverse_k must be nonsingular')
    _require(type(scale) in (int, float) and np.isfinite(scale) and 0 <= scale <= 1,
             'scale must be a finite scalar in [0, 1]')
    _require(isinstance(baseline_frames, list) and baseline_frames
             and isinstance(refined_frames, list)
             and len(baseline_frames) == len(refined_frames),
             'Unequal or empty frame streams')
    mask = _transition_mask(refined_frames, measurement_sources)
    output, receipts = deepcopy(refined_frames), []
    for index, (old_frame, new_frame, updated, apply) in enumerate(
            zip(baseline_frames, refined_frames, output, mask, strict=True)):
        _require({k: v for k, v in old_frame.items() if k != 'peaks'}
                 == {k: v for k, v in new_frame.items() if k != 'peaks'},
                 'Frame metadata differs')
        old_peaks, new_peaks = old_frame['peaks'], new_frame['peaks']
        _require(len(old_peaks) == len(new_peaks), 'Detection count differs')
        row = []
        for slot, (old, new) in enumerate(zip(old_peaks, new_peaks, strict=True)):
            _require({k: v for k, v in old.items() if k != 'location'}
                     == {k: v for k, v in new.items() if k != 'location'},
                     'Peak provenance differs')
            old_has_location = isinstance(old.get('location'), dict)
            new_has_location = isinstance(new.get('location'), dict)
            _require(old_has_location == new_has_location,
                     'Location presence differs between streams')
            if not old_has_location:
                _require(old == new, 'Locationless detections must be identical in both streams')
                row.append({'peak': slot, 'transition_applied': False,
                            'delta_xy_px': None, 'added_covariance_px2': None})
                continue
            old_loc, new_loc = old['location'], new['location']
            point = _array([new_loc.get('u'), new_loc.get('v')], (2,), 'refined point')
            delta = point - _array([old_loc.get('u'), old_loc.get('v')], (2,), 'baseline point')
            if not apply:
                row.append({'peak': slot, 'transition_applied': False,
                            'delta_xy_px': delta.tolist(), 'added_covariance_px2': None})
                continue
            covariance = _array(new_loc.get('covariance_px2'), (2, 2),
                                'refined pixel covariance')
            _require(np.array_equal(covariance, covariance.T)
                     and np.linalg.eigvalsh(covariance)[0] > 0,
                     'Refined covariance must be SPD')
            added = float(scale) * np.outer(delta, delta)
            total = .5 * (covariance + added + covariance.T + added.T)
            _require(np.linalg.eigvalsh(total)[0] > 0,
                     'Augmented covariance must be SPD')
            bearing, basis, tangent = _bearing(*point, total, inverse)
            tangent = .5 * (tangent + tangent.T)
            # Only edit the deep-copied output, never the caller's refined stream.
            updated['peaks'][slot]['location'].update(
                bearing=bearing.tolist(), tangent_basis=basis.tolist(),
                covariance_px2=total.tolist(), covariance_tangent_rad2=tangent.tolist())
            row.append({'peak': slot, 'transition_applied': True,
                        'scale': float(scale),
                        'delta_xy_px': delta.tolist(),
                        'added_covariance_px2': added.tolist()})
        receipts.append({'camera': new_frame.get('camera'), 'frame': new_frame['frame'],
                         'transition_applied': apply, 'peaks': row})
    return output, receipts
