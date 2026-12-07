"""Apply transition-conditioned covariance to locked public PSF measurements.

Transitions are identified along the frozen original WA tracks using only
public frame/peak references and pair-fit receipts.  At an adjacent-frame
support-status change, only the supported observation is widened by the
baseline/refined displacement outer product.  No labels or image pixels are
used, and this is a counterfactual diagnostic rather than a scored estimator.
"""

from copy import deepcopy

import numpy as np

from dualstar.f0 import _bearing


def configuration():
    return {
        'name': 'public_baseline_track_transition_conditioned_disagreement_counterfactual_v4',
        'transition_path': 'locked_original_WA_track_observations',
        'support_status': 'outer_attempt_accepted_true_means_fit_committed_after_all_adapter_gates',
        'unsupported_reasons': 'separately_count_all_outer_refusal_reasons_and_unattempted_refs',
        'transition_definition': 'consecutive_observed_frames_with_strictly_increasing_timestamps_and_committed_pair_fit_status_changes',
        'transition_radius': 'one_actual_adjacent_frame_only',
        'apply_to': 'supported_side_detection_reference_only',
        'per_reference_deduplication': 'one_outer_product_per_detection_ref_even_if_both_adjacent_edges_switch',
        'addition': 'refined_covariance_px2 + delta_xy_px @ delta_xy_px.T',
        'coordinates': 'existing_public_PSF_refined_position_unchanged',
        'scale': 1.,
        'reestimate_scale': False,
        'labels_or_true_identity_used': False,
        'image_pixels_read': False,
        'solver_or_formal_scoring_runs': 0,
        'claim': 'public_structural_counterfactual_only; no_project_precision_recall_or_identity_claim',
        'admission_receipts': 'reuse_locked_baseline_and_refined_admissions; recompute_candidate_admission',
        'strict_measurement_scope': 'all_non_null_locations; null_location_detections_counted_separately_and_not_sent_to_measurement',
        'coverage_guarantee': False,
    }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def support_by_reference(refit_receipts, refined_frames):
    """Return {(camera, frame, peak): accepted_pair_fit} from public receipts."""
    _require(len(refit_receipts) == len(refined_frames),
             'Refit receipts do not cover refined frames')
    result, attempted = {}, set()
    for frame, refined in zip(refit_receipts, refined_frames, strict=True):
        camera, frame_id = frame.get('camera'), frame.get('frame')
        _require(isinstance(camera, str) and type(frame_id) is int
                 and camera == refined.get('camera') and frame_id == refined.get('frame'),
                 'Invalid refit receipt frame reference')
        for peak in range(len(refined.get('peaks', []))):
            result[camera, frame_id, peak] = False
        for attempt in frame.get('attempts', []):
            _require(type(attempt.get('accepted')) is bool,
                     'Fit receipt accepted flag must be boolean')
            indices = attempt.get('peak_indices')
            _require(isinstance(indices, list) and indices,
                     'Fit receipt must identify its peak slots')
            for peak in indices:
                _require(type(peak) is int and peak >= 0,
                         'Fit receipt peak slot must be a nonnegative integer')
                key = (camera, frame_id, peak)
                _require(key in result and key not in attempted,
                         'A peak belongs to multiple fit attempts or is out of range')
                attempted.add(key)
                result[key] = attempt['accepted']
    return result


def transition_observations(original_tracking, support_status, frame_times):
    """Find supported-side refs at adjacent support changes along frozen tracks."""
    _require(isinstance(frame_times, dict), 'Frame timestamps must be indexed by camera and frame')
    selected, transitions = set(), []
    variants = original_tracking.get('variants')
    _require(isinstance(variants, list) and variants,
             'Original tracking has no variants')
    seen_paths = set()
    for variant_index, variant in enumerate(variants):
        camera_tracks = variant.get('tracking')
        _require(isinstance(camera_tracks, dict), 'Original camera tracks are missing')
        for camera in ('A', 'B'):
            tracks = camera_tracks[camera]['tracks']
            for track in tracks:
                observations = track.get('observations')
                _require(isinstance(observations, list), 'Track observations are missing')
                refs = []
                for ref in observations:
                    _require(isinstance(ref, list) and len(ref) == 2
                             and type(ref[0]) is int and type(ref[1]) is int,
                             'Invalid original track reference')
                    key = (camera, ref[0], ref[1])
                    _require(key in support_status,
                             f'Original track reference lacks a fit receipt: {key}')
                    _require(key[:2] in frame_times
                             and type(frame_times[key[:2]]) in (int, float)
                             and np.isfinite(frame_times[key[:2]]),
                             f'Original track reference lacks a valid timestamp: {key}')
                    refs.append((key, support_status[key]))
                path_key = (variant_index, camera, track.get('track_id'), tuple(k for k, _ in refs))
                _require(path_key not in seen_paths, 'Duplicate original track path')
                seen_paths.add(path_key)
                for (left, left_supported), (right, right_supported) in zip(refs, refs[1:]):
                    if left_supported == right_supported or right[1] - left[1] != 1:
                        continue
                    delta_t = float(frame_times[right[:2]]) - float(frame_times[left[:2]])
                    _require(delta_t > 0, 'Adjacent observation timestamps must increase')
                    supported_ref = left if left_supported else right
                    selected.add(supported_ref)
                    transitions.append({
                        'variant': variant_index,
                        'camera': camera,
                        'track_id': track.get('track_id'),
                        'left_ref': [left[1], left[2]],
                        'left_supported': left_supported,
                        'right_ref': [right[1], right[2]],
                        'right_supported': right_supported,
                        'augmented_ref': [supported_ref[1], supported_ref[2]],
                        'delta_t_s': delta_t,
                    })
    return selected, transitions


def augment_frames(baseline_frames, refined_frames, selected_refs, inverse_k):
    """Augment only selected detection refs; return new frames and receipts."""
    inverse = np.asarray(inverse_k, dtype=float)
    _require(inverse.shape == (3, 3) and np.isfinite(inverse).all()
             and abs(np.linalg.det(inverse)) > 0, 'Camera inverse must be finite and nonsingular')
    _require(len(baseline_frames) == len(refined_frames), 'Frame stream lengths differ')
    updated = deepcopy(refined_frames)
    seen_refs = set()
    rows = []
    for old, new, out in zip(baseline_frames, refined_frames, updated, strict=True):
        _require({k: v for k, v in old.items() if k != 'peaks'}
                 == {k: v for k, v in new.items() if k != 'peaks'}
                 == {k: v for k, v in out.items() if k != 'peaks'},
                 'Frame metadata differs')
        _require(len(old['peaks']) == len(new['peaks']) == len(out['peaks']),
                 'Detection counts differ')
        camera, frame_id = new['camera'], new['frame']
        changed = []
        for slot, (base_peak, refined_peak, output_peak) in enumerate(
                zip(old['peaks'], new['peaks'], out['peaks'], strict=True)):
            _require({k: v for k, v in base_peak.items() if k != 'location'}
                     == {k: v for k, v in refined_peak.items() if k != 'location'}
                     == {k: v for k, v in output_peak.items() if k != 'location'},
                     'Peak provenance differs')
            key = (camera, frame_id, slot)
            seen_refs.add(key)
            if key not in selected_refs:
                _require(output_peak == refined_peak,
                         'Unselected detection was modified')
                continue
            old_loc, new_loc = base_peak.get('location'), refined_peak.get('location')
            _require(isinstance(old_loc, dict) and isinstance(new_loc, dict),
                     'Selected transition lacks a location')
            point = np.asarray([new_loc['u'], new_loc['v']], dtype=float)
            delta = point - np.asarray([old_loc['u'], old_loc['v']], dtype=float)
            covariance = np.asarray(new_loc['covariance_px2'], dtype=float)
            _require(point.shape == delta.shape == (2,) and covariance.shape == (2, 2)
                     and np.isfinite(point).all() and np.isfinite(delta).all()
                     and np.isfinite(covariance).all()
                     and np.array_equal(covariance, covariance.T)
                     and np.linalg.eigvalsh(covariance)[0] > 0,
                     'Selected transition has invalid geometry or covariance')
            added = np.outer(delta, delta)
            total = .5 * (covariance + added + covariance.T + added.T)
            _require(np.linalg.eigvalsh(total)[0] > 0,
                     'Transition covariance is not positive definite')
            bearing, basis, tangent = _bearing(float(point[0]), float(point[1]), total, inverse)
            tangent = .5 * (tangent + tangent.T)
            output_peak['location'].update(
                bearing=bearing.tolist(), tangent_basis=basis.tolist(),
                covariance_px2=total.tolist(), covariance_tangent_rad2=tangent.tolist())
            changed.append(slot)
            rows.append({'camera': camera, 'frame': frame_id, 'peak': slot,
                         'delta_xy_px': delta.tolist(),
                         'added_covariance_px2': added.tolist()})
    missing = set(selected_refs) - seen_refs
    _require(not missing, f'Selected transition reference is not in the refined frames: {sorted(missing)}')
    return updated, rows
