"""Isolated full-frame, count-preserving PSF refinement adapter.

Regions are selected from public seed/localization positions. Only regions
containing exactly two eligible detections are refitted. Rejection leaves
all original peaks and references intact; no new detection is proposed.
"""

from copy import deepcopy
from itertools import permutations
import math
import time

import numpy as np

from dualstar.f0 import F0Config
from v4_psf_fit_receipt_20261203 import predict_pair
from v4_psf_covariance_bridge_20261203 import export_pair


def configuration():
    return {'name': 'public_seed_localization_regions_supported_psf_refinement_v1',
            'region_radius_px': 4., 'region_graph': 'union_of_original_seed_and_current_localization_proximity',
            'region_size': 'exactly_two; preserve_other_sizes', 'threshold': 5.,
            'eligible_flags': 'no_edge_saturation_or_merge',
            'fit_inputs': 'distinct_public_seed_positions_if_available_else_existing_localizations',
            'fitter': 'unchanged_shared_shape_v4_joint_psf_model_20261203',
            'failed_fit': 'preserve_original_peaks_exactly',
            'accepted_fit': 'replace_positions_and_covariances_in_same_detection_slots',
            'other_detection_exclusion_radius_px': 1.5,
            'covariance_export': '(1+rho)*blockdiag(calibrated_joint_marginals); retain_full_joint_receipt',
            'point_count_changes': False, 'additional_proposals': False,
            'original_score_flags_and_seed_fields': 'preserved', 'deadline': 'check_before_regions_and_before_commit'}


def _point(peak):
    loc = peak.get('location')
    if isinstance(loc, dict) and all(type(loc.get(k)) in (int, float) and math.isfinite(loc[k]) for k in ('u', 'v')):
        return [float(loc['u']), float(loc['v'])]
    return None


def _seed(peak):
    if all(type(peak.get(k)) is int for k in ('seed_u', 'seed_v')):
        return [float(peak['seed_u']), float(peak['seed_v'])]
    return None


def regions(peaks):
    anchors = {}
    for i, peak in enumerate(peaks):
        if type(peak.get('score')) not in (int, float) or not math.isfinite(peak['score']) or peak['score'] < 5:
            continue
        points = [p for p in (_point(peak), _seed(peak)) if p is not None]
        if points:
            anchors[i] = points
    remaining, groups = set(anchors), []
    while remaining:
        group = {min(remaining)}
        remaining -= group
        while True:
            additions = {j for j in remaining if any(math.dist(a, b) <= 4.
                         for i in group for a in anchors[i] for b in anchors[j])}
            if not additions:
                break
            group |= additions
            remaining -= additions
        groups.append(sorted(group))
    return groups


def _eligible(peak):
    flags = peak.get('flags', {})
    return (peak.get('status') == 'ok' and _point(peak) is not None
            and flags.keys() == {'edge', 'saturated', 'merged'}
            and all(v is False for v in flags.values()))


def _noise(image, peaks, group, original_peaks, fit_points):
    values = []
    for i in group:
        peak = peaks[i]
        value = peak.get('noise_adu')
        parent = peak.get('doublefit_parent')
        if value is None and type(parent) is int and original_peaks is not None and 0 <= parent < len(original_peaks):
            value = original_peaks[parent].get('noise_adu')
        if type(value) in (int, float) and math.isfinite(value) and value > 0:
            values.append(value)
    if len(values) == 2:
        return float(np.median(values)), 'original_public_peak_noise'
    cfg = F0Config(thresholds=(5.,))
    x, y = np.rint(np.mean(fit_points, axis=0)).astype(int)
    if not 0 <= x < image.shape[1] or not 0 <= y < image.shape[0]:
        raise ValueError('Region center is outside the image')
    radius = cfg.background_window // 2
    padded = np.pad(image.astype(float), radius, mode='symmetric')
    patch = padded[y:y+2*radius+1, x:x+2*radius+1]
    noise = max(cfg.noise_floor_adu, cfg.mad_scale * float(np.median(np.abs(patch - np.median(patch)))))
    return noise, 'image_derived_local_MAD'


def refine_frame(image, peaks, inverse_k, variance_scale, *, original_peaks=None, deadline=None):
    if image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError('Expected a uint16 camera image')
    inverse_k = np.asarray(inverse_k, dtype=float)
    if inverse_k.shape != (3, 3) or not np.isfinite(inverse_k).all() or abs(np.linalg.det(inverse_k)) <= 0:
        raise ValueError('Expected invertible finite camera intrinsics')
    if not math.isfinite(variance_scale) or not 1 <= variance_scale <= 4:
        raise ValueError('Expected a frozen covariance scale in [1,4]')
    updated, receipts = deepcopy(peaks), []

    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Local PSF adapter exceeded its frozen deadline')

    for group in regions(peaks):
        check_deadline()
        base = {'peak_indices': group, 'input_count': len(group)}
        if len(group) != 2:
            receipts.append({**base, 'accepted': False, 'reason': 'region_not_exactly_two'})
            continue
        if not all(_eligible(peaks[i]) for i in group):
            receipts.append({**base, 'accepted': False, 'reason': 'ineligible_original_peak'})
            continue
        seeds = [_seed(peaks[i]) for i in group]
        use_seeds = all(p is not None for p in seeds) and seeds[0] != seeds[1]
        inputs = seeds if use_seeds else [_point(peaks[i]) for i in group]
        noise, noise_source = _noise(image, peaks, group, original_peaks, inputs)
        fit = predict_pair(image, inputs, noise, 'shared_shape')
        receipt = {**base, 'fit_input_kind': 'original_seeds' if use_seeds else 'existing_localizations',
                   'fit_inputs_px': inputs, 'background_sigma_adu': noise, 'noise_source': noise_source,
                   'fit': fit, 'accepted': False, 'reason': fit['reason']}
        if not fit['accepted']:
            receipts.append(receipt)
            continue
        points = np.asarray(fit['points_px'], dtype=float)
        order = min(permutations((0, 1)), key=lambda p: (sum(math.dist(a, points[j])**2
                    for a, j in zip(inputs, p)), p))
        ordered_points = points[list(order)]
        other = [_point(p) for j, p in enumerate(updated) if j not in group and _point(p) is not None
                 and type(p.get('score')) in (int, float) and p['score'] >= 5]
        if (not all(0 <= x < image.shape[1] and 0 <= y < image.shape[0] for x, y in ordered_points)
                or any(math.dist(a, b) <= 1.5 for a in ordered_points for b in other)):
            receipt['reason'] = 'refined_component_overlaps_other_or_image_boundary'
            receipts.append(receipt)
            continue
        indices = [2*j+k for j in order for k in (0, 1)]
        joint = variance_scale * np.asarray(fit['joint_center_covariance_px2'], dtype=float)[np.ix_(indices, indices)]
        exported = export_pair(ordered_points, joint, inverse_k)
        replacements = []
        for slot, location in zip(group, exported['locations'], strict=True):
            replacements.append((slot, {**deepcopy(peaks[slot]), 'location': {
                **location, 'residual_rms_adu': fit['residual_rms_adu']}}))
        check_deadline()
        for slot, replacement in replacements:
            updated[slot] = replacement
        receipt.update(accepted=True, reason=None, component_assignment=list(order),
                       covariance_bridge=exported, residual_provenance=fit['residual_provenance'])
        receipts.append(receipt)
    check_deadline()
    if len(updated) != len(peaks):
        raise AssertionError('Refinement changed the detection count')
    return updated, receipts
