"""Experimental joint refit for two original peaks converging to one centroid.

This is an isolated image frontend probe, not a replacement of frozen F0.
No labels, sensor poses, ephemerides or target count are accepted as input.
"""

from itertools import permutations
import math

import numpy as np

from dualstar.f0 import _bearing
from v4_cu_f0_doublefit_localization_20261124 import predict
from v4_cu_f0_doublefit_worker_20261124 import BASE, _cluster, _point


def candidate_groups(peaks, minimum_separation_px):
    """Use the existing cluster radius and existing split-resolution limit."""
    usable = [i for i, p in enumerate(peaks) if p['status'] == 'ok' and p['score'] >= BASE]
    groups = []
    for group in _cluster(peaks, usable):
        if len(group) != 2:
            continue
        a, b = (peaks[i] for i in group)
        if any('doublefit_parent' in p or 'jointfit_parents' in p for p in (a, b)):
            continue
        if any(p['flags'][flag] for p in (a, b) for flag in ('edge', 'saturated', 'merged')):
            continue
        if any(type(p.get(k)) is not int for p in (a, b) for k in ('seed_u', 'seed_v')):
            continue
        if (a['seed_u'], a['seed_v']) == (b['seed_u'], b['seed_v']):
            continue
        if math.dist(_point(a), _point(b)) < minimum_separation_px:
            groups.append(group)
    return groups


def refit_duplicate_groups(image, peaks, inv_k, model):
    """Replace a qualifying pair only after all unchanged fit/quality gates pass.

    The fitter is the frozen 20261124 two-PSF estimator. A failed attempt
    preserves both original peaks. Each accepted component must remain near
    its own original image seed; no detection is fabricated from a track.
    Replacement preserves list indices and detection count.
    """
    output = list(peaks)
    attempts = []
    usable = [i for i, p in enumerate(peaks) if p['status'] == 'ok' and p['score'] >= BASE]
    for group in candidate_groups(peaks, model.MIN_SEP):
        parent = group[0]  # Existing cluster order: score descending, then index.
        u, v = _point(peaks[parent])
        x, y = int(round(u)), int(round(v))
        receipt = {'source_detections': list(group), 'crop_center_px': [x, y],
                   'original_separation_px': math.dist(*(_point(peaks[i]) for i in group))}
        if x < 5 or y < 5 or x >= image.shape[1] - 5 or y >= image.shape[0] - 5:
            attempts.append({**receipt, 'accepted': False, 'reason': 'crop_boundary'})
            continue
        fit = predict(image[y-5:y+6, x-5:x+6], model)
        reason = fit['reason']
        pair = [(x + p, y + q) for p, q in fit['points']] if fit['accepted'] else []
        receipt.update({k: fit.get(k) for k in ('weighted_loss_improvement', 'fitted_separation_px',
                                               'worst_local_center_std_px')})
        assigned = None
        if pair:
            others = [_point(output[j]) for j in usable if j not in group]
            if min(math.dist(p, (u, v)) for p in pair) > 1.5:
                reason = 'no_component_near_parent'
            elif any(math.dist(p, q) <= 1.5 for p in pair for q in others):
                reason = 'overlaps_other_detection'
            seeds = [(peaks[i]['seed_u'], peaks[i]['seed_v']) for i in group]
            assigned = min(permutations((0, 1)),
                           key=lambda order: (sum(math.dist(seed, pair[c]) ** 2
                                                  for seed, c in zip(seeds, order)), order))
            if reason is None and any(math.dist(seed, pair[c]) > 1.5 for seed, c in zip(seeds, assigned)):
                reason = 'component_not_near_own_seed'
        replacements = {}
        if pair and reason is None:
            for index, component in zip(group, assigned):
                covariance = np.asarray(fit['component_covariance_px2'][component], dtype=float)
                covariance = (covariance + covariance.T) / 2
                direction, basis, tangent = _bearing(*pair[component], covariance, inv_k)
                tangent = (tangent + tangent.T) / 2
                if (not np.isfinite(covariance).all() or not np.isfinite(tangent).all()
                        or np.linalg.eigvalsh(covariance)[0] <= 0 or np.linalg.eigvalsh(tangent)[0] <= 0):
                    reason = 'invalid_component_covariance'
                    break
                replacements[index] = {
                    'status': 'ok', 'score': peaks[index]['score'],
                    'seed_u': peaks[index]['seed_u'], 'seed_v': peaks[index]['seed_v'],
                    'jointfit_parents': list(group), 'jointfit_component': component,
                    'flags': {'edge': False, 'saturated': False, 'merged': False},
                    'location': {'u': pair[component][0], 'v': pair[component][1],
                                 'covariance_px2': covariance.tolist(), 'bearing': direction.tolist(),
                                 'tangent_basis': basis.tolist(), 'covariance_tangent_rad2': tangent.tolist(),
                                 'residual_rms_adu': fit['residual_rms_adu']}}
        accepted = pair != [] and reason is None
        if accepted:
            for index, peak in replacements.items():
                output[index] = peak
        attempts.append({**receipt, 'accepted': accepted, 'reason': reason,
                         'fitted_locations_px': [list(p) for p in pair] if pair else None,
                         'seed_component_assignment': list(assigned) if assigned is not None else None})
    return output, attempts
