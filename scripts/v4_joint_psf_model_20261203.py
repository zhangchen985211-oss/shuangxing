"""Isolated seed-pair PSF fitting with a joint center covariance.

Only image pixels, image-derived seed positions and background noise enter
this module. It is not connected to the production detection/tracking path.
"""

from functools import lru_cache
from itertools import permutations
import math

import numpy as np
from scipy.optimize import least_squares


SHAPES = ('fixed_width', 'shared_shape')
SIDE, FLUX_UNIT = 11, 10000.


def configuration():
    return {'crop_side_px': SIDE, 'integration_order': 3, 'models': list(SHAPES),
            'fixed_sigma_px': .9, 'shape_sigma_bounds_px': [.55, 1.6],
            'shape_shear_bounds': [-.8, .8], 'center_bounds_px': [-4., 4.],
            'min_separation_px': .65, 'min_component_flux': .12,
            'min_weak_to_strong_ratio': .25, 'min_bic_adjusted_improvement': 40.,
            'max_center_sigma_px': .25, 'max_reduced_weighted_loss': 2.,
            'seed_to_component_max_px': 1.5, 'background_bound_halfwidth_adu': 18.,
            'max_nfev': 80, 'center_covariance': 'full_4x4_marginal_with_nuisance_parameters',
            'covariance_scale': 'max_1_reduced_weighted_loss',
            'weights': 'observed_source_signal_plus_image_derived_background_noise_variance',
            'starts': 'image_seeds_then_four_angular_starts_about_single_fit',
            'tie_break': 'cost_then_start_index', 'numeric_fit_failure': 'refuse_no_partial_output'}


@lru_cache(maxsize=1)
def grid():
    q, w = np.polynomial.legendre.leggauss(3)
    y, x = np.mgrid[-5:6, -5:6]
    return (x.reshape(-1, 1, 1) + q[None, :, None] / 2,
            y.reshape(-1, 1, 1) + q[None, None, :] / 2,
            w[:, None] * w[None, :] / 4)


def component(x, y, sx, sy, shear):
    u, v, weight = grid()
    dx = u - x
    a, b = dx / sx, (v - y - shear * dx) / sy
    value = weight * np.exp(-.5 * (a*a + b*b)) / (2 * math.pi * sx * sy)
    factors = (a / sx - shear * b / sy, b / sy, (a*a - 1) / sx,
               (b*b - 1) / sy, dx * b / sy)
    return value.sum(axis=(1, 2)), [np.sum(value * k, axis=(1, 2)) for k in factors]


def model_and_jacobian(p, mode):
    if mode == 'single':
        x, y, flux, sx, sy, shear, bg = p
        value, derivatives = component(x, y, sx, sy, shear)
        jac = np.column_stack((flux * FLUX_UNIT * derivatives[0], flux * FLUX_UNIT * derivatives[1],
                               value * FLUX_UNIT, *(flux * FLUX_UNIT * d for d in derivatives[2:]),
                               np.ones(SIDE**2)))
        return value * flux * FLUX_UNIT + bg, jac
    if mode not in SHAPES:
        raise ValueError('Unknown PSF shape model')
    sx, sy, shear = p[6:9] if mode == 'shared_shape' else (.9, .9, 0.)
    values, kernels, partials = [], [], []
    for offset in (0, 3):
        value, derivative = component(p[offset], p[offset+1], sx, sy, shear)
        values.append(value * p[offset+2] * FLUX_UNIT)
        kernels.append(value)
        partials.append(derivative)
    columns = []
    for index, offset in enumerate((0, 3)):
        columns.extend((partials[index][0] * p[offset+2] * FLUX_UNIT,
                        partials[index][1] * p[offset+2] * FLUX_UNIT, kernels[index] * FLUX_UNIT))
    if mode == 'shared_shape':
        columns.extend((partials[0][j] * p[2] + partials[1][j] * p[5]) * FLUX_UNIT for j in (2, 3, 4))
    columns.append(np.ones(SIDE**2))
    return values[0] + values[1] + p[-1], np.column_stack(columns)


def predict_pair(image, seeds_xy, background_sigma, shape_model):
    cfg = configuration()
    seeds = np.asarray(seeds_xy, dtype=float)
    if (shape_model not in SHAPES or image.ndim != 2 or image.dtype != np.uint16
            or seeds.shape != (2, 2) or not np.isfinite(seeds).all()
            or not math.isfinite(background_sigma) or background_sigma <= 0):
        raise ValueError('Expected an image, two image-derived seeds and positive background noise')
    center = np.rint(seeds.mean(axis=0)).astype(int)
    x, y = map(int, center)
    if x < 5 or y < 5 or x >= image.shape[1] - 5 or y >= image.shape[0] - 5:
        return {'accepted': False, 'reason': 'crop_boundary'}
    raw = image[y-5:y+6, x-5:x+6].astype(float)
    bg = float(np.median(np.r_[raw[0], raw[-1], raw[1:-1, 0], raw[1:-1, -1]]))
    pixels = raw.ravel()
    weights = 1 / np.sqrt(np.maximum(pixels - bg, 0.) + background_sigma**2)
    flux = float(np.clip(np.maximum(pixels - bg, 0.).sum() / FLUX_UNIT, .02, 6.))
    v, u = np.unravel_index(np.argmax(raw), raw.shape)
    peak_xy = np.clip(np.array([u, v], dtype=float) - 5, -3.9, 3.9)
    lo1, hi1 = [-4., -4., .005, .55, .55, -.8, bg-18.], [4., 4., 8., 1.6, 1.6, .8, bg+18.]
    lo2, hi2 = [-4., -4., .005, -4., -4., .005], [4., 4., 8., 4., 4., 8.]
    if shape_model == 'shared_shape':
        lo2 += [.55, .55, -.8]
        hi2 += [1.6, 1.6, .8]
    lo2 += [bg-18.]
    hi2 += [bg+18.]

    def fit(start, lower, upper, mode):
        cache_p, cache_result = None, None

        def evaluate(p):
            nonlocal cache_p, cache_result
            if cache_p is None or not np.array_equal(p, cache_p):
                cache_p, cache_result = p.copy(), model_and_jacobian(p, mode)
            return cache_result

        return least_squares(lambda p: weights * (evaluate(p)[0] - pixels), start,
                             jac=lambda p: weights[:, None] * evaluate(p)[1],
                             bounds=(lower, upper), max_nfev=cfg['max_nfev'], x_scale='jac')

    try:
        one = fit([*peak_xy, flux, .9, .9, 0., bg], lo1, hi1, 'single')
        if not one.success:
            return {'accepted': False, 'reason': 'single_fit_failure', 'nfev_single': one.nfev}
        starts = [np.clip(seeds - center, -3.9, 3.9)]
        for angle in np.arange(4) * math.pi / 4:
            delta = np.array([math.cos(angle), math.sin(angle)])
            starts.append(np.clip([one.x[:2] - delta, one.x[:2] + delta], -3.9, 3.9))
        fits = []
        for ordinal, points in enumerate(starts):
            start = [*points[0], flux/2, *points[1], flux/2]
            if shape_model == 'shared_shape':
                start += list(one.x[3:6])
            start += [bg]
            result = fit(start, lo2, hi2, shape_model)
            if result.success:
                fits.append((result.cost, ordinal, result))
        if not fits:
            return {'accepted': False, 'reason': 'dual_fit_failure', 'nfev_single': one.nfev}
        _, start_index, best = min(fits, key=lambda item: item[:2])
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return {'accepted': False, 'reason': 'numeric_fit_failure'}
    p = best.x
    points = np.array([p[:2], p[3:5]]) + center
    delta = float(2 * (one.cost - best.cost))
    penalty = (p.size - one.x.size) * math.log(pixels.size)
    separation = float(np.linalg.norm(points[0] - points[1]))
    weak, strong = sorted((p[2], p[5]))
    assignment = min(permutations((0, 1)),
                     key=lambda order: (sum(np.linalg.norm(seed - points[j])**2
                                            for seed, j in zip(seeds, order)), order))
    reduced = float(2 * best.cost / (pixels.size - p.size))
    reason = ('loss_improvement' if delta - penalty < cfg['min_bic_adjusted_improvement'] else
              'component_flux' if weak < .12 or weak/strong < .25 else
              'separation' if separation < .65 else
              'fit_boundary' if np.any(best.active_mask) else
              'component_not_near_seed' if any(np.linalg.norm(seed - points[j]) > 1.5
                                               for seed, j in zip(seeds, assignment)) else
              'model_residual' if reduced > cfg['max_reduced_weighted_loss'] else None)
    covariance = None
    worst_std = None
    if reason is None:
        _, singular, vt = np.linalg.svd(best.jac, full_matrices=False)
        if singular[-1] <= singular[0] * 1e-8:
            reason = 'singular_covariance'
        else:
            full_cov = ((vt.T / singular**2) @ vt) * max(1., reduced)
            indices = [0, 1, 3, 4]
            covariance = full_cov[np.ix_(indices, indices)]
            covariance = (covariance + covariance.T) / 2
            if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance)[0] <= 0:
                reason = 'invalid_covariance'
            else:
                worst_std = math.sqrt(max(np.linalg.eigvalsh(covariance[i:i+2, i:i+2])[-1] for i in (0, 2)))
                if worst_std > cfg['max_center_sigma_px']:
                    reason = 'center_uncertainty'
    return {'accepted': reason is None, 'reason': reason, 'points_px': points.tolist(),
            'joint_center_covariance_px2': covariance.tolist() if reason is None else None,
            'worst_center_sigma_px': worst_std, 'weighted_loss_improvement': delta,
            'bic_parameter_penalty': penalty, 'bic_adjusted_improvement': delta - penalty,
            'reduced_weighted_loss': reduced, 'fitted_separation_px': separation,
            'weak_to_strong_flux_ratio': float(weak/strong), 'seed_assignment': list(assignment),
            'shape_parameters': list(map(float, p[6:9])) if shape_model == 'shared_shape' else [.9, .9, 0.],
            'successful_starts': len(fits), 'selected_start': start_index,
            'nfev_single': one.nfev, 'nfev_selected': best.nfev}
