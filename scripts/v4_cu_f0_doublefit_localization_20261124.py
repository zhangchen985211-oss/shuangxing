"""The toy-registered constrained two-PSF estimator with component covariance."""

import math

import numpy as np
from scipy.optimize import least_squares


def predict(raw, toy):
    """Return the frozen toy decision/coordinates and covariance per component."""
    pixels = raw.astype(float)
    bg = float(np.median(np.hstack((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))))
    z = pixels.ravel()
    weight = 1 / np.sqrt(np.maximum(z - bg, 0.) + toy.READ_E**2)
    centroid = np.unravel_index(np.argmax(z), pixels.shape)[::-1]
    u, v = (np.clip(x - toy.SIDE // 2, -2.5, 2.5) for x in centroid)
    flux = np.clip(np.maximum(z - bg, 0.).sum() / toy.FLUX_UNIT, .02, 6.)
    lo1, hi1 = [-4., -4., .005, .55, .55, -.8, bg-18], [4., 4., 8., 1.6, 1.6, .8, bg+18]
    lo2, hi2 = [-4., -4., .005, -4., -4., .005, bg-18], [4., 4., 8., 4., 4., 8., bg+18]

    def fit(start, lo, hi, two):
        return least_squares(lambda p: weight * (toy._model(p, two, False) - z), start,
                             jac=lambda p: weight[:, None] * toy._model(p, two, True),
                             bounds=(lo, hi), max_nfev=toy.ITERATIONS, x_scale="jac")

    one = fit([u, v, flux, toy.SIGMA, toy.SIGMA, 0., bg], lo1, hi1, False)
    if not one.success:
        return {"accepted": False, "reason": "single_fit_failure"}
    two = []
    for angle in np.arange(4) * (math.pi / 4):
        dx, dy = math.cos(angle), math.sin(angle)
        start = [np.clip(one.x[0]-dx, -3.9, 3.9), np.clip(one.x[1]-dy, -3.9, 3.9), .5*flux,
                 np.clip(one.x[0]+dx, -3.9, 3.9), np.clip(one.x[1]+dy, -3.9, 3.9), .5*flux, bg]
        candidate = fit(start, lo2, hi2, True)
        if candidate.success:
            two.append(candidate)
    if not two:
        return {"accepted": False, "reason": "dual_fit_failure"}
    best = min(two, key=lambda candidate: candidate.cost)
    p = best.x
    delta = 2 * (one.cost - best.cost)
    separation = math.hypot(p[0]-p[3], p[1]-p[4])
    weak, strong = sorted((p[2], p[5]))
    reason = ("loss_improvement" if delta < toy.MIN_DELTA_W else "component_flux"
              if weak < toy.MIN_FLUX or weak/strong < toy.MIN_RATIO else "separation"
              if not toy.MIN_SEP <= separation <= toy.MAX_SEP else "fit_boundary"
              if np.any(best.active_mask) else None)
    worst_std = None
    component_covariance = None
    if reason is None:
        _, singular, vt = np.linalg.svd(best.jac, full_matrices=False)
        if singular[-1] <= singular[0] * 1e-8:
            reason = "singular"
        else:
            cov = ((vt.T / singular**2) @ vt) * max(1., 2*best.cost / (toy.SIDE**2 - p.size))
            components = [(cov[i:i+2, i:i+2] + cov[i:i+2, i:i+2].T) / 2 for i in (0, 3)]
            worst_std = float(math.sqrt(max(np.linalg.eigvalsh(component)[-1] for component in components)))
            if worst_std > toy.MAX_CENTER_STD:
                reason = "center_uncertainty"
            else:
                component_covariance = [component.tolist() for component in components]
    return {"accepted": reason is None, "reason": reason, "weighted_loss_improvement": float(delta),
            "fitted_separation_px": separation, "weaker_to_stronger": float(weak/strong),
            "worst_local_center_std_px": worst_std, "points": [p[:2].tolist(), p[3:5].tolist()],
            "component_covariance_px2": component_covariance,
            "residual_rms_adu": float(np.sqrt(np.mean((toy._model(p, True, False) - z)**2)))}
