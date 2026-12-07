"""CPU F0 detection, subpixel localization, and bearing covariance."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter
from scipy.optimize import least_squares

from dualstar.io.v4_reader import PublicCamera


@dataclass(frozen=True)
class F0Config:
    background_window: int = 31
    mad_scale: float = 1.4826
    noise_floor_adu: float = 1.0
    filter_sigma_px: float = 0.9
    thresholds: tuple[float, ...] = (4., 5., 6.)
    nms_radius_px: int = 2
    edge_margin_px: int = 4
    fit_window: int = 7
    min_width_px: float = 0.35
    max_width_px: float = 3.0
    max_nfev: int = 80
    max_jacobian_condition: float = 1e8
    saturation_adu: int = 65535

    def __post_init__(self):
        for size in (self.background_window, self.fit_window):
            if type(size) is not int or size < 3 or size % 2 != 1:
                raise ValueError("F0 windows must be odd integers >= 3")
        if (type(self.edge_margin_px) is not int or self.edge_margin_px < self.fit_window // 2
                or type(self.nms_radius_px) is not int or self.nms_radius_px < 1
                or type(self.max_nfev) is not int or self.max_nfev < 1
                or type(self.saturation_adu) is not int or not 1 <= self.saturation_adu <= 65535):
            raise ValueError("Invalid F0 margins, fit budget or saturation level")
        scales = (self.mad_scale, self.noise_floor_adu, self.filter_sigma_px, self.min_width_px,
                  self.max_width_px, self.max_jacobian_condition, *self.thresholds)
        if (not self.thresholds or not all(math.isfinite(s) and s > 0 for s in scales)
                or any(a >= b for a, b in zip(self.thresholds, self.thresholds[1:]))
                or not self.min_width_px < self.filter_sigma_px < self.max_width_px
                or self.max_jacobian_condition < 1):
            raise ValueError("Invalid F0 scales, width bounds or threshold order")


def _peaks(image, config):
    size = config.background_window
    background = median_filter(image, size=size, mode="reflect")
    response = gaussian_filter(image - background, config.filter_sigma_px, mode="reflect")
    floor = config.noise_floor_adu * config.thresholds[0]
    vs, us = np.nonzero((response >= floor) & (response == maximum_filter(response, size=3, mode="reflect")))

    # Exact patch MAD about that patch's median; only peaks can pass the threshold.
    radius = size // 2
    patches = np.lib.stride_tricks.sliding_window_view(np.pad(image, radius, mode="symmetric"), (size, size))
    peaks = []
    for start in range(0, len(vs), 256):
        v, u = vs[start:start + 256], us[start:start + 256]
        deviations = np.abs(patches[v, u] - background[v, u, None, None]).reshape(len(v), -1)
        noise = np.maximum(config.mad_scale * np.median(deviations, axis=1), config.noise_floor_adu)
        ratios = response[v, u] / noise
        peaks.extend((float(s), int(i), int(j), float(n)) for s, i, j, n in zip(ratios, v, u, noise)
                     if s >= config.thresholds[0])

    # Score-first NMS is shared across the threshold grid, making it nested.
    rad = config.nms_radius_px
    offsets = sorted((dv * dv + du * du, dv, du) for dv in range(-rad, rad + 1)
                     for du in range(-rad, rad + 1) if dv * dv + du * du <= rad * rad)
    kept = {}
    for score, v, u, noise in sorted(peaks, key=lambda p: (-p[0], p[1], p[2])):
        for _, dv, du in offsets:
            if (v + dv, u + du) in kept:
                kept[v + dv, u + du]["nms_suppressed_peaks"] += 1
                break
        else:
            kept[v, u] = {"seed_u": u, "seed_v": v, "score": score, "noise_adu": noise,
                          "peak_adu": float(image[v, u]), "local_background_adu": float(background[v, u]),
                          "filtered_peak_adu": float(response[v, u]), "nms_suppressed_peaks": 0}
    return list(kept.values())


def _bearing(u, v, covariance, inv_k):
    direction = inv_k @ [u, v, 1.]
    length = np.linalg.norm(direction)
    b = direction / length
    # Project camera +x (or, near the x axis, +y) into the bearing tangent plane.
    axis = np.eye(3)[0 if abs(b[0]) < 0.9 else 1]
    e_u = axis - (axis @ b) * b
    e_u /= np.linalg.norm(e_u)
    basis = np.column_stack((e_u, np.cross(b, e_u)))
    jac = basis.T @ inv_k[:, :2] / length
    return b, basis, jac @ covariance @ jac.T


def _localize(image, peak, inv_k, config):
    u, v = peak["seed_u"], peak["seed_v"]
    height, width = image.shape
    margin, rad = config.edge_margin_px, config.fit_window // 2
    patch = image[max(0, v-rad):v+rad+1, max(0, u-rad):u+rad+1]
    edge = not (margin <= u < width - margin and margin <= v < height - margin)
    saturated = bool(np.any(patch >= config.saturation_adu))
    flags = {"edge": edge, "saturated": saturated, "merged": bool(peak["nms_suppressed_peaks"])}
    result = {**peak, "flags": flags, "location": None, "status": "ok"}
    if edge or saturated:
        return {**result, "status": "edge" if edge else "saturated"}

    y, x = np.mgrid[-rad:rad+1, -rad:rad+1].reshape(2, -1)
    z = patch.ravel().astype(np.float64)

    def model(p):
        cx, cy, amplitude, sigma, bg = p
        dx, dy = x - cx, y - cy
        d2 = dx**2 + dy**2
        kernel = np.exp(-0.5 * d2 / sigma**2)
        return kernel, amplitude * kernel, dx, dy, d2

    def residual(p):
        return model(p)[1] + p[-1] - z

    def jacobian(p):
        kernel, signal, dx, dy, d2 = model(p)
        sigma = p[3]
        return np.column_stack((signal * dx / sigma**2, signal * dy / sigma**2,
                                kernel, signal * d2 / sigma**3, np.ones_like(kernel)))

    bg0 = peak["local_background_adu"]
    start = [0., 0., max(peak["peak_adu"] - bg0, config.noise_floor_adu), config.filter_sigma_px, bg0]
    fit = least_squares(residual, start, jac=jacobian, max_nfev=config.max_nfev,
                        bounds=([-2*rad, -2*rad, 0., config.min_width_px, -np.inf],
                                [2*rad, 2*rad, np.inf, config.max_width_px, np.inf]))
    if not fit.success:
        return {**result, "status": "fit_not_converged"}
    cx, cy, amplitude, sigma, bg = map(float, fit.x)
    if max(abs(cx), abs(cy)) > rad:
        return {**result, "status": "fit_outside_window"}
    _, singular, vt = np.linalg.svd(fit.jac, full_matrices=False)
    if singular[-1] <= singular[0] / config.max_jacobian_condition:
        return {**result, "status": "singular_covariance"}
    if fit.active_mask[2] or fit.active_mask[3]:
        return {**result, "status": "fit_at_bound"}

    sse = float(fit.fun @ fit.fun)
    variance = max(sse / (len(z) - len(fit.x)), peak["noise_adu"]**2)
    cov_xy = variance * ((vt.T / singular**2) @ vt)[:2, :2]
    b, basis, cov_b = _bearing(u + cx, v + cy, cov_xy, inv_k)
    covariances = [(c + c.T) / 2. for c in (cov_xy, cov_b)]
    if not all(np.isfinite(c).all() and np.linalg.eigvalsh(c)[0] > 0 for c in covariances):
        return {**result, "status": "singular_covariance"}
    return {**result, "location": {"u": u + cx, "v": v + cy, "amplitude_adu": amplitude,
                                  "width_px": sigma, "fit_background_adu": bg,
                                  "residual_rms_adu": math.sqrt(sse / len(z)),
                                  "covariance_px2": covariances[0].tolist(), "bearing": b.tolist(),
                                  "tangent_basis": basis.tolist(),
                                  "covariance_tangent_rad2": covariances[1].tolist()}}


def detect_frame(image, camera: PublicCamera, config: F0Config = F0Config()) -> list[dict]:
    """Detect at the lowest grid threshold; higher thresholds filter on ``score``."""
    if image.dtype != np.uint16 or image.shape != (camera.height, camera.width):
        raise ValueError("F0 expects one uint16 camera frame")
    frame = image.astype(np.float32)
    inverse = np.linalg.inv(camera.intrinsics)
    return [_localize(frame, p, inverse, config) for p in _peaks(frame, config)]
