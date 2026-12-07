"""Versioned exact-background F0 candidate. Frozen v1 F0 remains unchanged."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from dualstar.f0 import F0Config, _localize
from dualstar.f0_background_exact import reflect_median


# V1 scoring, MAD, NMS and localization are preserved; only the background
# backend changes. The separate version preserves all V1 source commitments.
def _peaks_from_background(image, config, background):
    size = config.background_window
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



def detect_frame(image, camera, config=F0Config()):
    if image.dtype != np.uint16 or image.shape != (camera.height, camera.width):
        raise ValueError("F0 expects one uint16 camera frame")
    background, _ = reflect_median(image, config.background_window)
    frame = image.astype(np.float32)
    inverse = np.linalg.inv(camera.intrinsics)
    return [_localize(frame, p, inverse, config) for p in _peaks_from_background(frame, config, background)]
