"""Experimental exact 31x31 median backend for uint16 F0 images.

The frozen F0 implementation does not use this backend. It is eligible for a
new configuration only after equality and end-to-end DEV resource checks.
"""

import cv2
import numpy as np
from scipy.ndimage import median_filter


def reflect_median(image, size=31):
    """Return (float32 background, backend), with exact fallback.

    In an odd-sized window, median commutes with monotone clipping/translation.
    For any interior uint8 result the inverse is unique; an ambiguous end of
    the encoded band triggers SciPy on the original uint16 values. Explicit
    symmetric padding gives the same edge convention as SciPy's reflect.
    """
    if image.dtype != np.uint16 or image.ndim != 2 or not image.size:
        raise ValueError('Expected a nonempty uint16 frame')
    if type(size) is not int or size < 3 or size % 2 != 1:
        raise ValueError('Expected an odd median window >= 3')

    def reference():
        return median_filter(image.astype(np.float32), size=size, mode='reflect'), 'scipy_reflect'

    if size != 31:
        return reference()
    counts = np.bincount(image.ravel(), minlength=65536)
    center = int(np.searchsorted(counts.cumsum(), image.size // 2, side='right'))
    lo = min(max(center - 127, 0), 65535 - 255)
    hi = lo + 255
    encoded = np.clip(image.astype(np.int32) - lo, 0, 255).astype(np.uint8)
    radius = size // 2
    padded = np.pad(encoded, radius, mode='symmetric')
    med = cv2.medianBlur(padded, size)[radius:-radius, radius:-radius]
    if (counts[:lo].any() and (med == 0).any()) or (counts[hi+1:].any() and (med == 255).any()):
        return reference()
    return med.astype(np.float32) + np.float32(lo), 'cv2_uint8_checked_inverse'
