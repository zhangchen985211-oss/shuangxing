import cv2
import numpy as np
import pytest
from scipy.ndimage import median_filter

from dualstar.f0_background_exact import reflect_median


@pytest.mark.parametrize('shape,lo,hi', [((3, 4), 0, 12), ((37, 55), 100, 150), ((65, 33), 65370, 65535)])
def test_uint8_backend_matches_full_float32_median_and_reflect_edges(shape, lo, hi):
    cv2.setNumThreads(1)
    image = np.random.default_rng(9).integers(lo, hi + 1, size=shape, dtype=np.uint16)
    # Sparse saturated and zero pixels cannot change a non-extreme mapped median.
    image[0, 0], image[-1, -1] = 0, 65535
    fast, backend = reflect_median(image)
    reference = median_filter(image.astype(np.float32), size=31, mode='reflect')
    assert backend == 'cv2_uint8_checked_inverse'
    assert fast.dtype == np.float32 and np.array_equal(fast, reference)


@pytest.mark.parametrize('high_majority', (False, True))
def test_large_bimodal_patch_uses_exact_fallback_for_both_clip_sides(high_majority):
    image = np.zeros((49, 71), dtype=np.uint16)
    image[:, :(50 if high_majority else 25)] = 10000
    actual, backend = reflect_median(image)
    assert backend == 'scipy_reflect'
    assert np.array_equal(actual, median_filter(image.astype(np.float32), size=31, mode='reflect'))


def test_nondefault_window_and_invalid_inputs():
    a = np.arange(48, dtype=np.uint16).reshape(6, 8)
    x, backend = reflect_median(a, 5)
    assert backend == 'scipy_reflect' and np.array_equal(x, median_filter(a, 5, mode='reflect'))
    for image, size in ((a.astype(float), 31), (a.ravel(), 31), (a[:0], 31), (a, 30)):
        with pytest.raises(ValueError):
            reflect_median(image, size)
