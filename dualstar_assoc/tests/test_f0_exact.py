import cv2
import numpy as np
import pytest

from dualstar.f0 import F0Config, detect_frame as reference
from dualstar.f0_exact import detect_frame
from dualstar.io.v4_reader import PublicCamera


@pytest.mark.parametrize('hard_clip', (False, True))
def test_exact_detector_keeps_peaks_covariance_and_flags(hard_clip):
    cv2.setNumThreads(1)
    h, w = 43, 69
    camera = PublicCamera(np.array([[60., 0., 34.], [0., 60., 21.], [0., 0., 1.]]), w, h, .1)
    y, x = np.indices((h, w))
    a = np.random.default_rng(4).integers(90, 95, (h, w), dtype=np.uint16)
    if hard_clip:
        a[:, :w//3] += 5000
    a += np.rint(950*np.exp(-((y-18.2)**2 + (x-35.4)**2)/(2*.9**2))).astype(np.uint16)
    a[7, 11] = 65535
    cfg = F0Config(thresholds=(5.,))
    old = reference(a, camera, cfg)
    assert old and detect_frame(a, camera, cfg) == old
