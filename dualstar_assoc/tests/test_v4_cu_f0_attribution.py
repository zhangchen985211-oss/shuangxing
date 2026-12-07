import numpy as np
import pytest

from dualstar.f0 import F0Config
from dualstar.f0_exact import detect_frame
from dualstar.io.v4_reader import PublicCamera
from score_v4_cu_f0_threshold4_attribution_20261124 import _miss_stage
from v4_cu_f0_attribution_worker import stages


def _seed(score):
    return {"seed_u": 2, "seed_v": 2, "score": score}


def _fit(status="ok", loc=(2., 2.)):
    return {**_seed(10.), "status": status, "location": {"u": loc[0], "v": loc[1]}}


@pytest.mark.parametrize("stage,seeds,peaks", [
    ("no_local_maximum_at_4", [], []),
    ("threshold_5", [_seed(4.8)], []),
    ("nms_at_5", [_seed(8.)], []),
    ("localization_rejected", [_seed(8.)], [_fit("edge")]),
    ("localization_displaced", [_seed(8.)], [_fit(loc=(4., 2.))]),
    ("within_radius_but_unassigned", [_seed(8.)], [_fit()]),
])
def test_miss_is_classified_at_actual_stage(stage, seeds, peaks):
    assert _miss_stage({"pre_nms_ge4": seeds, "baseline_5": peaks}, (2., 2.))["stage"] == stage


def test_artificial_bright_peak_matches_frozen_f0_and_is_unchanged_by_lower_threshold():
    y, x = np.indices((41, 53))
    frame = np.rint(20 + 1200 * np.exp(-((y - 19.8)**2 + (x - 22.2)**2) / (2 * .9**2))).astype(np.uint16)
    camera = PublicCamera(np.array([[65., 0., 26.], [0., 65., 20.], [0., 0., 1.]]), 53, 41, .05)
    cfg = F0Config(thresholds=(5.,))
    result = stages(frame, np.linalg.inv(camera.intrinsics), cfg)
    assert len(result["pre_nms_ge4"]) == 1
    assert result["baseline_5"] == detect_frame(frame, camera, cfg) == result["probe_4"]
