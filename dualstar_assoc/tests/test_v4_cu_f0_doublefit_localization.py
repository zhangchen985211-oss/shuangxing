import numpy as np

import probe_v4_cu_f0_psf_toy_20261124 as toy
from v4_cu_f0_doublefit_localization_20261124 import predict


def test_localization_extension_preserves_frozen_fit_decisions_and_coordinates():
    plan = toy._plan()
    for i in (36, 72, 144, 216, 288, 360, 432, 504, 575, 647):
        raw, _ = toy._render(plan[i], i)
        extended = predict(raw, toy)
        original = toy._predict(raw)
        for field in ("accepted", "reason", "weighted_loss_improvement", "fitted_separation_px",
                      "weaker_to_stronger", "worst_local_center_std_px", "points"):
            assert extended.get(field) == original.get(field)
        if extended["accepted"]:
            covariances = [np.asarray(matrix) for matrix in extended["component_covariance_px2"]]
            assert len(covariances) == 2
            assert all(np.linalg.eigvalsh(matrix)[0] > 0 for matrix in covariances)
        else:
            assert extended.get("component_covariance_px2") is None
