from copy import deepcopy

import numpy as np
import pytest

import v4_cu_f0_doublefit_full_tracking_worker_20261124 as worker
from audit_v4_cu_f0_doublefit_full_tracking_20261124 import _check_frame, _identity_covered


def _peak(u, v, score=10.0):
    return {"status": "ok", "score": score, "location": {"u": u, "v": v}}


def test_split_preserves_parent_rule_and_propagates_component_covariance(monkeypatch):
    image = np.zeros((32, 32), dtype=np.uint16)
    image[12, 12] = 100
    covariance = [[[0.05, 0.01], [0.01, 0.07]], [[0.07, -0.01], [-0.01, 0.08]]]

    def fit(raw, _):
        assert raw.shape == (11, 11)
        if raw[5, 5] == 0:
            return {"accepted": False, "reason": "loss_improvement"}
        return {"accepted": True, "reason": None, "points": [[-0.7, 0.0], [1.0, 0.0]],
                "component_covariance_px2": covariance, "residual_rms_adu": 2.0}

    monkeypatch.setattr(worker, "predict", fit)
    source = [_peak(12.0, 12.0), _peak(23.0, 24.0)]
    result, attempts = worker.refit_frame(image, source, np.diag([0.001, 0.001, 1.0]), None)
    assert [a["accepted"] for a in attempts] == [True, False]
    assert result[2] == source[1]
    for i, uv in enumerate(((11.3, 12.0), (13.0, 12.0))):
        stripped = worker.strip_split(result[i])
        assert stripped == {**_peak(*uv), "doublefit_parent": 0}
        loc = result[i]["location"]
        assert loc["covariance_px2"] == covariance[i]
        assert np.linalg.eigvalsh(loc["covariance_tangent_rad2"])[0] > 0
        assert np.linalg.norm(loc["bearing"]) == pytest.approx(1.0)

    frame = {"camera": "A", "frame": 23, "timestamp_s": 46.0, "peaks": source}
    receipt = {"camera": "A", "frame": 23, "attempts": attempts}
    candidate = {**frame, "peaks": result}
    _check_frame(frame, candidate, receipt)
    bad = deepcopy(candidate)
    bad["peaks"][0]["location"]["covariance_px2"][0][0] = -1.0
    with pytest.raises(ValueError, match="split covariance"):
        _check_frame(frame, bad, receipt)


def test_nearby_resolved_peaks_are_not_split_and_frame_audit_rejects_any_change(monkeypatch):
    def unexpected(*args):
        pytest.fail("A group with two eligible F0 peaks is not fitted")

    monkeypatch.setattr(worker, "predict", unexpected)
    peaks = [_peak(12.0, 12.0), _peak(13.0, 12.0)]
    assert worker.refit_frame(np.zeros((30, 30)), peaks, np.eye(3), None) == (peaks, [])
    frame = {"camera": "A", "frame": 23, "timestamp_s": 46.0, "peaks": peaks}
    bad = deepcopy(frame)
    bad["peaks"][1]["location"]["u"] += 0.1
    with pytest.raises(ValueError, match="Unsplit F0 peak changed"):
        _check_frame(frame, bad, {"camera": "A", "frame": 23, "attempts": []})


def test_identity_coverage_rejects_ambiguous_duplicate_or_extra_tracks():
    labels = {1: 10, 2: 20, 3: 10, 4: 30}
    assert _identity_covered([1, 2], labels, {10, 20})
    assert not _identity_covered([1, 3], labels, {10, 20})
    assert not _identity_covered([1, 5], labels, {10, 20})
    assert not _identity_covered([1, 2, 4], labels, {10, 20})
    assert not _identity_covered([], labels, set())
