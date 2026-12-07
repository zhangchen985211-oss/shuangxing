"""Regression coverage for the repaired three-epoch eligibility check."""

from copy import deepcopy

import pytest

import run_v4_fresh_dev_arms_scoring_v2_20261123 as repair
from test_v4_fresh_dev_arms import synthetic_tracking
from test_v4_tracklets import CAMERA
import v4_fresh_dev_arms as arms


def _fixture(monkeypatch):
    batch, tracking = synthetic_tracking()
    monkeypatch.setattr(repair.runner.dev, 'admitted', lambda *_: (batch, {'admitted': True}))
    return {arm: {'tracking': deepcopy(tracking)} for arm in arms.ARMS}


def test_complete_empty_camera_lists_are_eligible(monkeypatch):
    results = _fixture(monkeypatch)
    assert repair._three_epoch_eligibility(results, CAMERA, {}) == (True, 'complete')


@pytest.mark.parametrize('side', ['A', 'B'])
def test_missing_middle_is_excluded_for_every_arm(monkeypatch, side):
    results = _fixture(monkeypatch)
    for result in results.values():
        result['tracking']['variants'][0]['tracking'][side]['tracks'][0]['observations'].pop(1)
    assert repair._three_epoch_eligibility(results, CAMERA, {}) == (False, 'missing_middle_observations')


def test_missing_or_different_receipts_do_not_enter_common_roster(monkeypatch):
    results = _fixture(monkeypatch)
    results['R'] = None
    assert repair._three_epoch_eligibility(results, CAMERA, {}) == (False, 'missing_validated_tracking')
    results = _fixture(monkeypatch)
    results['R']['tracking']['opaque_id'] = 'different'
    assert repair._three_epoch_eligibility(results, CAMERA, {}) == (False, 'tracking_differs_between_arms')


def test_two_epoch_admission_failure_is_excluded(monkeypatch):
    results = _fixture(monkeypatch)
    monkeypatch.setattr(repair.runner.dev, 'admitted', lambda *_: (None, {'admitted': False}))
    assert repair._three_epoch_eligibility(results, CAMERA, {}) == (False, 'two_epoch_admission_failed')
