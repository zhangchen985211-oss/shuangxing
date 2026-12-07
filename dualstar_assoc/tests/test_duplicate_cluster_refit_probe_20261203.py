"""Image mechanism and conservative fallback tests for the isolated probe."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import pytest
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import v4_duplicate_cluster_refit_probe_20261203 as probe
from v4_cu_f0_doublefit_worker_20261124 import TOY_FILENAME, _fit_from_frozen_source


@pytest.fixture(scope='module')
def model():
    return SimpleNamespace(**_fit_from_frozen_source(ROOT / 'scripts' / TOY_FILENAME).__globals__)


def peaks():
    return [{'status': 'ok', 'score': 100. - i, 'seed_u': u, 'seed_v': 15,
             'flags': {'edge': False, 'saturated': False, 'merged': False},
             'location': {'u': 14. + .04 * i, 'v': 15.}}
            for i, u in enumerate((14, 17))]


def image(points, seed, widths=(.9, .9)):
    v, u = np.mgrid[:31, :31]
    signal = np.full((31, 31), 100.)
    for x, y, flux in points:
        sx, sy = widths
        integral = ((ndtr((u + .5 - x) / sx) - ndtr((u - .5 - x) / sx))
                    * (ndtr((v + .5 - y) / sy) - ndtr((v - .5 - y) / sy)))
        signal += flux * integral
    rng = np.random.default_rng(seed)
    return np.clip(np.rint(rng.poisson(signal) + rng.normal(0., 3., signal.shape)), 0, 65535).astype(np.uint16)


@pytest.mark.parametrize('seed', (4101, 4102, 4103))
def test_actual_joint_image_fit_recovers_two_sources_without_labels(seed, model):
    original = peaks()
    saved = deepcopy(original)
    raw = image([(14., 15., 18000.), (17., 15., 12000.)], seed)
    updated, receipts = probe.refit_duplicate_groups(raw, original, np.eye(3), model)
    assert original == saved
    assert len(updated) == 2 and receipts[0]['accepted']
    assert np.linalg.norm([updated[0]['location']['u'] - 14., updated[0]['location']['v'] - 15.]) < .15
    assert np.linalg.norm([updated[1]['location']['u'] - 17., updated[1]['location']['v'] - 15.]) < .15
    for p in updated:
        assert np.linalg.eigvalsh(p['location']['covariance_px2'])[0] > 0
        assert np.linalg.eigvalsh(p['location']['covariance_tangent_rad2'])[0] > 0


@pytest.mark.parametrize('widths', ((.9, .9), (1.05, 1.05), (1.12, .8)))
def test_duplicate_seeds_on_single_source_do_not_create_a_second_source(widths, model):
    original = peaks()
    raw = image([(14., 15., 22000.)], 5101, widths)
    updated, receipts = probe.refit_duplicate_groups(raw, original, np.eye(3), model)
    assert len(receipts) == 1 and not receipts[0]['accepted']
    assert updated == original


def test_existing_distinct_or_split_detections_are_not_candidates(model):
    original = peaks()
    original[1]['location']['u'] = 17.
    assert probe.candidate_groups(original, model.MIN_SEP) == []
    original = peaks()
    original[1]['doublefit_parent'] = 0
    assert probe.candidate_groups(original, model.MIN_SEP) == []


def test_existing_merge_and_large_cluster_are_preserved(model):
    original = peaks()
    original[0]['flags']['merged'] = True
    assert probe.candidate_groups(original, model.MIN_SEP) == []
    original = peaks()
    original.append({**deepcopy(original[1]), 'seed_u': 19})
    assert probe.candidate_groups(original, model.MIN_SEP) == []


def test_failed_fit_preserves_both_peaks_and_does_not_mutate_input(model):
    original = peaks()
    saved = deepcopy(original)
    with patch.object(probe, 'predict', return_value={'accepted': False, 'reason': 'component_flux'}):
        updated, receipts = probe.refit_duplicate_groups(np.zeros((31, 31)), original, np.eye(3), model)
    assert updated == saved == original
    assert receipts[0]['reason'] == 'component_flux'


def test_seed_mismatch_rejects_otherwise_accepted_fit(model):
    original = peaks()
    # Both components near the first seed; second image seed is unsupported.
    fit = {'accepted': True, 'reason': None, 'points': [[0., 0.], [0., 1.]],
           'weighted_loss_improvement': 100., 'fitted_separation_px': 1.,
           'worst_local_center_std_px': .1}
    with patch.object(probe, 'predict', return_value=fit):
        updated, receipts = probe.refit_duplicate_groups(np.zeros((31, 31)), original, np.eye(3), model)
    assert updated == original
    assert receipts[0]['reason'] == 'component_not_near_own_seed'
