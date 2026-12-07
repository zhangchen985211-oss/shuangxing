"""Guarded-sample isolation and reproducibility checks; no data or fitting."""

from collections import Counter
from copy import deepcopy
import importlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import v4_joint_psf_fixtures_20261203 as frozen


SPLITS = ("validation", "smoke")
EXPECTED_NAMESPACES = {"validation": 2026120332, "smoke": 2026120333}


@pytest.fixture(scope="module")
def guarded():
    namespace_object = frozen.SPLIT_SEED_NAMESPACES
    namespaces_before = dict(namespace_object)
    plans_before = {
        split: frozen.plan(split) for split in ("calibration", *SPLITS)
    }

    def assert_frozen_unchanged():
        assert frozen.SPLIT_SEED_NAMESPACES is namespace_object
        assert frozen.SPLIT_SEED_NAMESPACES == namespaces_before == {
            "calibration": 2026120311, "validation": 2026120312, "smoke": 2026120313,
        }
        assert all(frozen.plan(split) == cases for split, cases in plans_before.items())

    module = importlib.import_module("v4_psf_guarded_fixtures_20261203")
    assert_frozen_unchanged()
    yield module
    assert_frozen_unchanged()


@pytest.mark.parametrize(
    "split,counts,pair_trials,single_trials,stress_trials",
    [
        ("validation", {"pair": 360, "single": 96, "triple": 16, "pair_unequal_widths": 16}, 8, 32, 16),
        ("smoke", {"pair": 3, "single": 3, "triple": 1, "pair_unequal_widths": 1}, 1, 1, 1),
    ],
)
def test_counts_grid_trials_and_unchanged_descriptor_parameters(
    guarded, split, counts, pair_trials, single_trials, stress_trials,
):
    cases = guarded.plan(split)
    old_cases = frozen.plan(split)
    assert len(cases) == (488 if split == "validation" else 8)
    assert Counter(case["kind"] for case in cases) == counts
    assert json.loads(json.dumps(cases, allow_nan=False)) == cases
    assert cases == guarded.plan(split)
    grid = itertools.product(
        [2.75] if split == "smoke" else [1.25, 2.0, 2.75, 3.5, 4.25],
        [0.6] if split == "smoke" else [0.3, 0.6, 1.0],
        ["calibrated_circular", "width_shifted", "elliptical"],
    )
    assert Counter(
        (case["nominal_separation_px"], case["flux_ratio"], case["shape"])
        for case in cases if case["kind"] == "pair"
    ) == Counter({cell: pair_trials for cell in grid})
    families = {}
    for case, old in zip(cases, old_cases, strict=True):
        assert case.keys() == old.keys()
        random_or_id = {
            "case_id", "family_id", "seed_namespace", "seed",
            "points_px", "fluxes", "covariances_px2",
        }
        assert {k: v for k, v in case.items() if k not in random_or_id} == {
            k: v for k, v in old.items() if k not in random_or_id
        }
        assert case["case_id"] == f'{case["family_id"]}/trial{case["trial"]:03d}'
        assert case["main_score_eligible"] is (case["kind"] in ("pair", "single"))
        trials = families.setdefault((case["family_id"], case["kind"]), [])
        trials.append(case["trial"])
    for (_, kind), trials in families.items():
        count = pair_trials if kind == "pair" else single_trials if kind == "single" else stress_trials
        assert trials == list(range(count))


def test_seed_and_identifier_isolation_from_all_740_old_cases(guarded):
    old_cases = [
        case for split in ("calibration", *SPLITS) for case in frozen.plan(split)
    ]
    assert len(old_cases) == 740
    plans = {split: guarded.plan(split) for split in SPLITS}
    new_cases = [case for cases in plans.values() for case in cases]
    assert len(new_cases) == 496
    for key in ("seed", "case_id", "family_id"):
        assert {c[key] for c in old_cases}.isdisjoint(c[key] for c in new_cases)
        assert {c[key] for c in plans["validation"]}.isdisjoint(
            c[key] for c in plans["smoke"]
        )
    assert len({c["seed"] for c in new_cases}) == len(new_cases)
    assert len({c["case_id"] for c in new_cases}) == len(new_cases)
    for split, cases in plans.items():
        for ordinal, case in enumerate(cases):
            assert case["seed_namespace"] == EXPECTED_NAMESPACES[split]
            assert case["seed"] == EXPECTED_NAMESPACES[split] * 1_000_000 + ordinal
            assert case["case_id"].startswith("psf_guarded_20261203/")
            assert case["family_id"].startswith("psf_guarded_20261203/")


@pytest.mark.parametrize("split", SPLITS)
def test_all_geometry_streams_are_fresh_and_match_namespace_reference(guarded, split):
    # Independent instance of the frozen code is the reference for every
    # random field, including ellipse angle, source order, and single flux.
    spec = importlib.util.spec_from_file_location(
        "_guarded_namespace_reference", Path(frozen.__file__),
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    reference.SPLIT_SEED_NAMESPACES = dict(EXPECTED_NAMESPACES)
    for case, old, expected in zip(
        guarded.plan(split), frozen.plan(split), reference.plan(split), strict=True,
    ):
        assert case["points_px"] != old["points_px"]
        if case["shape"] == "elliptical":
            assert case["covariances_px2"] != old["covariances_px2"]
        if case["kind"] == "single":
            assert case["fluxes"] != old["fluxes"]
        expected["case_id"] = f'psf_guarded_20261203/{expected["case_id"]}'
        expected["family_id"] = f'psf_guarded_20261203/{expected["family_id"]}'
        assert case == expected


@pytest.mark.parametrize("split", SPLITS)
def test_all_noise_streams_change_with_geometry_held_fixed(guarded, split):
    for case, old in zip(guarded.plan(split), frozen.plan(split), strict=True):
        # Same descriptor/geometry, only the seed changes: differing images
        # then demonstrate a new noise stream, independent of new geometry.
        old_noise_case = deepcopy(case)
        old_noise_case["seed"] = old["seed"]
        new_image, _ = guarded.render(case)
        old_noise_image, _ = frozen.render(old_noise_case)
        assert not np.array_equal(new_image, old_noise_image)


@pytest.mark.parametrize("split", SPLITS)
def test_every_render_is_deterministic_and_reuses_frozen_physics(guarded, split):
    for case in guarded.plan(split):
        before = deepcopy(case)
        image, truth = guarded.render(case)
        repeated, repeated_truth = guarded.render(json.loads(json.dumps(case)))
        reference, reference_truth = frozen.render(case)
        assert image.tobytes() == repeated.tobytes() == reference.tobytes()
        assert truth == repeated_truth == reference_truth
        assert case == before
        assert image.shape == (37, 37) and image.dtype == np.uint16
        assert truth["generation_seed"] == case["seed"]
        assert truth["case_id"] == case["case_id"]
        assert truth["family_id"] == case["family_id"]
        assert truth["captured_source_flux"] == pytest.approx(sum(case["fluxes"]), rel=2e-12)
        assert truth["saturated"] is False
        assert truth["n_clipped_high_pixels"] == truth["n_clipped_low_pixels"] == 0
        assert json.loads(json.dumps(truth, allow_nan=False)) == truth


def test_private_module_identity_and_no_shared_rng_or_plan_mutation(guarded):
    assert guarded._FROZEN is not frozen
    assert guarded._FROZEN.__name__ not in sys.modules
    assert guarded._FROZEN.SPLIT_SEED_NAMESPACES is not frozen.SPLIT_SEED_NAMESPACES
    assert guarded._FROZEN.plan.__globals__ is not frozen.plan.__globals__
    assert sys.modules["v4_joint_psf_fixtures_20261203"] is frozen
    state = np.random.get_state()
    original = guarded.plan("smoke")
    cases = guarded.plan("smoke")
    cases[0]["points_px"][0][0] = -999.0
    cases[0]["noise"]["bias_adu"] = -999.0
    assert guarded.plan("smoke") == original
    image, truth = guarded.render(original[2])
    guarded.render(original[-1])
    repeated, _ = guarded.render(original[2])
    np.testing.assert_array_equal(image, repeated)
    truth["points_px"][0][0] = -111.0
    truth["noise"]["bias_adu"] = -111.0
    assert guarded.plan("smoke") == original
    after = np.random.get_state()
    assert state[0] == after[0]
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


def test_configuration_is_json_and_returns_owned_containers(guarded):
    config = guarded.configuration()
    assert json.loads(json.dumps(config, allow_nan=False)) == config
    assert config["experiment_id"] == "psf_guarded_20261203"
    assert config["supported_splits"] == list(SPLITS)
    assert config["split_seed_namespaces"] == EXPECTED_NAMESPACES
    assert config["case_counts"] == {split: len(guarded.plan(split)) for split in SPLITS}
    assert config["seed_stride"] == 1_000_000
    assert config["random_streams"]["geometry_stream"] == 0
    assert config["random_streams"]["noise_stream"] == 1
    assert config["reuse"]["source"] == "scripts/v4_joint_psf_fixtures_20261203.py"
    assert "private" in config["reuse"]["loading"]
    assert config["image_shape"] == [37, 37]
    assert config["quadrature_order"] == frozen.QUADRATURE_ORDER
    assert config["noise"] == frozen.NOISE
    before = deepcopy(config)
    config["split_seed_namespaces"]["validation"] = 0
    config["noise"]["bias_adu"] = -1.0
    config["reuse"]["unchanged"].clear()
    assert guarded.configuration() == before
    assert guarded.plan("validation")[0]["seed_namespace"] == 2026120332


@pytest.mark.parametrize("split", ["calibration", "test", "", "Validation", None])
def test_only_validation_and_smoke_are_supported(guarded, split):
    with pytest.raises(ValueError, match="choose validation or smoke"):
        guarded.plan(split)
