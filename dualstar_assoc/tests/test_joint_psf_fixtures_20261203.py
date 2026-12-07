"""Independent physical and reproducibility checks; no project images or fits."""

from collections import Counter
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import v4_joint_psf_fixtures_20261203 as fixtures


def _erf_masses(center, sigma):
    """Scalar erf reference independent of the generator's ndtr path."""
    return np.array([
        0.5 * (
            math.erf((i + 0.5 - center) / (math.sqrt(2.0) * sigma))
            - math.erf((i - 0.5 - center) / (math.sqrt(2.0) * sigma))
        )
        for i in range(37)
    ])


def _conditional_rectangle_probability(x, y, point, covariance):
    """Independent adaptive 1D integral of a conditional Gaussian CDF."""
    variance_x = float(covariance[0, 0])
    sigma_x = math.sqrt(variance_x)
    slope = float(covariance[1, 0]) / variance_x
    conditional_sigma = math.sqrt(float(covariance[1, 1]) - slope**2 * variance_x)

    def integrand(u):
        conditional_mean = point[1] + slope * (u - point[0])
        lower = (y - 0.5 - conditional_mean) / (math.sqrt(2.0) * conditional_sigma)
        upper = (y + 0.5 - conditional_mean) / (math.sqrt(2.0) * conditional_sigma)
        density_x = math.exp(-0.5 * ((u - point[0]) / sigma_x)**2) / (
            math.sqrt(2.0 * math.pi) * sigma_x
        )
        return density_x * 0.5 * (math.erf(upper) - math.erf(lower))

    return quad(integrand, x - 0.5, x + 0.5, epsabs=2e-14, epsrel=2e-12)[0]


@pytest.mark.parametrize(
    "split,expected,namespace,trials",
    [
        ("calibration", {"pair": 180, "single": 48, "triple": 8, "pair_unequal_widths": 8}, 2026120311, 4),
        ("validation", {"pair": 360, "single": 96, "triple": 16, "pair_unequal_widths": 16}, 2026120312, 8),
        ("smoke", {"pair": 3, "single": 3, "triple": 1, "pair_unequal_widths": 1}, 2026120313, 1),
    ],
)
def test_plan_counts_grid_namespaces_and_json(split, expected, namespace, trials):
    cases = fixtures.plan(split)
    assert Counter(c["kind"] for c in cases) == expected
    assert len({c["case_id"] for c in cases}) == len(cases)
    assert len({c["seed"] for c in cases}) == len(cases)
    assert json.loads(json.dumps(cases, allow_nan=False)) == cases
    assert cases == fixtures.plan(split)
    assert all(c["split"] == split and c["seed_namespace"] == namespace for c in cases)
    assert all(namespace * 1_000_000 <= c["seed"] < (namespace + 1) * 1_000_000 for c in cases)
    pair_grid = Counter(
        (c["nominal_separation_px"], c["flux_ratio"], c["shape"])
        for c in cases if c["kind"] == "pair"
    )
    expected_grid = itertools.product(
        [2.75] if split == "smoke" else [1.25, 2.0, 2.75, 3.5, 4.25],
        [0.6] if split == "smoke" else [0.3, 0.6, 1.0],
        ["calibrated_circular", "width_shifted", "elliptical"],
    )
    assert pair_grid == Counter({cell: trials for cell in expected_grid})
    for case in cases:
        assert case["main_score_eligible"] is (case["kind"] in ("pair", "single"))
        assert case["case_id"] == f'{case["family_id"]}/trial{case["trial"]:03d}'


def test_split_case_seed_and_family_isolation_and_fresh_containers():
    plans = {split: fixtures.plan(split) for split in ("calibration", "validation", "smoke")}
    for left, right in itertools.combinations(plans.values(), 2):
        for key in ("case_id", "family_id", "seed"):
            assert {c[key] for c in left}.isdisjoint(c[key] for c in right)
    families = {}
    for cases in plans.values():
        for case in cases:
            signature = tuple(case[k] for k in ("split", "kind", "shape", "nominal_separation_px", "flux_ratio"))
            assert families.setdefault(case["family_id"], signature) == signature
    original = deepcopy(plans["smoke"])
    plans["smoke"][0]["points_px"][0][0] = -999.0
    plans["smoke"][0]["noise"]["bias_adu"] = -999.0
    assert fixtures.plan("smoke") == original
    assert original[1]["noise"]["bias_adu"] == 100.0


@pytest.mark.parametrize("split", ["calibration", "validation", "smoke"])
def test_all_geometries_fluxes_and_shape_covariances(split):
    cases = fixtures.plan(split)
    for case in cases:
        points = np.array(case["points_px"])
        fluxes = np.array(case["fluxes"])
        covariances = np.array(case["covariances_px2"])
        assert points.shape == (len(fluxes), 2)
        assert covariances.shape == (len(fluxes), 2, 2)
        np.testing.assert_allclose(covariances, covariances.transpose(0, 2, 1), atol=0.0)
        assert np.linalg.eigvalsh(covariances).min() > 0.0
        assert np.all(np.abs(points.mean(axis=0) - 18.0) <= 0.45 + 1e-13)
        kind = case["kind"]
        if kind == "pair":
            np.testing.assert_allclose(np.linalg.norm(points[1] - points[0]), case["nominal_separation_px"], atol=1e-13)
            np.testing.assert_allclose(np.sort(fluxes), [18000.0 * case["flux_ratio"], 18000.0])
            np.testing.assert_array_equal(covariances[0], covariances[1])
        elif kind == "single":
            assert len(fluxes) == 1 and 18000.0 <= fluxes[0] <= 36000.0
        elif kind == "triple":
            np.testing.assert_array_equal(np.sort(fluxes), [8000.0, 12000.0, 18000.0])
            for i, j in itertools.combinations(range(3), 2):
                assert 2.35 - 1e-13 <= np.linalg.norm(points[i] - points[j]) <= 2.65 + 1e-13
        else:
            assert kind == "pair_unequal_widths"
            np.testing.assert_allclose(np.linalg.norm(points[1] - points[0]), 3.0, atol=1e-13)
            np.testing.assert_array_equal(np.sort(fluxes), [12000.0, 18000.0])
            widths_by_flux = {f: math.sqrt(c[0, 0]) for f, c in zip(fluxes, covariances)}
            assert widths_by_flux == {18000.0: 0.8, 12000.0: 1.1}
        if kind != "pair_unequal_widths":
            expected_variances = {
                "calibrated_circular": [0.9**2, 0.9**2],
                "width_shifted": [1.05**2, 1.05**2],
                "elliptical": [0.8**2, 1.12**2],
            }[case["shape"]]
            for covariance in covariances:
                np.testing.assert_allclose(np.linalg.eigvalsh(covariance), expected_variances, rtol=2e-15)


def test_randomization_has_no_fixed_source_order_or_preferred_direction():
    pairs = [c for c in fixtures.plan("validation") if c["kind"] == "pair" and c["flux_ratio"] < 1.0]
    first_is_strong = [c["fluxes"][0] == 18000.0 for c in pairs]
    assert 0.35 < np.mean(first_is_strong) < 0.65
    directions = np.array([np.subtract(c["points_px"][1], c["points_px"][0]) for c in pairs])
    assert set(map(tuple, np.sign(directions).astype(int))) == {(-1, -1), (-1, 1), (1, -1), (1, 1)}
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    assert np.linalg.norm(directions.mean(axis=0)) < 0.2
    ellipses = [c["covariances_px2"][0] for c in pairs if c["shape"] == "elliptical"]
    cross = np.array(ellipses)[:, 0, 1]
    assert (cross > 0.0).any() and (cross < 0.0).any()


@pytest.mark.parametrize("center,sigmas", [([18.31, 17.77], [0.9, 0.9]), ([18.17, 18.41], [0.8, 1.1]), ([0.2, 0.4], [1.05, 1.05])])
def test_axis_aligned_integrals_match_independent_scalar_erf(center, sigmas):
    expected = np.outer(_erf_masses(center[1], sigmas[1]), _erf_masses(center[0], sigmas[0]))
    result = fixtures._pixel_integrated_gaussian(np.array(center), np.diag(np.square(sigmas)))
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1.5e-16)
    if center[0] < 1.0:
        assert 0.3 < result.sum() < 0.9  # Cropped flux must not be renormalized.


@pytest.mark.parametrize("angle", [0.19, 0.73, 1.24])
def test_rotated_ellipse_7x7_integrals_match_independent_adaptive_quadrature(angle):
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    covariance = rotation @ np.diag([1.12**2, 0.8**2]) @ rotation.T
    point = np.array([18.31, 17.77])
    result = fixtures._pixel_integrated_gaussian(point, covariance)
    for x, y in itertools.product(range(15, 22), range(15, 22)):
        expected = _conditional_rectangle_probability(x, y, point, covariance)
        assert result[y, x] == pytest.approx(expected, rel=2e-10, abs=2e-13)
    assert result.sum() == pytest.approx(1.0, abs=2e-12)


@pytest.mark.parametrize("index", range(8))
def test_noiseless_integrated_flux_and_physical_centroid(index):
    case = fixtures.plan("smoke")[index]
    source = fixtures._source_expectation(case)
    points, fluxes = np.array(case["points_px"]), np.array(case["fluxes"])
    assert source.sum() == pytest.approx(fluxes.sum(), rel=2e-12)
    yy, xx = np.indices(source.shape)
    pixel_centroid = np.array([(source * xx).sum(), (source * yy).sum()]) / source.sum()
    physical_centroid = np.average(points, weights=fluxes, axis=0)
    # Assigning integrated pixel mass to its center creates a tiny sampling
    # offset, largest for sigma=.8. Do not confuse it with a physical shift.
    np.testing.assert_allclose(pixel_centroid, physical_centroid, rtol=0.0, atol=2e-6)
    if case["shape"] != "elliptical":
        analytic = np.zeros((37, 37))
        for point, flux, covariance in zip(points, fluxes, case["covariances_px2"]):
            analytic += flux * np.outer(
                _erf_masses(point[1], math.sqrt(covariance[1][1])),
                _erf_masses(point[0], math.sqrt(covariance[0][0])),
            )
        np.testing.assert_allclose(source, analytic, rtol=2e-12, atol=8e-12)


def test_render_reproducible_json_roundtrip_and_no_case_or_global_rng_mutation():
    case = fixtures.plan("smoke")[2]
    original = deepcopy(case)
    legacy_state = np.random.get_state()
    first, truth = fixtures.render(case)
    # An unrelated local stream and intervening renders cannot affect output.
    np.random.default_rng(987654).normal(size=91)
    fixtures.render(fixtures.plan("smoke")[-1])
    second, second_truth = fixtures.render(json.loads(json.dumps(case)))
    assert first.tobytes() == second.tobytes()
    assert truth == second_truth
    assert case == original
    after_state = np.random.get_state()
    assert legacy_state[0] == after_state[0]
    np.testing.assert_array_equal(legacy_state[1], after_state[1])
    assert legacy_state[2:] == after_state[2:]
    assert json.loads(json.dumps(truth, allow_nan=False)) == truth
    assert truth["generation_seed"] == case["seed"]
    assert truth["family_id"] == case["family_id"]
    np.testing.assert_allclose(truth["flux_centroid_px"], np.average(case["points_px"], weights=case["fluxes"], axis=0))
    truth["points_px"][0][0] = -111.0
    truth["covariances_px2"][0][0][0] = -1.0
    truth["noise"]["bias_adu"] = -1.0
    assert case == original
    changed_seed = deepcopy(case)
    changed_seed["seed"] += 10000
    assert not np.array_equal(first, fixtures.render(changed_seed)[0])


def test_noise_pipeline_uses_poisson_source_plus_background_then_read_and_bias():
    case = next(c for c in fixtures.plan("smoke") if c["kind"] == "single" and c["shape"] == "calibrated_circular")
    point, flux = case["points_px"][0], case["fluxes"][0]
    source = flux * np.outer(_erf_masses(point[1], 0.9), _erf_masses(point[0], 0.9))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([case["seed"], 1])))
    # Scalar erf and ndtr agree in the bright region; sub-ulp tail differences
    # have no effect on these seeded Poisson samples.
    photons = rng.poisson(source + 1.0)
    reference = np.clip(np.rint(100.0 + photons + rng.normal(0.0, 3.0, (37, 37))), 0, 65535).astype(np.uint16)
    image, truth = fixtures.render(case)
    np.testing.assert_array_equal(image, reference)
    assert truth["noise"] == {"bias_adu": 100.0, "background_photons_per_px": 1.0, "read_noise_sigma_adu": 3.0}


@pytest.mark.parametrize("split", ["calibration", "validation", "smoke"])
def test_all_planned_renders_are_uint16_bounded_and_unsaturated(split):
    for case in fixtures.plan(split):
        image, truth = fixtures.render(case)
        assert image.dtype == np.uint16 and image.shape == (37, 37)
        assert 0 <= int(image.min()) <= int(image.max()) < 65535
        assert truth["saturated"] is False
        assert truth["n_saturated_pixels"] == truth["n_clipped_high_pixels"] == truth["n_clipped_low_pixels"] == 0
        assert truth["source_count"] == len(case["fluxes"])
        assert truth["captured_source_flux"] == pytest.approx(sum(case["fluxes"]), rel=2e-12)


@pytest.mark.parametrize("bias,expected", [(-100000.0, 0), (100000.0, 65535)])
def test_adc_clipping_is_recorded_without_integer_wraparound(bias, expected):
    case = fixtures.plan("smoke")[0]
    case["noise"]["bias_adu"] = bias
    image, truth = fixtures.render(case)
    assert np.all(image == expected)
    key = "n_clipped_low_pixels" if expected == 0 else "n_clipped_high_pixels"
    assert truth[key] == 37 * 37
    assert truth["saturated"] is (expected == 65535)
    assert truth["n_saturated_pixels"] == (37 * 37 if expected == 65535 else 0)


def test_bad_split_and_nonphysical_covariance_are_rejected():
    with pytest.raises(ValueError, match="Unknown split"):
        fixtures.plan("test")
    case = fixtures.plan("smoke")[0]
    case["covariances_px2"][0] = [[1.0, 2.0], [2.0, 1.0]]
    with pytest.raises(ValueError, match="positive definite"):
        fixtures.render(case)
