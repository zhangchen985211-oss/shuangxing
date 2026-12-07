"""Independent, entirely artificial pixel fixtures for joint PSF experiments.

Public API: ``plan(split) -> list[dict]`` and ``render(case) -> (image, truth)``.
Descriptors and truth are JSON serializable; only the image goes to a fitter.
There are no file reads, project-data dependencies, or fitter imports here.

Coordinates are [x, y], image indexing is [y, x], and pixel (x, y) covers
[x-.5, x+.5] x [y-.5, y+.5]. Fluxes are whole-plane photon integrals, with
unit photon-to-ADU gain. Circular/axis-aligned Gaussians use normal CDFs;
rotated ellipses use this module's own 7 x 7 Gauss-Legendre pixel integrator.
Pixel masses are never renormalized after cropping to the image.

The scene midpoint (single: source; triple: geometric centroid) is uniform
in [17.55, 18.45]^2. Pair directions and ellipse angles are independently
uniform on [0, 2*pi). Source order is randomized, including strong/weak
order. Triple stress cases are equilateral with side uniform [2.35, 2.65].
Unequal-width stress cases associate sigma .8 with flux 18000 and sigma
1.1 with flux 12000, then randomize the order of these two sources.

Families identify split-specific strata, and cases add a zero-based trial.
Calibration has 244 cases, validation 488, and smoke 8 independent cases.
Pairs and single negatives have main_score_eligible=True; both stress kinds
have False. Each seed namespace reserves a million consecutive integers.
Geometry and noise use distinct local PCG64/SeedSequence streams. Repeated
rendering is byte-identical in the same NumPy runtime, without global RNG use.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr


IMAGE_SHAPE = (37, 37)
SPLIT_SEED_NAMESPACES = {
    "calibration": 2026120311,
    "validation": 2026120312,
    "smoke": 2026120313,
}
SEPARATIONS_PX = (1.25, 2.0, 2.75, 3.5, 4.25)
FLUX_RATIOS = (0.3, 0.6, 1.0)
SHAPES = ("calibrated_circular", "width_shifted", "elliptical")
NOISE = {
    "bias_adu": 100.0,
    "background_photons_per_px": 1.0,
    "read_noise_sigma_adu": 3.0,
}
QUADRATURE_ORDER = 7
_SEED_STRIDE = 1_000_000
_PIXELS = np.arange(IMAGE_SHAPE[0], dtype=np.float64)
_GL_NODES, _GL_WEIGHTS = leggauss(QUADRATURE_ORDER)
_GL_NODES = _GL_NODES / 2.0
_GL_WEIGHTS = _GL_WEIGHTS / 2.0
for _constant in (_PIXELS, _GL_NODES, _GL_WEIGHTS):
    _constant.flags.writeable = False


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))


def _covariance(shape: str, rng: np.random.Generator) -> list[list[float]]:
    if shape == "calibrated_circular":
        return [[0.9**2, 0.0], [0.0, 0.9**2]]
    if shape == "width_shifted":
        return [[1.05**2, 0.0], [0.0, 1.05**2]]
    if shape != "elliptical":
        raise ValueError(f"Unknown PSF shape: {shape!r}")
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    cosine, sine = math.cos(angle), math.sin(angle)
    major, minor = 1.12**2, 0.8**2
    cross = (major - minor) * cosine * sine
    return [
        [major * cosine**2 + minor * sine**2, cross],
        [cross, major * sine**2 + minor * cosine**2],
    ]


def _family_id(
    split: str, kind: str, shape: str, separation: float | None, ratio: float | None
) -> str:
    family = f"joint_psf_20261203/{split}/{kind}/{shape}"
    if separation is not None:
        family += f"/sep{separation:.2f}"
    if ratio is not None:
        family += f"/ratio{ratio:.2f}"
    return family


def _make_case(
    split: str,
    ordinal: int,
    kind: str,
    shape: str,
    trial: int,
    separation: float | None = None,
    ratio: float | None = None,
) -> dict[str, Any]:
    namespace = SPLIT_SEED_NAMESPACES[split]
    seed = namespace * _SEED_STRIDE + ordinal
    rng = _rng(seed, 0)
    center = 18.0 + rng.uniform(-0.45, 0.45, size=2)
    direction = float(rng.uniform(0.0, 2.0 * math.pi))
    unit = np.array([math.cos(direction), math.sin(direction)])

    if kind == "single":
        points = center[None, :]
        fluxes = np.array([rng.uniform(18000.0, 36000.0)])
        covariances = [_covariance(shape, rng)]
    elif kind == "pair":
        if separation is None or ratio is None:
            raise ValueError("A pair requires separation and flux ratio")
        half = 0.5 * separation * unit
        points = np.stack([center - half, center + half])
        fluxes = np.array([18000.0, 18000.0 * ratio])
        covariance = _covariance(shape, rng)
        covariances = [deepcopy(covariance), deepcopy(covariance)]
    elif kind == "triple":
        side = float(rng.uniform(2.35, 2.65))
        angles = direction + np.arange(3) * (2.0 * math.pi / 3.0)
        offsets = side / math.sqrt(3.0) * np.column_stack([np.cos(angles), np.sin(angles)])
        points = center + offsets
        fluxes = np.array([18000.0, 12000.0, 8000.0])
        covariance = _covariance("calibrated_circular", rng)
        covariances = [deepcopy(covariance) for _ in range(3)]
    elif kind == "pair_unequal_widths":
        half = 1.5 * unit
        points = np.stack([center - half, center + half])
        fluxes = np.array([18000.0, 12000.0])
        covariances = [
            [[0.8**2, 0.0], [0.0, 0.8**2]],
            [[1.1**2, 0.0], [0.0, 1.1**2]],
        ]
    else:
        raise ValueError(f"Unknown case kind: {kind!r}")

    # Assign source properties to random geometric slots, so neither array
    # position nor a preferred side consistently identifies the strong source.
    order = rng.permutation(len(fluxes))
    fluxes = fluxes[order]
    covariances = [covariances[int(i)] for i in order]
    family = _family_id(split, kind, shape, separation, ratio)
    return {
        "case_id": f"{family}/trial{trial:03d}",
        "family_id": family,
        "split": split,
        "kind": kind,
        "shape": shape,
        "trial": trial,
        "seed_namespace": namespace,
        "seed": seed,
        "nominal_separation_px": separation,
        "flux_ratio": ratio,
        "main_score_eligible": kind in ("pair", "single"),
        "points_px": points.tolist(),
        "fluxes": fluxes.tolist(),
        "covariances_px2": covariances,
        "image_shape": list(IMAGE_SHAPE),
        "noise": dict(NOISE),
    }


def plan(split: str) -> list[dict[str, Any]]:
    """Return a fresh JSON-compatible plan for exactly one named split.

    Main pair grid: separation x ratio x shape x 4/8 trials. Single negatives:
    16/32 trials per shape. Each stress kind: 8/16 trials. Smoke selects one
    pair per shape at separation 2.75, ratio .6, one single per shape, and
    one case per stress kind, all from its own seed namespace.
    """
    if split not in SPLIT_SEED_NAMESPACES:
        raise ValueError(f"Unknown split {split!r}; choose calibration, validation, or smoke")
    cases: list[dict[str, Any]] = []

    def append(
        kind: str,
        shape: str,
        trial: int,
        separation: float | None = None,
        ratio: float | None = None,
    ) -> None:
        cases.append(_make_case(split, len(cases), kind, shape, trial, separation, ratio))

    pair_trials, single_trials, stress_trials = {
        "calibration": (4, 16, 8),
        "validation": (8, 32, 16),
        "smoke": (1, 1, 1),
    }[split]
    separations = (2.75,) if split == "smoke" else SEPARATIONS_PX
    ratios = (0.6,) if split == "smoke" else FLUX_RATIOS
    for separation in separations:
        for ratio in ratios:
            for shape in SHAPES:
                for trial in range(pair_trials):
                    append("pair", shape, trial, separation, ratio)
    for shape in SHAPES:
        for trial in range(single_trials):
            append("single", shape, trial)
    for trial in range(stress_trials):
        append("triple", "calibrated_circular", trial, 2.5)
    for trial in range(stress_trials):
        append("pair_unequal_widths", "unequal_widths", trial, 3.0, 12000.0 / 18000.0)
    return cases


def _source_parameters(case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if list(case["image_shape"]) != list(IMAGE_SHAPE):
        raise ValueError("Fixtures require image_shape=[37, 37]")
    points = np.asarray(case["points_px"], dtype=np.float64)
    fluxes = np.asarray(case["fluxes"], dtype=np.float64)
    covariances = np.asarray(case["covariances_px2"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) == 0:
        raise ValueError("points_px must have shape (n_sources, 2)")
    if fluxes.shape != (len(points),) or covariances.shape != (len(points), 2, 2):
        raise ValueError("Each source requires one flux and one 2 x 2 covariance")
    if not all(np.isfinite(a).all() for a in (points, fluxes, covariances)):
        raise ValueError("Source parameters must be finite")
    if np.any(fluxes <= 0.0):
        raise ValueError("Source fluxes must be positive")
    if not np.allclose(covariances, covariances.transpose(0, 2, 1), rtol=0.0, atol=1e-14):
        raise ValueError("Source covariances must be symmetric positive definite")
    determinants = (
        covariances[:, 0, 0] * covariances[:, 1, 1]
        - covariances[:, 0, 1] * covariances[:, 1, 0]
    )
    if np.any(covariances[:, 0, 0] <= 0.0) or np.any(determinants <= 0.0):
        raise ValueError("Source covariances must be symmetric positive definite")
    return points, fluxes, covariances


def _axis_pixel_masses(center: float, sigma: float) -> np.ndarray:
    lower = (_PIXELS - 0.5 - center) / sigma
    upper = (_PIXELS + 0.5 - center) / sigma
    # Use the survival-function form in the positive tail to avoid subtracting
    # two numbers rounded to one.
    return np.where(
        lower > 0.0,
        ndtr(-lower) - ndtr(-upper),
        ndtr(upper) - ndtr(lower),
    )


def _pixel_integrated_gaussian(point: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Unit whole-plane flux integrated over the 37 x 37 pixel squares."""
    if covariance[0, 1] == 0.0 and covariance[1, 0] == 0.0:
        px = _axis_pixel_masses(float(point[0]), math.sqrt(float(covariance[0, 0])))
        py = _axis_pixel_masses(float(point[1]), math.sqrt(float(covariance[1, 1])))
        return py[:, None] * px[None, :]

    dx = _PIXELS[None, :, None, None] + _GL_NODES[None, None, None, :] - point[0]
    dy = _PIXELS[:, None, None, None] + _GL_NODES[None, None, :, None] - point[1]
    xx, xy, yy = covariance[0, 0], covariance[0, 1], covariance[1, 1]
    determinant = xx * yy - xy * xy
    exponent = -0.5 * (yy * dx**2 - 2.0 * xy * dx * dy + xx * dy**2) / determinant
    weights = _GL_WEIGHTS[None, None, :, None] * _GL_WEIGHTS[None, None, None, :]
    return np.sum(np.exp(exponent) * weights, axis=(2, 3)) / (
        2.0 * math.pi * math.sqrt(float(determinant))
    )


def _source_expectation(case: dict[str, Any]) -> np.ndarray:
    """Noiseless source-only photon image, used for independent physical checks."""
    points, fluxes, covariances = _source_parameters(case)
    source = np.zeros(IMAGE_SHAPE, dtype=np.float64)
    for point, flux, covariance in zip(points, fluxes, covariances):
        source += flux * _pixel_integrated_gaussian(point, covariance)
    return source


def render(case: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one descriptor without modifying it or any global random state.

    image = uint16(clip(round(bias + Poisson(source + background)
                              + Normal(0, read_sigma)), 0, 65535)).
    Returned truth owns its nested containers. It includes the descriptor,
    generation_seed, continuous flux centroid, captured source flux, and
    explicit saturation/clipping counts. A saturated pixel reaches the ADC
    ceiling after rounding, including values that require high clipping.
    """
    seed = case["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative Python integer")
    noise = case["noise"]
    bias = float(noise["bias_adu"])
    background = float(noise["background_photons_per_px"])
    read_sigma = float(noise["read_noise_sigma_adu"])
    if not all(math.isfinite(v) for v in (bias, background, read_sigma)):
        raise ValueError("Noise parameters must be finite")
    if background < 0.0 or read_sigma < 0.0:
        raise ValueError("Photon background and read noise must be nonnegative")
    source = _source_expectation(case)
    rng = _rng(seed, 1)
    photons = rng.poisson(source + background)
    rounded = np.rint(bias + photons + rng.normal(0.0, read_sigma, size=IMAGE_SHAPE))
    ceiling = int(np.iinfo(np.uint16).max)
    image = np.clip(rounded, 0, ceiling).astype(np.uint16)

    points = np.asarray(case["points_px"], dtype=np.float64)
    fluxes = np.asarray(case["fluxes"], dtype=np.float64)
    saturated_count = int(np.count_nonzero(rounded >= ceiling))
    truth = deepcopy(case)
    truth.update({
        "generation_seed": seed,
        "source_count": len(fluxes),
        "flux_centroid_px": np.average(points, axis=0, weights=fluxes).tolist(),
        "captured_source_flux": float(source.sum()),
        "pixel_integration": "normal_cdf_or_gauss_legendre_7x7",
        "saturated": saturated_count != 0,
        "n_saturated_pixels": saturated_count,
        "n_clipped_high_pixels": int(np.count_nonzero(rounded > ceiling)),
        "n_clipped_low_pixels": int(np.count_nonzero(rounded < 0)),
    })
    return image, truth
