"""G1 artificial control renderer, with explicit streams and no writer.

Uses the pinned numerical projection/PSF primitives, not legacy scene
selection, seeding, or the legacy generation entry point. Not a batch API.
"""

from dataclasses import astuple, dataclass
from hashlib import sha256
import hmac

import numpy as np

import v4_1_g1_sampling as sampling


NOISE_DOMAIN = b"shuangxing/v4.1/g1-artificial/render-v1"
CONTROL_TIMES = tuple(float(t) for t in range(0, 121, 2))


@dataclass(frozen=True, slots=True, repr=False)
class CameraStreams:
    shot: int
    read: int
    local_id: int


def camera_streams(recipe, side):
    """Use a camera's noise parent only for its two sensor mechanisms."""
    if side not in ("A", "B"):
        raise ValueError("Unknown camera")
    seeds = recipe.seeds
    noise, local = (seeds.noise_a, seeds.local_id_a) if side == "A" else (seeds.noise_b, seeds.local_id_b)
    if type(noise) is not int or not 0 <= noise < 2**256:
        raise ValueError("Invalid artificial camera noise parent")
    key = noise.to_bytes(32, "big")
    shot, read = (int.from_bytes(hmac.digest(key, NOISE_DOMAIN + b"/" + mechanism, "sha256"), "big")
                  for mechanism in (b"shot", b"read"))
    return CameraStreams(shot, read, local)


def verify_render_streams(rows, upstream_seeds, excluded_seeds):
    """Check new sensor streams against each other and all supplied reservations.

    Local ID seeds are already in the upstream reservation set; using them
    for the intended permutation does not create another stream.
    """
    sampling.verify_separate_streams((seed for streams in rows for seed in (streams.shot, streams.read)),
                                     (*upstream_seeds, *excluded_seeds))


def control_scene(recipe, design):
    scene = sampling.artificial_geometry(recipe, design)
    c = design.c
    n = len(scene["targets"])
    scene.update(sun=c.AU * c.unit(c.rtn(scene["reference"], 0) @ np.array([.5, -1., .2])),
                 radius_m=np.full(n, .5), geometric_albedo=np.full(n, .2), irradiance=400., background_rate=20.)
    return scene


def control_config():
    return {"profile": "control", "mode": "rtn", "roll_A": 0., "roll_B": 0., "yaw_A": 0., "yaw_B": 0.,
            "sensor_stress": "none", "assumption_class": "hypothetical_parameters"}


def _sensor_frame(expected, camera, *, shot_rng, read_rng):
    """Poisson electrons and readout error consume separate explicit streams."""
    full_well = camera["full_well_e"]
    charge = shot_rng.poisson(expected)
    noisy = np.minimum(charge, full_well) + read_rng.normal(0, camera["read_noise_e_rms"], expected.shape)
    dn = np.rint(noisy / camera["gain_e_per_dn"] + camera["bias_dn"])
    adc_max = 2**camera["adc_bits"] - 1
    counts = [int(np.count_nonzero(a)) for a in (expected > full_well, charge >= full_well, dn < 0, dn > adc_max)]
    return np.clip(dn, 0, adc_max).astype(np.uint16), counts


def render_control_camera(design, scene, side, times, *, streams: CameraStreams):
    """Render one artificial camera in memory; identities are private labels."""
    if side not in ("A", "B") or type(streams) is not CameraStreams:
        raise ValueError("Expected explicit artificial camera streams")
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or not times.size or not np.isin(times, CONTROL_TIMES).all() or not (np.diff(times) > 0).all():
        raise ValueError("Expected increasing control exposure midpoints")
    sampling.verify_separate_streams(astuple(streams), ())
    n = len(scene["targets"])
    if n not in sampling.STRATA:
        raise ValueError("Unsupported artificial target count")
    shot_rng, read_rng, id_rng = (sampling._generator(seed) for seed in astuple(streams))

    c = design.c
    camera = c.default_camera()
    cfg = control_config()
    labels = design.observe(scene, cfg, camera, side, times)
    nodes, weights = c.gaussian_nodes(camera, 5)
    node_times = times[:, None] + nodes[None, :]
    observed = design.observe(scene, cfg, camera, side, node_times.ravel())
    shape = (len(times), len(nodes), n)
    uv, flux = observed["uv_px"].reshape(*shape, 2), observed["expected_e_pre_crop"].reshape(shape)
    pixels = np.empty((len(times), camera["height"], camera["width"]), dtype=np.uint16)
    sensor_flux = np.zeros((len(times), n))
    background = (scene["background_rate"] + camera["dark_current_e_per_pixel_s"]) * camera["exposure_s"]
    saturation, frame_hashes, max_balance = [], [], 0.
    for i in range(len(times)):
        expected = np.full(pixels.shape[1:], background)
        for k, weight in enumerate(weights):
            for j in range(n):
                sensor_flux[i, j] += c.add_psf(expected, *uv[i, k, j], flux[i, k, j] * weight, camera["psf_sigma_px"])
        error = abs(expected.sum() - background * expected.size - sensor_flux[i].sum())
        if not error < max(1e-5, 1e-12 * expected.sum()):
            raise ValueError("Control electron balance failed")
        max_balance = max(max_balance, error)
        pixels[i], counts = _sensor_frame(expected, camera, shot_rng=shot_rng, read_rng=read_rng)
        saturation.append(counts)
        frame_hashes.append(sha256(pixels[i].astype("<u2", copy=False).tobytes()).hexdigest())

    labels.update(expected_e_pre_crop_exposure=np.einsum("fkj,k->fj", flux, weights),
                  expected_e_on_sensor=sensor_flux, exposure_node_uv_px=uv, exposure_node_flux_e=flux,
                  exposure_node_time_s=node_times, exposure_weights=weights,
                  sensor_saturation_counts=np.array(saturation, dtype=np.int64),
                  sensor_artifacts=np.empty((0, 5), dtype=float), target_id=np.arange(1, n + 1, dtype=np.int32),
                  local_truth_track_id=id_rng.permutation(n).astype(np.int32) + (101 if side == "A" else 201))
    stats = {"max_electron_balance_error": max_balance, "frame_sha256_le_uint16": frame_hashes,
             "saturation_counts_sum": np.sum(saturation, axis=0).tolist()}
    return pixels, labels, stats
