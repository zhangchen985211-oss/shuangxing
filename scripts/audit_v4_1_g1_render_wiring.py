"""Exercise the control renderer in a source-only worker, without a dataset."""

from collections import Counter
from dataclasses import astuple, replace
from hashlib import sha256
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

import v4_1_g1_rendering as render
import v4_1_g1_sampling as sampling
from v4_candidate_artifacts import load, require, write

FLAGS = dict.fromkeys(("generation_authorized", "release_authorized", "scoring_authorized"), False)
JOB = {"kind": "fixture-g1-render-wiring-v1", **FLAGS}
NAMESPACES = ("mnt", "pid", "net", "ipc", "uts", "user")
AS_BYTES = 2**31
FIXTURE, KEY = "fixture-g1-contract-v1", bytes(range(32))
SPLIT_SHA256 = "e3623f473cc7483d65d03489e02f7a461dbd9f61ddadb972c9f9f06e7f28b851"
VIEW_SHA256 = "fcf5f4381ef3ac6aaeeb1f5dbe3b5ae97018234fd1d6c100b18c0ac46e75206d"
RESERVED = (1, 42, 20261101)  # Artificial reservations only, not the formal catalog.
# Same fixed numerical branches exercised by the preceding sampling audit.
CASES = ((6, 1, .3), (6, 0, 3.), (8, 2, .3), (8, 0, 3.))
MUTATION = {"shot": 17, "read": 23, "local_id": 31}


def namespace_ids():
    return {kind: os.readlink(f"/proc/self/ns/{kind}") for kind in NAMESPACES}


def _fixture():
    plan = sampling.plan_split(KEY, FIXTURE)
    rows = sampling.prepare_control_recipes(KEY, plan, expected_split_sha256=SPLIT_SHA256, excluded_seeds=RESERVED,
                                           excluded_ids=("S0001", "S0002", "S7877", "S6121"))
    view = [(r.assignment.slot.n, r.assignment.slot.index, r.assignment.role, r.opaque_id, r.baseline_km) for r in rows]
    require(sha256(sampling._encode(view)).hexdigest() == VIEW_SHA256, "Upstream artificial recipes differ")
    upstream = (*(v for r in rows for v in astuple(r.seeds)), *(sampling._split_seed(KEY, FIXTURE, n) for n in sampling.STRATA),
                sampling._seed(KEY, FIXTURE, "opaque-ids"))
    streams = {r.assignment.slot: {side: render.camera_streams(r, side) for side in ("A", "B")} for r in rows}
    cameras = tuple(s for sides in streams.values() for s in sides.values())
    render.verify_render_streams(cameras, upstream, RESERVED)
    try:
        render.verify_render_streams((replace(cameras[0], shot=upstream[0]),), upstream, RESERVED)
    except sampling.SamplingConflict:
        pass
    else:
        raise ValueError("Artificial sensor/upstream conflict was not rejected")
    return {r.assignment.slot: r for r in rows}, streams, 2 * len(cameras)


def _traced_render(design, scene, side, times, streams):
    calls = []
    generator = sampling._generator

    class Traced:
        def __init__(self, seed):
            self.seed, self.rng = seed, generator(seed)
            self.bit_generator = self.rng.bit_generator

        def poisson(self, expected):
            calls.append((self.seed, "poisson", expected.shape))
            return self.rng.poisson(expected)

        def normal(self, mean, std, size):
            calls.append((self.seed, "normal", size))
            return self.rng.normal(mean, std, size)

        def permutation(self, n):
            calls.append((self.seed, "permutation", n))
            return self.rng.permutation(n)

    with patch.object(sampling, "_generator", Traced):
        result = render.render_control_camera(design, scene, side, times, streams=streams)
    wanted = [(streams.shot, "poisson", (512, 512)), (streams.read, "normal", (512, 512))] * len(times)
    wanted += [(streams.local_id, "permutation", len(scene["targets"]))]
    require(calls == wanted, "Renderer consumed an incorrect stream, mechanism, or frame count")
    return result


def _replay_first(design, scene, side, labels, streams):
    # Independent in-memory first-frame reconstruction with the numerical PSF.
    c, camera = design.c, design.c.default_camera()
    expected = np.full((512, 512), (scene["background_rate"] + camera["dark_current_e_per_pixel_s"]) * camera["exposure_s"])
    sums = np.zeros(len(scene["targets"]))
    for node, weight in enumerate(labels["exposure_weights"]):
        for j, (point, flux) in enumerate(zip(labels["exposure_node_uv_px"][0, node],
                                               labels["exposure_node_flux_e"][0, node], strict=True)):
            sums[j] += c.add_psf(expected, *point, weight * flux, camera["psf_sigma_px"])
    require(np.array_equal(sums, labels["expected_e_on_sensor"][0]), "PSF electron totals differ on replay")
    shot = np.random.Generator(np.random.PCG64(streams.shot)).poisson(expected)
    read = np.random.Generator(np.random.PCG64(streams.read)).normal(0, camera["read_noise_e_rms"], expected.shape)
    dn = np.rint((shot.clip(max=camera["full_well_e"]) + read) / camera["gain_e_per_dn"] + camera["bias_dn"])
    ids = np.random.Generator(np.random.PCG64(streams.local_id)).permutation(len(sums)) + (101 if side == "A" else 201)
    return dn.clip(0, 65535).astype(np.uint16), ids


def _unchanged(a, b, *, omit=()):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a if k not in omit)


def _control_case(design, recipe, streams):
    n = recipe.assignment.slot.n
    scene = render.control_scene(recipe, design)
    times = np.arange(0., 121., 2.)
    ra, rb = (design.c.kepler(scene["cameras"][side], 0.)[0] for side in ("A", "B"))
    require(abs(np.linalg.norm(ra - rb) - recipe.baseline_km * 1000.) <= 1e-5, "Explicit control baseline drift")
    evidence = {}
    for side in ("A", "B"):
        streams_side = streams[side]
        pixels, labels, stats = _traced_render(design, scene, side, times, streams_side)
        require(pixels.shape == (61, 512, 512) and pixels.dtype == np.uint16 and np.array_equal(labels["time_s"], times),
                "Control image tensor or exposure midpoints differ")
        require(labels["uv_px"].shape == (61, n, 2) and labels["exposure_node_time_s"].shape == (61, 5)
                and np.isfinite(labels["uv_px"]).all() and labels["sensor_artifacts"].shape == (0, 5), "Invalid numerical control truth")
        offsets, weights = design.c.gaussian_nodes(design.c.default_camera(), 5)
        require(np.array_equal(labels["exposure_node_time_s"], times[:, None] + offsets[None, :])
                and np.array_equal(labels["exposure_weights"], weights), "Exposure integration nodes differ")
        first, ids = _replay_first(design, scene, side, labels, streams_side)
        require(np.array_equal(pixels[0], first) and np.array_equal(labels["local_truth_track_id"], ids)
                and np.array_equal(ids, sampling.local_truth_ids(recipe, side)), "Independent pixel or private ID replay differs")

        # Re-render a fixed three-frame prefix. Changing one explicit domain at
        # a time must affect only its intended outputs; no draw is replaced.
        prefix = times[:3]
        pixels0, labels0, stats0 = _traced_render(design, scene, side, prefix, streams_side)
        require(np.array_equal(pixels0, pixels[:3]) and stats0["frame_sha256_le_uint16"] == stats["frame_sha256_le_uint16"][:3],
                "Artificial frame prefix is not reproducible")
        for mechanism, seed in MUTATION.items():
            mutated = replace(streams_side, **{mechanism: seed})
            after, truth, _ = _traced_render(design, scene, side, prefix, mutated)
            if mechanism == "local_id":
                require(np.array_equal(pixels0, after) and _unchanged(labels0, truth, omit=("local_truth_track_id",))
                        and not np.array_equal(labels0["local_truth_track_id"], truth["local_truth_track_id"]),
                        "Local ID changed sensor pixels or did not consume its stream")
            else:
                require(not np.array_equal(pixels0, after) and _unchanged(labels0, truth, omit=("sensor_saturation_counts",)),
                        "Sensor stream did not change pixels or changed deterministic/private truth")
        evidence[side] = {"frames": len(pixels), "pixel_sha256": sha256(pixels.astype("<u2", copy=False).tobytes()).hexdigest(),
                          "electron_balance_error": stats["max_electron_balance_error"], "shot_calls": len(times),
                          "read_calls": len(times), "local_id_calls": 1}
    # A change to one camera's input parent cannot change the other camera's recipe.
    for side, opposite in (("A", "B"), ("B", "A")):
        altered = replace(recipe, seeds=replace(recipe.seeds, **{f"noise_{side.lower()}": 43, f"local_id_{side.lower()}": 47}))
        require(render.camera_streams(altered, opposite) == streams[opposite]
                and render.camera_streams(altered, side) != streams[side], "Camera derivation is not isolated")
    return {"n": n, "baseline_km": recipe.baseline_km, "camera_checks": evidence}


def _forbidden(*_args, **_kwargs):
    raise AssertionError("Artificial renderer called an implicit legacy source of randomness or generation")


def main():
    require(sys.argv[1:] == [] and load(Path("/config.json")) == JOB, "Only the fixed artificial job is accepted")
    require(not any(Path(p).exists() for p in ("/home/DATA", "/legacy/data", "/legacy/src/generate.py", "/input", "/eval", "/app/data")),
            "Artificial worker can see a dataset or legacy writer")
    require(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in ("/", "/app", "/legacy/src", "/runtime", "/config.json")),
            "Artificial source or configuration is not read-only")
    require(resource.getrlimit(resource.RLIMIT_AS) == (AS_BYTES, AS_BYTES), "Worker address-space ceiling differs")
    import design

    threads = [p["num_threads"] for p in threadpool_info()]
    require(threads and set(threads) == {1}, "Expected single-thread numerical libraries")
    with patch.multiple(design, seed=_forbidden, family=_forbidden, make=_forbidden), \
            patch.multiple(design.c, generate=_forbidden, sample_sensor=_forbidden), \
            patch.multiple(np.random, default_rng=_forbidden, seed=_forbidden, poisson=_forbidden, normal=_forbidden, permutation=_forbidden):
        recipes, streams, mechanism_streams = _fixture()
        cases = []
        for n, idx, km in CASES:
            slot = sampling.Slot(n, idx)
            recipe = recipes[slot]
            require(recipe.baseline_km == km, "Unregistered artificial control branch")
            cases.append(_control_case(design, recipe, streams[slot]))
    counts = Counter(case["n"] for case in cases)
    require(len(cases) == 4 and counts == {6: 2, 8: 2} and "generate" not in sys.modules, "Artificial coverage or isolation differs")
    write(Path("/output/receipt.json"), {"status": "ARTIFICIAL_RENDER_WIRING_PASSED_NO_AUTHORIZATION", **FLAGS,
          "formal_seeds_or_roster_created": False, "old_payloads_accessed": False, "images_persisted": 0,
          "frames_rendered_in_primary_checks": sum(c["frames"] for case in cases for c in case["camera_checks"].values()),
          "mechanism_streams_checked": mechanism_streams, "explicit_stream_trace_verified": True, "component_mutations_verified": True,
          "no_legacy_seed_or_writer": True, "collision_rejected": True, "cases": cases,
          "namespace_ids": namespace_ids(), "thread_counts": threads, "address_space_bytes": AS_BYTES})


if __name__ == "__main__":
    main()
