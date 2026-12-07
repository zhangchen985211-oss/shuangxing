"""Render two preregistered development fixtures; never call the legacy writer/CLI."""

import json
from pathlib import Path
import resource

import design
import generate
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import CAMERA_FIELDS, PIXEL_CONVENTION, TIME_CONVENTION
from v4_1_dev_family import audit_families, signature
from v4_candidate_artifacts import digest, require, write

PRIVATE_FIELDS = ("time_s", "target_id", "local_truth_track_id", "visible_geometry", "uv_px", "expected_e_on_sensor",
                  "nearest_visible_px", "observer_position_m", "target_position_m", "R_eci_to_camera", "depth_m",
                  "exposure_node_time_s", "exposure_weights")


def base_state(scene):
    def state(el):
        r, v = design.c.kepler(el, 0.)
        return np.concatenate((r, v))

    return signature(state(scene["reference"]), [state(el) for el in scene["targets"]])


def family_row(fid, namespace):
    return {"family_id": fid, "namespace": namespace, "base_seed": design.seed(fid), **base_state(design.family(fid))}


def main():
    config = json.loads(Path("/config.json").read_text())
    dev, legacy, output = config["development"], config["legacy"], Path("/output")
    pools = threadpool_info()
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    require(dev["role"] == "dev_only" and dev["release_authorized"] is False and design.MASTER_SEED == legacy["master_seed"]
            and limits == [dev["worker_address_space_bytes"]] * 2
            and pools and all(p["num_threads"] == 1 for p in pools), "Renderer boundary or configuration differs")
    # Reconstruct unmodified old parent states from metadata + source only.
    # No old images, evaluation payloads, or prediction files are mounted.
    old = [family_row(fid, "legacy_v4_reconstructed") for fid in legacy["family_ids"]]
    design.MASTER_SEED = dev["master_seed"]
    new = [family_row(r["family_id"], dev["seed_namespace"]) for r in dev["scenes"]]
    comparison = audit_families(old, new)
    private = output / "evaluation_only"
    private.mkdir(mode=0o700)
    family_path = private / "family_provenance.json"
    write(family_path, {"legacy_reconstructed": old, "development": new, "comparison": comparison})
    require(not comparison["conflicts"], "Development base family conflicts with the registered deduplication rule")
    public = output / "public"
    public.mkdir()
    generated = {}
    for row, parent in zip(dev["scenes"], new, strict=True):
        sid, fid, profile = row["opaque_id"], row["family_id"], row["profile_index"]
        scene, cfg, camera, grid = design.make(fid, profile)
        require(base_state(scene)["state_sha256"] == parent["state_sha256"]
                and len(scene["targets"]) == row["target_count"], "Control profile changed the registered parent")
        selected = np.array(dev["original_exposure_times_s"], dtype=np.float64)
        require(all(np.isin(selected, grid[side]).all() for side in ("A", "B")), "Preflight invented exposure times")
        here = public / sid / "algorithm_input"
        here.mkdir(parents=True)
        truth = private / sid
        truth.mkdir(mode=0o700)
        camera_doc = {"K": design.c.intrinsic(camera).tolist(), "width": camera["width"], "height": camera["height"],
                      "distortion_coefficients": [0.] * 5, "exposure_s": camera["exposure_s"],
                      "time_convention": TIME_CONVENTION, "pixel_convention": PIXEL_CONVENTION}
        require(camera_doc.keys() == CAMERA_FIELDS, "Public camera schema differs")
        write(here / "camera.json", camera_doc)
        seeds = {}
        for side, noise, truth_id in (("A", 11, 21), ("B", 12, 22)):
            seeds[side] = {"noise": design.seed(fid, profile, noise), "truth_local_id": design.seed(fid, profile, truth_id)}
            images, labels, _ = generate.simulate_camera(scene, cfg, camera, side, selected, np.random.default_rng(seeds[side]["noise"]))
            with (here / f"{side}.npz").open("xb") as stream:
                np.savez_compressed(stream, images=images, timestamps_s=selected)
            with (truth / f"{side}_truth.npz").open("xb") as stream:
                np.savez_compressed(stream, **{k: labels[k] for k in PRIVATE_FIELDS})
        generated[sid] = {"family_id": fid, "profile_index": profile, "role": "dev_only", "base_seed": parent["base_seed"],
                          "seeds": seeds, "truth_files": {p.name: digest(p) for p in sorted(truth.iterdir())}}
        print(f"{sid}: development-only render complete", flush=True)
    write(private / "renderer.json", {"development_master_seed": dev["master_seed"], "family_provenance_sha256": digest(family_path),
                                      "rows": generated, "address_space_limits": limits, "thread_counts": [p["num_threads"] for p in pools]})


if __name__ == "__main__":
    main()
