"""Full 61-exposure continuation of the two already-consumed development families."""

from pathlib import Path
import resource
import time

import design
import generate
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import CAMERA_FIELDS, PIXEL_CONVENTION, TIME_CONVENTION
from v4_1_dev_render import PRIVATE_FIELDS
from v4_1_full_dev_lineage import audit, record
from v4_candidate_artifacts import digest, load, require, write


def state(elements):
    return np.concatenate(design.c.kepler(elements, 0.)).tolist()


def main():
    request = load(Path("/config.json"))
    old, dev = request["legacy"], request["development"]
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    pools = [p["num_threads"] for p in threadpool_info()]
    require(old["metadata_only"] is True and design.MASTER_SEED == old["master_seed"] and len(old["family_ids"]) == 50
            and dev["role"] == "dev_only" and dev["release_authorized"] is False and len(dev["scenes"]) == 2
            and limits == [2**31] * 2 and pools and set(pools) == {1}, "Unexpected render job or resource boundary")
    require(not Path("/legacy/data").exists() and not Path("/home/DATA").exists(), "Legacy data must not be mounted")
    start = time.monotonic()
    legacy = []
    for fid in old["family_ids"]:
        s, *_ = design.make(fid, 0)
        legacy.append(record(fid, "legacy_v4_reconstructed", old["master_seed"], s, state))
    design.MASTER_SEED = dev["master_seed"]
    jobs, lineage = [], []
    for row in dev["scenes"]:
        fid = row["family_id"]
        s, cfg, camera, ts = design.make(fid, 0)
        require(row["profile_index"] == 0 and len(s["targets"]) == row["target_count"]
                and all(np.array_equal(ts[side], np.arange(0., 121., 2.)) for side in ("A", "B")), "Wrong full-grid control fixture")
        lineage.append(record(fid, dev["seed_namespace"], dev["master_seed"], s, state))
        jobs.append((row, s, cfg, camera, ts))
    comparison = audit(legacy, lineage)
    private, public = Path("/output/evaluation_only"), Path("/output/public")
    private.mkdir(mode=0o700)
    lineage_path = private / "family_provenance.json"
    write(lineage_path, {"legacy_reconstructed": legacy, "development": lineage, "comparison": comparison})
    require(not comparison["conflicts"], "Dev shared-orbit or seed conflict; no rendering and no substitute")
    for (row, s, cfg, camera, ts), origin in zip(jobs, lineage, strict=True):
        sid = row["opaque_id"]
        folder, truth = public / sid / "algorithm_input", private / sid
        folder.mkdir(parents=True)
        truth.mkdir(mode=0o700)
        doc = {"K": design.c.intrinsic(camera).tolist(), "width": camera["width"], "height": camera["height"],
               "distortion_coefficients": [0.] * 5, "exposure_s": camera["exposure_s"], "time_convention": TIME_CONVENTION,
               "pixel_convention": PIXEL_CONVENTION}
        require(doc.keys() == CAMERA_FIELDS and camera["width"] == camera["height"] == 512, "Unexpected public camera contract")
        write(folder / "camera.json", doc)
        scene_started = time.monotonic()
        rows = {}
        for side in ("A", "B"):
            pixels, labels, stats = generate.simulate_camera(s, cfg, camera, side, ts[side],
                                                               np.random.default_rng(origin["seeds"][f"noise_{side}"]))
            pub, lab = folder / f"{side}.npz", truth / f"{side}_truth.npz"
            with pub.open("xb") as stream:
                np.savez_compressed(stream, images=pixels, timestamps_s=ts[side])
            with lab.open("xb") as stream:
                np.savez_compressed(stream, **{key: labels[key] for key in PRIVATE_FIELDS})
            rows[side] = {"public_sha256": digest(pub), "truth_sha256": digest(lab),
                          "pixel_frame_sha256": stats["frame_sha256_le_uint16"],
                          "max_electron_balance_error": stats["max_electron_balance_error"]}
        write(truth / "render.json", {"role": "dev_only", "family_id": origin["family_id"], "baseline_km": s["baseline_km"],
                                     "camera_sha256": digest(folder / "camera.json"), "sides": rows,
                                     "render_wall_s": time.monotonic() - scene_started})
        print(f"{sid}: exported 61 + 61 original exposures", flush=True)
    write(private / "renderer.json", {"family_provenance_sha256": digest(lineage_path), "thread_counts": pools,
                                      "address_space_limits": limits, "elapsed_s": time.monotonic() - start})


if __name__ == "__main__":
    main()
