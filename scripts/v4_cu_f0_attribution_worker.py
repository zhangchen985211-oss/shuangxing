"""Record the frozen F0 and one diagnostic threshold on one public sequence."""

from dataclasses import asdict, replace
from pathlib import Path
import resource
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.f0 import F0Config, _localize
from dualstar.f0_background_exact import reflect_median
from dualstar.f0_exact import _peaks_from_background
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import exposure_digest, isolation_receipt

SIDES = ("A", "B")
FRAMES = tuple(range(22, 39))
BASE, PROBE = 5., 4.
MEMORY = 2**31


def job_configuration():
    return {"f0": {**asdict(F0Config()), "thresholds": [BASE]},
            "probe_threshold": PROBE, "frames": list(FRAMES)}


def stages(image, inv_k, config):
    background, _ = reflect_median(image, config.background_window)
    frame = image.astype(np.float32)
    probe = replace(config, thresholds=(PROBE,))
    # Radius zero keeps every score-qualified local maximum, with the same MAD.
    no_nms = SimpleNamespace(**{**asdict(probe), "nms_radius_px": 0})
    seeds = [{k: peak[k] for k in ("seed_u", "seed_v", "score")}
             for peak in _peaks_from_background(frame, no_nms, background)]
    return {"pre_nms_ge4": seeds,
            **{key: [_localize(frame, peak, inv_k, cfg)
                     for peak in _peaks_from_background(frame, cfg, background)]
               for key, cfg in (("baseline_5", config), ("probe_4", probe))}}


def main():
    [sid] = sys.argv[1:]
    sid = sequence_id(sid)
    job_path = Path("/config.json")
    job = load(job_path)
    require(job == job_configuration(), "Unexpected F0 diagnostic configuration")
    iso = isolation_receipt(sid)
    require(not any(Path(p).exists() for p in ("/legacy", "/evaluation_only", "/private_truth")),
            "A private path is mounted in the F0 worker")
    cv2.setNumThreads(1)
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    pools = [p["num_threads"] for p in threadpool_info()]
    require(limits == [MEMORY, MEMORY] and set(pools) == {1} and cv2.getNumThreads() == 1,
            "F0 worker resource contract differs")
    seq = read_public_sequence(Path("/input"), sid)
    inv_k = np.linalg.inv(seq.camera.intrinsics)
    cfg = F0Config(**job["f0"])
    frames, arrays = [], {}
    for side, exposure in zip(SIDES, (seq.a, seq.b), strict=True):
        arrays[side] = exposure_digest(exposure)
        for frame in FRAMES:
            frames.append({"camera": side, "frame": frame, "timestamp_s": float(exposure.timestamps_s[frame]),
                           **stages(exposure.images[frame], inv_k, cfg)})
    pending = Path("/output/result.pending")
    write(pending, {"opaque_id": sid, "job_sha256": digest(job_path), "isolation": iso, "arrays": arrays,
                    "limits": limits, "native_threads": pools, "opencv_threads": cv2.getNumThreads(), "frames": frames})
    pending.rename(pending.with_name("result.json"))


if __name__ == "__main__":
    main()
