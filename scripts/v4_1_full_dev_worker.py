"""Frozen candidate-only F0-to-pose smoke worker for one anonymous full-frame fixture."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import resource
import sys
import time

import cv2
from threadpoolctl import threadpool_info

from dualstar.baselines.g0_v4_rank import configuration, solve
from dualstar.f0 import F0Config
from dualstar.f0_tracking import TrackingConfig
from dualstar.io.v4_candidate import admit_candidate, admission_configuration, canonical_json
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from dualstar.io.v4_tracklets import adapt_result
from v4_1_dev_public_probe import public_arrays
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_track_worker import localize_continuous, track_windows
from v4_f0_worker import isolation_receipt, pair_windows

MEMORY_BYTES = 2**31
BUDGET_S = 60.
SOLVER_RESERVE_S = 2.
TIMESTAMPS = list(map(float, range(0, 121, 2)))
PAIRS = [{"target_s": t, "frame_a": i, "frame_b": i, "time_a_s": t, "time_b_s": t} for i, t in ((22, 44.), (38, 76.))]
ARM = "norm_r2"


def job_config():
    return {"role": "dev_only", "release_authorized": False, "exposures": {
        "center_s": 60., "durations_s": [32.], "primary_duration_s": 32., "epochs": [2], "target_tolerance_s": 1.,
        "sync_tolerance_s": .05, "f0": {**asdict(F0Config()), "thresholds": [5.]}},
        "tracking": asdict(TrackingConfig()), "adapter": {"primary_duration_s": 32., "epochs": [2], "thresholds": [5.]},
        "admission": admission_configuration(), "solver": configuration(ARM, 1), "address_space_bytes": MEMORY_BYTES,
        "outer_budget_s": BUDGET_S, "solver_reserve_s": SOLVER_RESERVE_S}


def admitted(track, camera, cfg):
    track_sha = sha256(canonical_json(track)).hexdigest()
    [view] = adapt_result(track, camera, cfg["adapter"], track_sha)
    batch, decision = admit_candidate(view, scene_id=track["opaque_id"], tracking_sha256=track_sha)
    require(view["status"] != "input_invalid" and "INPUT_INVALID" not in decision["reasons"], "Internal public handoff is inconsistent")
    return batch, decision


def main():
    start = time.monotonic()
    sid, stop = sys.argv[1:]
    sid, stop = sequence_id(sid), float(stop)
    job = Path("/config.json")
    cfg = job_config()
    require(0 < stop - start <= BUDGET_S and load(job) == cfg, "Non-development configuration or invalid deadline")
    cv2.setNumThreads(1)
    pools = [p["num_threads"] for p in threadpool_info()]
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    require(pools and set(pools) == {1} and cv2.getNumThreads() == 1 and limits == [MEMORY_BYTES] * 2, "Worker limits differ")
    iso = isolation_receipt(sid)
    require(not Path("/legacy").exists() and not Path("/evaluation_only").exists(), "Legacy generator or truth is accessible")
    sequence = read_public_sequence(Path("/input"), sid)
    arrays = public_arrays(sequence)
    windows = pair_windows(sequence, cfg["exposures"])
    require(windows[0]["pairs"] == PAIRS, "Full-grid exposure pairing changed")
    after_read = time.monotonic()
    frames = list(localize_continuous(sequence, cfg["exposures"], windows))
    localized = time.monotonic()
    for frame in frames:
        frame.pop("f0_elapsed_s")  # Keep solver's public provenance seed independent of clock noise.
    track = {"opaque_id": sid, "frames": frames, "windows": windows, "variants": track_windows(frames, windows, cfg)}
    tracked = time.monotonic()
    batch, decision = admitted(track, sequence.camera, cfg)
    adapted = time.monotonic()
    pred = solve(batch, ARM, subsets=1, deadline=stop - SOLVER_RESERVE_S) if batch is not None else None
    solved = time.monotonic()
    pending = Path("/output/result.pending")
    write(pending, {"opaque_id": sid, "job_sha256": digest(job), "isolation": iso, "arrays": arrays,
                    "resources": {"address_space_limits": limits, "library_threads": pools, "opencv_threads": cv2.getNumThreads(),
                                  "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                    "phase_s": {"setup_read_pair_and_digest": after_read - start, "f0": localized - after_read,
                                "tracking": tracked - localized, "adapter_admission": adapted - tracked, "solver": solved - adapted},
                    "tracking": track, "admission": decision, "prediction": pred})
    pending.rename(Path("/output/result.json"))


if __name__ == "__main__":
    main()
