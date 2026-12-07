"""Isolated v4 continuous-window detector and two independent monocular trackers."""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_info

from dualstar.f0 import F0Config, detect_frame
from dualstar.f0_tracking import TrackingConfig, select_original_tracks, track_camera
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_f0_worker import PERSISTENT_OUTPUT, exposure_digest, file_sha256, isolation_receipt, pair_windows, write_json


def primary_windows(windows, config):
    return [w for w in windows if w["duration_s"] == config["primary_duration_s"]]


def frame_indices(windows, config, *, continuous):
    for camera in ("A", "B"):
        indices = sorted({p[f"frame_{camera.lower()}"] for w in primary_windows(windows, config) for p in w["pairs"]})
        if indices and continuous:
            yield camera, range(indices[0], indices[-1] + 1)
        else:
            yield camera, indices


def localize_continuous(sequence, config, windows):
    f0 = F0Config(**config["f0"])
    for camera, indices in frame_indices(windows, config, continuous=True):
        exposures = sequence.a if camera == "A" else sequence.b
        for i in indices:
            start = time.monotonic()
            peaks = detect_frame(exposures.images[i], sequence.camera, f0)
            yield {"camera": camera, "frame": i, "timestamp_s": float(exposures.timestamps_s[i]),
                   "f0_elapsed_s": time.monotonic() - start, "peaks": peaks}


def track_windows(frames, windows, config):
    exposures = config["exposures"]
    cfg = TrackingConfig(**config["tracking"])
    by_camera = {cam: [entry for entry in frames if entry["camera"] == cam] for cam in ("A", "B")}
    variants = []
    for threshold in exposures["f0"]["thresholds"]:
        tracks = {cam: track_camera(entries, threshold, cfg) for cam, entries in by_camera.items()}
        handoffs = []
        for window in primary_windows(windows, exposures):
            pairs = window["pairs"]
            if not pairs:
                handoffs.append({"k": window["k"], "status": "no_complete_pairing", "reasons": ["NO_COMPLETE_PAIRING"],
                                 "cameras": {}})
                continue
            cameras = {cam: select_original_tracks(tracks[cam], entries, [p[f"frame_{cam.lower()}"] for p in pairs])
                       for cam, entries in by_camera.items()}
            a, b = (len(cameras[cam]["eligible"]) for cam in by_camera)
            reasons = []
            if not a or not b:
                reasons.append("NO_COMPLETE_TRACKS")
            if any(r["stable"] and r["missing_selected_frames"] for c in cameras.values() for r in c["rejected"]):
                reasons.append("MISSING_OBSERVATION")
            if a != b:
                reasons.append("TRACK_COUNT_MISMATCH")
            if a not in (5, 6, 7, 8) or b not in (5, 6, 7, 8):
                reasons.append("N_UNSUPPORTED")
            if any(abs(p["time_a_s"] - p["time_b_s"]) > 1e-8 for p in pairs):
                reasons.append("TIME_NOT_ALIGNED")
            handoffs.append({"k": window["k"], "status": "inapplicable" if reasons else "complete_public_tracks",
                             "reasons": reasons, "cameras": cameras})
        variants.append({"threshold": threshold, "tracking": tracks, "windows": handoffs})
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opaque_id", type=sequence_id)
    args = parser.parse_args()
    start = time.monotonic()
    isolation = isolation_receipt(args.opaque_id)
    pools = [{"internal_api": p["internal_api"], "num_threads": p["num_threads"], "version": p["version"]}
             for p in threadpool_info()]
    if not pools or any(p["num_threads"] != 1 for p in pools):
        raise RuntimeError("Unexpected library thread pool size")
    config_path = Path("/config.json")
    config = json.loads(config_path.read_text())
    sequence = read_public_sequence(Path("/input"), args.opaque_id)
    exposures = config["exposures"]
    windows = pair_windows(sequence, exposures)
    frames = list(localize_continuous(sequence, exposures, windows))
    tracking_start = time.monotonic()
    variants = track_windows(frames, windows, config)
    write_json(Path(PERSISTENT_OUTPUT) / "result.json", {
        "opaque_id": args.opaque_id, "config_sha256": file_sha256(config_path), "isolation": isolation,
        "arrays": {"A": exposure_digest(sequence.a), "B": exposure_digest(sequence.b)},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        "thread_pools": pools, "windows": windows, "frames": frames, "variants": variants,
        "tracking_elapsed_s": time.monotonic() - tracking_start,
        "worker_elapsed_s": time.monotonic() - start,
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })


if __name__ == "__main__":
    main()
