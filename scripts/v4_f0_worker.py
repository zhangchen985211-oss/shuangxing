"""Isolated worker: one opaque v4 sequence, no roster or evaluation input."""

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_info

from dualstar.f0 import F0Config, detect_frame
from dualstar.io.v4_reader import read_public_sequence, select_exposure_pairs, sequence_id


NAMESPACES = ("mnt", "pid", "net", "ipc", "uts", "user")
READ_ONLY = ("/", "/app", "/input", "/config.json", "/runtime", "/usr", "/lib", "/lib64")
PERSISTENT_OUTPUT = "/output"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def exposure_digest(exposure):
    return {"shape": list(exposure.images.shape), "dtype": "uint16",
            "pixels_le_c_order_sha256": sha256(np.asarray(exposure.images, dtype="<u2", order="C")).hexdigest(),
            "timestamps_le_sha256": sha256(np.asarray(exposure.timestamps_s, dtype="<f8", order="C")).hexdigest()}


def namespace_ids():
    return {key: os.readlink(f"/proc/self/ns/{key}") for key in NAMESPACES}


def isolation_receipt(opaque_id):
    read_only = {p: bool(os.statvfs(p).f_flag & os.ST_RDONLY) for p in READ_ONLY}
    writable = {p: not bool(os.statvfs(p).f_flag & os.ST_RDONLY) for p in (PERSISTENT_OUTPUT, "/tmp")}
    unavailable = {p: not Path(p).exists() for p in
                   ("/home/DATA", "/eval", f"/input/{opaque_id}/evaluation_only")}
    mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    expected = (*READ_ONLY, PERSISTENT_OUTPUT, "/tmp", "/proc", "/dev")
    ephemeral = ("/tmp", "/proc", "/dev")

    def under(path, base):
        return path == base or path.startswith(base + "/")

    if (not all(read_only.values()) or not all(writable.values()) or not all(unavailable.values())
            or {p.name for p in Path("/input").iterdir()} != {opaque_id}
            or any(not any(under(row[4], p) for p in expected) for row in mounts)
            or any("rw" in row[5].split(",") and row[4] != PERSISTENT_OUTPUT
                   and not any(under(row[4], p) for p in ephemeral) for row in mounts)):
        raise RuntimeError("v4 worker mount contract was not met")
    threads = {key: os.environ.get(key) for key in THREAD_ENV}
    if set(threads.values()) != {"1"}:
        raise RuntimeError("Expected single-threaded worker libraries")
    return {"backend": "bwrap_unshare_all", "namespaces": namespace_ids(), "read_only": read_only,
            "writable": writable, "unavailable": unavailable,
            "mounts": sorted({(row[4], row[5]) for row in mounts}),
            "thread_environment": threads}


def pair_windows(sequence, config):
    params = {key: config[key] for key in ("center_s", "target_tolerance_s", "sync_tolerance_s")}
    windows = []
    for duration in config["durations_s"]:
        for k in config["epochs"]:
            pairs = select_exposure_pairs(sequence.a.timestamps_s, sequence.b.timestamps_s,
                                          duration_s=duration, k=k, **params)
            windows.append({"duration_s": duration, "k": k, "status": "paired" if pairs else "no_complete_pairing",
                            "pairs": [asdict(pair) for pair in pairs] if pairs else []})
    return windows


def localize_primary(sequence, config, windows):
    f0 = F0Config(**config["f0"])
    needed = {"A": set(), "B": set()}
    for window in windows:
        if window["duration_s"] == config["primary_duration_s"]:
            for pair in window["pairs"]:
                needed["A"].add(pair["frame_a"])
                needed["B"].add(pair["frame_b"])
    results = []
    for name, camera_frames in (("A", sequence.a), ("B", sequence.b)):
        for index in sorted(needed[name]):
            start = time.monotonic()
            peaks = detect_frame(camera_frames.images[index], sequence.camera, f0)
            results.append({"camera": name, "frame": index, "timestamp_s": float(camera_frames.timestamps_s[index]),
                            "f0_elapsed_s": time.monotonic() - start, "peaks": peaks})
    return results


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
    windows = pair_windows(sequence, config)
    frames = localize_primary(sequence, config, windows)
    write_json(Path(PERSISTENT_OUTPUT) / "result.json", {
        "opaque_id": args.opaque_id, "config_sha256": file_sha256(config_path), "isolation": isolation,
        "arrays": {"A": exposure_digest(sequence.a), "B": exposure_digest(sequence.b)},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        "thread_pools": pools, "windows": windows, "frames": frames,
        "worker_elapsed_s": time.monotonic() - start,
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })


if __name__ == "__main__":
    main()
