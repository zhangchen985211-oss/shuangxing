"""Isolated adapter: read one public camera and one frozen F0 tracking receipt."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import _camera, _json_object, sequence_id
from dualstar.io.v4_tracklets import INPUT_ERRORS, adapt_result, invalid_windows
from v4_f0_worker import file_sha256, isolation_receipt, write_json


def adapt_files(sid, tracking: Path, camera: Path, job):
    """Check the actual mounted inputs against the registered digests."""
    raw = tracking.read_bytes()
    if sha256(raw).hexdigest() != job["tracking_sha256"] or file_sha256(camera) != job["camera_sha256"]:
        raise ValueError(f"Public v4 adapter input changed: {sid}")
    config = job["configuration"]
    try:
        payload = json.loads(raw, object_pairs_hook=_json_object)
        public_camera = _camera(camera)
        claimed_id = payload["opaque_id"]
    except INPUT_ERRORS as exc:
        return invalid_windows(config, exc)
    if claimed_id != sid:
        raise ValueError("Tracking receipt belongs to a different sequence")
    return adapt_result(payload, public_camera, config, job["tracking_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opaque_id", type=sequence_id)
    sid = parser.parse_args().opaque_id
    directory = Path("/input") / sid
    if {p.name for p in directory.iterdir()} != {"camera.json", "tracking.json"}:
        raise RuntimeError("Expected exactly two public adapter input files")
    receipt = isolation_receipt(sid)
    pools = [{"internal_api": p["internal_api"], "num_threads": p["num_threads"], "version": p["version"]}
             for p in threadpool_info()]
    if not pools or any(p["num_threads"] != 1 for p in pools):
        raise RuntimeError("Unexpected library thread pool size")
    config = Path("/config.json")
    write_json(Path("/output/result.json"), {
        "opaque_id": sid, "job_sha256": file_sha256(config), "isolation": receipt, "thread_pools": pools,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        "windows": adapt_files(sid, directory / "tracking.json", directory / "camera.json",
                               json.loads(config.read_text(encoding="utf-8"))),
    })


if __name__ == "__main__":
    main()
