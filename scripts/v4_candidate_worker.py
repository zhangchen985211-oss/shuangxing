"""Read exactly one public raw view, emit admission, then solve if admitted."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
import scipy
from threadpoolctl import threadpool_info

from dualstar.baselines.g0_v4 import solve_g0_v4, solver_configuration
from dualstar.io.v4_candidate import admit_candidate, admission_configuration
from dualstar.io.v4_reader import sequence_id
from v4_candidate_artifacts import load, require, write
from v4_f0_worker import file_sha256, isolation_receipt


def runtime_versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__}


def commit(name, value):
    pending = Path(f"/output/{name}.pending")
    write(pending, value)
    pending.rename(Path(f"/output/{name}.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opaque_id", type=sequence_id)
    sid = parser.parse_args().opaque_id
    t0 = time.monotonic()
    directory = Path("/input") / sid
    require({p.name for p in directory.iterdir()} == {"raw_view.json"}, "Worker received unexpected input files")
    isolation = isolation_receipt(sid)
    job_path = Path("/config.json")
    job = load(job_path)
    require(job.keys() == {"selected_raw_view_sha256", "tracking_sha256", "configuration", "runtime_versions"}
            and job["configuration"] == {"admission": admission_configuration(), "solver": solver_configuration()}
            and job["runtime_versions"] == runtime_versions(), "Worker configuration or runtime differs from registration")
    cv2.setNumThreads(1)
    pools = [{"api": p["internal_api"], "num_threads": p["num_threads"], "version": p["version"]} for p in threadpool_info()]
    require(pools and all(p["num_threads"] == 1 for p in pools) and cv2.getNumThreads() == 1, "Unexpected worker thread pools")
    raw = (directory / "raw_view.json").read_bytes()
    require(sha256(raw).hexdigest() == job["selected_raw_view_sha256"], "Raw-view artifact hash differs")
    view = json.loads(raw)
    loaded = time.monotonic()
    batch, decision = admit_candidate(view, scene_id=sid, tracking_sha256=job["tracking_sha256"])
    commit("admission", {
        "scene_id": sid, "job_sha256": file_sha256(job_path), "isolation": isolation,
        "thread_pools": pools, "opencv_threads": cv2.getNumThreads(), "versions": runtime_versions(),
        "decision": decision, "public_receipt_load_s": loaded - t0, "admission_s": time.monotonic() - loaded,
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    if batch is not None:
        result = solve_g0_v4(batch)
        result["worker_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        commit("prediction", result)


if __name__ == "__main__":
    main()
