"""Run one ranking arm on exactly one anonymous, frozen candidate view."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import cv2
from threadpoolctl import threadpool_info

from dualstar.baselines.g0_v4_rank import configuration, solve
from dualstar.io.v4_candidate import admit_candidate, admission_configuration
from dualstar.io.v4_reader import sequence_id
from v4_candidate_artifacts import load, require
from v4_candidate_worker import commit, runtime_versions
from v4_f0_worker import file_sha256, isolation_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opaque_id", type=sequence_id)
    sid = parser.parse_args().opaque_id
    start = time.monotonic()
    source = Path("/input") / sid
    require({p.name for p in source.iterdir()} == {"raw_view.json"}, "Unexpected worker input")
    isolation = isolation_receipt(sid)
    job_path = Path("/config.json")
    job = load(job_path)
    require(job.keys() == {"selected_raw_view_sha256", "tracking_sha256", "configuration",
                           "runtime_versions", "arm", "subsets"}, "Unexpected job fields")
    arm, subsets = job["arm"], job["subsets"]
    require(job["configuration"] == {"admission": admission_configuration(), "solver": configuration(arm, subsets)}
            and job["runtime_versions"] == runtime_versions(), "Worker configuration or runtime changed")
    cv2.setNumThreads(1)
    pools = [{"api": p["internal_api"], "num_threads": p["num_threads"], "version": p["version"]} for p in threadpool_info()]
    require(pools and all(p["num_threads"] == 1 for p in pools) and cv2.getNumThreads() == 1, "Unexpected worker threads")
    raw = (source / "raw_view.json").read_bytes()
    require(sha256(raw).hexdigest() == job["selected_raw_view_sha256"], "Raw view changed")
    view = json.loads(raw)
    loaded = time.monotonic()
    batch, decision = admit_candidate(view, scene_id=sid, tracking_sha256=job["tracking_sha256"])
    commit("admission", {"scene_id": sid, "job_sha256": file_sha256(job_path), "isolation": isolation,
                         "thread_pools": pools, "opencv_threads": cv2.getNumThreads(), "versions": runtime_versions(),
                         "decision": decision, "public_receipt_load_s": loaded - start, "admission_s": time.monotonic() - loaded})
    if batch is not None:
        prediction = solve(batch, arm, subsets=subsets)
        prediction["worker_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        commit("prediction", prediction)


if __name__ == "__main__":
    main()
