"""Run the frozen U solver on one public, already-localized development view."""

from pathlib import Path
import resource
import sys

import cv2
from dualstar.baselines import g0_v4_uniform_refit as uniform
from dualstar.io.v4_candidate import admit_candidate
from threadpoolctl import threadpool_info
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import isolation_receipt


def main(sid, deadline):
    job = load(Path("/config.json"))
    source = Path("/input") / sid / "raw_view.json"
    require(job["solver"] == uniform.configuration() and job["view_sha256"] == digest(source)
            and {p.name for p in source.parent.iterdir()} == {source.name}, "Unexpected U solver job or input")
    isolation = isolation_receipt(sid)
    cv2.setNumThreads(1)
    pools = [pool["num_threads"] for pool in threadpool_info()]
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    require(limits == [2**31] * 2 and pools and set(pools) == {1}
            and cv2.getNumThreads() == 1, "Unexpected solver resources")
    batch, decision = admit_candidate(load(source), scene_id=sid, tracking_sha256=job["tracking_sha256"])
    require(batch is not None and batch.input_hash == job["input_hash"], "U solver view does not replay")
    prediction = uniform.solve(batch, deadline=float(deadline))
    pending = Path("/output/result.pending")
    write(pending, {"job_sha256": digest(Path("/config.json")), "isolation": isolation, "admission": decision,
                    "limits": limits, "threads": pools, "prediction": prediction})
    pending.rename(Path("/output/result.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
