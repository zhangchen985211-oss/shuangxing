"""Read only one anonymous public scene. No truth, renderer or lineage inputs."""

from dataclasses import asdict
from pathlib import Path
import resource
import sys

from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import read_public_sequence, select_exposure_pairs, sequence_id
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import exposure_digest, isolation_receipt


def public_arrays(sequence):
    return {"A": exposure_digest(sequence.a), "B": exposure_digest(sequence.b)}


def pair(sequence, window):
    pairs = select_exposure_pairs(sequence.a.timestamps_s, sequence.b.timestamps_s, **window)
    return [asdict(p) for p in pairs] if pairs else []


def main():
    [opaque_id] = sys.argv[1:]
    sid = sequence_id(opaque_id)
    config = Path("/config.json")
    job = load(config)
    require(set(job) == {"window", "address_space_bytes"}, "Non-public job fields")
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    pools = threadpool_info()
    require(limits == [job["address_space_bytes"]] * 2 and pools and all(p["num_threads"] == 1 for p in pools), "Worker resources differ")
    isolation = isolation_receipt(sid)
    sequence = read_public_sequence(Path("/input"), sid)
    write(Path("/output/probe.json"), {"opaque_id": sid, "config_sha256": digest(config), "isolation": isolation,
                                       "thread_counts": [p["num_threads"] for p in pools], "address_space_limits": limits,
                                       "arrays": public_arrays(sequence), "pairs": pair(sequence, job["window"])})


if __name__ == "__main__":
    main()
