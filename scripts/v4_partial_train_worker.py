"""Isolated v4 partial worker: a single anonymous public raw receipt, no labels."""

import argparse
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
import scipy
from threadpoolctl import threadpool_info

from dualstar.baselines import v4_partial_unknown as core
from dualstar.geometry.objective_v2 import V_FLOOR
from dualstar.io.v4_partial_candidate import admit_partial, configuration, semantic_hash, sequence_id
from v4_candidate_artifacts import load, require, write
from v4_f0_worker import file_sha256, isolation_receipt

METHOD = "v4-partial-unknown-train-v1"
MEMORY_BYTES = 2**31


def runtime_versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__}


def settings():
    return {"admission": configuration(), "solver": {
        "method": METHOD, "reused_core": core.METHOD, "objective": "objective_v2_two_epoch_edges_plus_unmatched_penalties",
        "penalty_per_complete_track": core.PENALTY, "penalty_rule": "constant_both_sides_from_gate_B1_not_calibrated",
        "max_complete_tracks_per_side": core.MAX_TRACKS, "seed_edges": core.SEED_EDGES, "max_seeds": core.MAX_SEEDS,
        "seed_order": "sha256_ascii_tuple_then_lexicographic", "seed_rng": core.SEED, "max_roots_per_seed": core.MAX_ROOTS,
        "max_branches_per_root": 4, "solver_wall_s": core.WALL_S, "refinement": "none",
        "min_bearing_span": core.MIN_SPAN, "min_design_ratio": core.MIN_DESIGN_RATIO, "min_parallax_sine": core.MIN_PARALLAX,
        "min_pose_jacobian": core.MIN_JACOBIAN, "min_pose_jacobian_ratio": core.MIN_JACOBIAN_RATIO, "rival_gap": core.RIVAL_GAP,
        "variance_floor": V_FLOOR, "confirmation_policy": "candidate_only"}, "address_space_bytes": MEMORY_BYTES}


def _commit(name, doc):
    pending = Path(f"/output/{name}.pending")
    write(pending, doc)
    pending.rename(Path(f"/output/{name}.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opaque_id", type=sequence_id)
    sid = parser.parse_args().opaque_id
    start = time.monotonic()
    directory = Path("/input") / sid
    require({p.name for p in directory.iterdir()} == {"raw_view.json"}, "Unexpected input files")
    isolation = isolation_receipt(sid)
    job_path = Path("/config.json")
    job = load(job_path)
    require(job.keys() == {"selected_raw_view_sha256", "tracking_sha256", "configuration", "runtime_versions"}
            and job["configuration"] == settings() and job["runtime_versions"] == runtime_versions(), "Worker settings changed")
    cv2.setNumThreads(1)
    pools = [{"api": p["internal_api"], "num_threads": p["num_threads"], "version": p["version"]} for p in threadpool_info()]
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    require(pools and all(p["num_threads"] == 1 for p in pools) and cv2.getNumThreads() == 1
            and limits == [MEMORY_BYTES, MEMORY_BYTES], "Worker resource limits not enforced")
    raw = directory / "raw_view.json"
    require(file_sha256(raw) == job["selected_raw_view_sha256"], "Raw view changed")
    view = load(raw)
    loaded = time.monotonic()
    batch, decision = admit_partial(view, scene_id=sid, tracking_sha256=job["tracking_sha256"])
    _commit("admission", {"scene_id": sid, "job_sha256": file_sha256(job_path), "isolation": isolation,
                          "thread_pools": pools, "opencv_threads": cv2.getNumThreads(), "versions": runtime_versions(),
                          "address_space_rlimit": limits, "decision": decision, "public_load_s": loaded - start,
                          "admission_s": time.monotonic() - loaded, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    if batch is not None:
        start = time.monotonic()
        out = core.solve_partial_unknown_synthetic(batch.exposures, batch.tracks_a, batch.tracks_b)
        _commit("prediction", {**out, "method": METHOD, "scene_id": sid, "input_hash": decision["raw_batch_sha256"],
                               "public_admission_sha256": semantic_hash(decision), "confirmation_policy": "candidate_only",
                               "predicted_mapping": out["candidates"][0]["edges"] if out["candidates"] else [],
                               "solver_s": time.monotonic() - start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
