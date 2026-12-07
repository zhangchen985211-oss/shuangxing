"""Read-only scoring of the naturally generated, frozen endpoint top two."""
from __future__ import annotations

import csv
from dataclasses import replace
import errno
import json
from pathlib import Path
import resource
import sys
import time

import cv2
from threadpoolctl import threadpool_info

from dualstar.geometry.objective import observations_for_mapping
from dualstar.io.v3_reader import read_public_meta, read_scene
from v3_rebuild_v1_heldout import AS_BYTES, N, TIE_REL, inspect


def scores(batch, candidates: list[dict]) -> list[dict]:
    """Only each candidate's own pose and the original middle observations."""
    batch.require_core(n_supported=(N,), k_supported=(3,))
    if len(candidates) != 2 or len({tuple(row['mapping_columns']) for row in candidates}) != 2:
        raise ValueError("expected a distinct, frozen top two")
    fields = ("bearing_a", "bearing_b", "sigma_a_rad", "sigma_b_rad", "tangent_a", "tangent_b")
    results = []
    for row in candidates:
        mapping = row["mapping_columns"]
        obs = observations_for_mapping(batch, mapping)
        obs = replace(obs, **{key: getattr(obs, key)[N:2*N] for key in fields})
        results.append({"mapping_columns": mapping, **inspect(obs, row["pose"])})
    return results


def select(top: list[dict], middle: list[dict] | None, *, failed: bool = False) -> tuple[list[int], str]:
    if failed:
        return [], "execution_failure"
    endpoint = top[0]["mapping_columns"] if top else []
    if len(top) < 2:
        return endpoint, "single_candidate" if top else "no_candidate"
    if middle is None or [row["mapping_columns"] for row in middle] != [row["mapping_columns"] for row in top]:
        raise ValueError("middle score roster differs from the endpoint lock")
    if not all(row["positive_depth"] for row in middle):
        return endpoint, "middle_depth_invalid"
    left, right = (row["J"] for row in middle)
    if abs(left - right) <= TIE_REL * max(1., abs(left), abs(right)):
        return endpoint, "middle_numerical_tie"
    return (top[1]["mapping_columns"], "switch") if right < left else (endpoint, "middle_retains")


def main() -> None:
    request = json.loads(sys.argv[1])
    cv2.setNumThreads(1)
    pools = threadpool_info()
    if (resource.getrlimit(resource.RLIMIT_AS) != (AS_BYTES, AS_BYTES) or cv2.getNumThreads() != 1
            or not pools or any(pool["num_threads"] != 1 for pool in pools)):
        raise RuntimeError("worker resource contract drift")
    public = Path("/input")
    with (public / "tasks.csv").open(newline="", encoding="utf-8") as handle:
        tasks = list(csv.reader(handle))
    if len(tasks) != 2 or tasks[0] != ["opaque_id"] or len(tasks[1]) != 1:
        raise RuntimeError("invalid task roster")
    opaque, = tasks[1]
    if len(opaque) != 16 or any(c not in "0123456789abcdef" for c in opaque):
        raise RuntimeError("invalid opaque ID")
    scene = public / "solver_input" / f"{opaque}.jsonl"
    meta = scene.with_name("_meta.json")
    if set(public.rglob("*")) != {scene, meta, scene.parent, public / "tasks.csv"} or any(
            Path(p).exists() for p in ("/private", "/home", "/app/scripts")):
        raise RuntimeError("worker mount whitelist drift")
    try:
        (public / "write_probe").touch()
    except OSError as exc:
        if exc.errno != errno.EROFS:
            raise
    else:
        raise RuntimeError("worker input is writable")
    read_public_meta(meta)
    batch = read_scene(scene, scene_id=opaque)
    started = time.monotonic()
    if started >= request["deadline"]:
        raise TimeoutError("midpoint stage deadline reached before scoring")
    result = scores(batch, request["candidates"])
    if time.monotonic() >= request["deadline"]:
        raise TimeoutError("midpoint scoring deadline exceeded")
    payload = {"worker_state": "returned", "scene_id": opaque, "input_sha256": batch.input_hash,
               "N": batch.n_a, "K": batch.k, "core_reasons": batch.core_reasons(),
               "isolation": {"public_read_only": True, "private_not_mounted": True},
               "resources": {"as_bytes": AS_BYTES, "numeric_threads": 1,
                             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
               "algorithm_elapsed_s": time.monotonic() - started,
               "endpoint_lock_sha256": request["endpoint_lock_sha256"], "scores": result}
    print(json.dumps(payload, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
