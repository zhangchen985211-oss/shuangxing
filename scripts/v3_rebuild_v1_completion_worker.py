"""Isolated single-case worker: only public input, method and resource args."""

from __future__ import annotations

import csv
import errno
import json
from pathlib import Path
import resource
import sys
import time

import cv2
from threadpoolctl import threadpool_info

from dualstar.baselines.g0 import solve_g0
from dualstar.io.v3_reader import read_public_meta, read_scene
from v3_rebuild_v1_completion import propose, solve_completion


def main() -> None:
    request = json.loads(sys.argv[1])
    cv2.setNumThreads(1)
    pools = threadpool_info()
    limit_as = resource.getrlimit(resource.RLIMIT_AS)
    if (limit_as != (2**31, 2**31) or cv2.getNumThreads() != 1
            or not pools or any(pool["num_threads"] != 1 for pool in pools)):
        raise RuntimeError("resource limit changed")
    public = Path("/input")
    tasks = list(csv.reader((public / "tasks.csv").read_text(encoding="utf-8").splitlines()))
    if len(tasks) != 2 or tasks[0] != ["opaque_id"] or len(tasks[1]) != 1:
        raise ValueError("invalid task list")
    opaque, = tasks[1]
    if len(opaque) != 16 or any(c not in "0123456789abcdef" for c in opaque):
        raise ValueError("invalid opaque id")
    scene = public / f"solver_input/{opaque}.jsonl"
    expected = {public / "tasks.csv", scene.with_name("_meta.json"), scene, scene.parent}
    if set(public.rglob("*")) != expected or any(Path(path).exists() for path in
                                                 ("/input/private", "/private", "/home", "/app/scripts")):
        raise RuntimeError("public file whitelist or isolation changed")
    try:
        (public / "write_probe").touch()
    except OSError as exc:
        if exc.errno != errno.EROFS:
            raise
    else:
        raise RuntimeError("public mount is writable")
    read_public_meta(scene.with_name("_meta.json"))
    batch = read_scene(scene, scene_id=opaque)
    batch.require_core(n_supported=(5,), k_supported=(2, 3))
    started = time.monotonic()
    mode = request["mode"]
    if mode == "probe":
        result = propose(batch, base_mappings={tuple(row) for row in request["excluded"]},
                         seed=request["seed"], v_floor=request["v_floor"],
                         deadline=min(request["deadline"], started + request["seconds"]))
    elif mode == "completion":
        result = solve_completion(batch, params=request["params"], deadline=request["deadline"])
    elif mode == "g0":
        result = solve_g0(batch, deadline=request["deadline"], **request["params"])
    else:
        raise ValueError("unknown worker mode")
    print(json.dumps({"worker_state": "returned", "scene_id": opaque, "input_sha256": batch.input_hash,
                      "N": batch.n_a, "K": batch.k, "core_reasons": batch.core_reasons(),
                      "isolation": {"public_read_only": True, "private_not_mounted": True},
                      "resources": {"as_bytes": limit_as[0], "numeric_threads": 1,
                                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                      "algorithm_elapsed_s": time.monotonic() - started, "solver": result},
                     allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
