"""Isolated worker; neither the roster, the role nor the other K is mounted."""

from __future__ import annotations

import csv
import errno
import json
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.io.v3_reader import read_public_meta, read_scene
from v3_rebuild_v1_completion import solve_completion
from v3_rebuild_v1_selective import fit_competition


def peak_rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def json_safe(value):
    """Convert NumPy scalars and containers to the worker JSON contract."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def send(message: dict) -> None:
    print(json.dumps(json_safe(message), allow_nan=False, sort_keys=True, separators=(",", ":")), flush=True)


def main() -> None:
    request = json.loads(sys.argv[1])
    params, deadline = request["params"], request["deadline"]
    cv2.setNumThreads(1)
    pools = threadpool_info()
    limit = resource.getrlimit(resource.RLIMIT_AS)
    if limit != (2**31, 2**31) or cv2.getNumThreads() != 1 or not pools or any(
            pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError("worker resource contract drift")
    public = Path("/input")
    tasks = list(csv.reader((public / "tasks.csv").read_text(encoding="utf-8").splitlines()))
    if len(tasks) != 2 or tasks[0] != ["opaque_id"] or len(tasks[1]) != 1:
        raise RuntimeError("invalid task list")
    opaque, = tasks[1]
    if len(opaque) != 16 or any(c not in "0123456789abcdef" for c in opaque):
        raise RuntimeError("invalid task ID")
    scene = public / f"solver_input/{opaque}.jsonl"
    meta = scene.with_name("_meta.json")
    if set(public.rglob("*")) != {public / "tasks.csv", scene, meta, scene.parent} or any(
            Path(p).exists() for p in ("/input/private", "/private", "/home", "/app/scripts")):
        raise RuntimeError("public mount whitelist changed")
    try:
        (public / "write_probe").touch()
    except OSError as exc:
        if exc.errno != errno.EROFS:
            raise
    else:
        raise RuntimeError("public mount is writable")
    read_public_meta(meta)
    batch = read_scene(scene, scene_id=opaque)
    batch.require_core(n_supported=(5,), k_supported=(2, 3))
    started = time.monotonic()
    solver = solve_completion(batch, params=params, deadline=deadline)
    send({"packet": "candidates", "scene_id": opaque, "input_sha256": batch.input_hash,
          "N": batch.n_a, "K": batch.k, "core_reasons": batch.core_reasons(),
          "isolation": {"public_read_only": True, "private_not_mounted": True},
          "resources": {"as_bytes": limit[0], "numeric_threads": 1, "peak_rss_kib": peak_rss()},
          "elapsed_s": time.monotonic() - started, "solver": solver})
    started = time.monotonic()
    evidence = fit_competition(batch, solver["top_candidates"], params, deadline)
    send({"packet": "competition", "scene_id": opaque, "input_sha256": batch.input_hash,
          "elapsed_s": time.monotonic() - started, "peak_rss_kib": peak_rss(), "evidence": evidence})


if __name__ == "__main__":
    main()
