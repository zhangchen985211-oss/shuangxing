"""Fixed-pose held-out evidence, and the isolated fit worker for its controls."""

from __future__ import annotations

import csv
from dataclasses import replace
import errno
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np

from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
from dualstar.geometry.refinement import check_positive_depth, pose_seeds, refine_pose
from dualstar.io.v3_reader import read_public_meta, read_scene

N = 5
AS_BYTES = 2**31
WALL_S = 30.
V_FLOOR = 1e-24
TIE_REL = 1e-8
MIN_GAP = 100.
FIT = {"v_floor": V_FLOOR, "max_nfev": 100, "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10}
SEEDS = {"global_seed": 20261125111, "seed_family": "heldout-endpoint-v1", "five_point_subsets": 12}


def unpack_pose(pose):
    r, t = (np.asarray(pose[key], dtype=float) for key in ("R", "t"))
    if (r.shape != (3, 3) or t.shape != (3,) or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-9)
            or not math.isclose(float(np.linalg.det(r)), 1., abs_tol=1e-9, rel_tol=0)
            or not math.isclose(float(np.linalg.norm(t)), 1., abs_tol=1e-9, rel_tol=0)):
        raise ValueError("Invalid locked pose")
    return r, t


def pack_pose(r, t):
    return {"R": r.tolist(), "t": t.tolist()}


def inspect(obs, pose):
    r, t = unpack_pose(pose)
    value = evaluate_objective(essential_from_pose(r, t), obs, v_floor=V_FLOOR)
    feasible, _, _, depth = check_positive_depth(r, t, obs)
    if not math.isfinite(value.J):
        raise ValueError("Nonfinite objective at locked pose")
    return {"J": value.J, "positive_depth": feasible, "depth_min": depth["depth_min"],
            "parallax_sine_min": depth["parallax_sine_min"], "whitened": value.whitened.tolist()}


def winner(scores: list[dict], *, min_gap: float = 0.) -> dict:
    """Require both frozen explanations to be evaluated; never pick a missing one."""
    if len(scores) != 2 or any(not row["positive_depth"] or not math.isfinite(row["J"]) for row in scores):
        return {"state": "unresolved", "index": None, "gap_J": None}
    left, right = (row["J"] for row in scores)
    gap = abs(left - right)
    if gap <= TIE_REL * max(1., abs(left), abs(right)) or gap < min_gap:
        return {"state": "keep_both", "index": None, "gap_J": gap}
    return {"state": "ranked_candidate", "index": int(right < left), "gap_J": gap}


def fixed_middle(batch, mappings, poses):
    """Two pose rows by two mapping columns. No optimizer, generator or truth input."""
    batch.require_core(n_supported=(N,), k_supported=(3,))
    if len(mappings) != 2 or len(poses) != 2:
        raise ValueError("Expected exactly two frozen explanations")
    obs = [observations_for_mapping(batch, mapping) for mapping in mappings]
    fields = ("bearing_a", "bearing_b", "sigma_a_rad", "sigma_b_rad", "tangent_a", "tangent_b")
    middle = [replace(paired, **{key: getattr(paired, key)[N:2*N] for key in fields}) for paired in obs]
    cross = [[inspect(paired, pose) for paired in middle] for pose in poses]
    fixed_full = [inspect(paired, pose) for paired, pose in zip(obs, poses, strict=True)]
    return {"cross_middle": cross, "decision": winner([cross[i][i] for i in range(2)], min_gap=MIN_GAP),
            "shared_pose_decisions": [winner(row, min_gap=MIN_GAP) for row in cross],
            "full_fixed": fixed_full, "full_fixed_decision": winner(fixed_full)}


def ranked_fit_rows(attempts):
    best = min((row for row in attempts if row["complete"] and row["positive_depth"]),
               key=lambda row: (row["J"], row["start"]), default=None)
    return (None if best is None else
            {key: best[key] for key in ("start", "J", "positive_depth", "pose")})


def fit_pair(batch, mappings, deadline, *, shared_starts=None):
    """Use only endpoint-derived starts, including in the joint-window control."""
    batch.require_core(n_supported=(N,), k_supported=(2,) if shared_starts is None else (3,))
    if len(mappings) != 2 or len({tuple(m) for m in mappings}) != 2:
        raise ValueError("Expected two distinct permutations")
    rows = []
    for mapping in mappings:
        obs = observations_for_mapping(batch, mapping)
        if shared_starts is None:
            seeds, provenance = pose_seeds(obs, input_hash=batch.input_hash, deadline=deadline, **SEEDS)
            seeds = [{"pose": pack_pose(r, t), "source": str(source)} for r, t, source in seeds]
        else:
            seeds = [{"pose": pose, "source": f"shared-endpoint-{index}"} for index, pose in enumerate(shared_starts)]
            provenance = {"shared_endpoint_poses": True}
        attempts = []
        for index, seed in enumerate(seeds):
            if time.monotonic() >= deadline:
                break
            fit = refine_pose(obs, *unpack_pose(seed["pose"]), source=seed["source"], deadline=deadline, **FIT)
            j = fit.objective.J if fit.objective is not None and math.isfinite(fit.objective.J) else None
            calls = int(fit.diagnostics["residual_calls"])
            complete = (j is not None and calls > 0 and not fit.diagnostics["stopped_by_deadline"]
                        and (fit.success or (fit.nfev == FIT["max_nfev"] and
                             "maximum number of function evaluations" in fit.message.lower())))
            attempts.append({"start": index, "complete": bool(complete), "J": j, "positive_depth": bool(fit.feasible),
                             "pose": pack_pose(fit.rotation, fit.translation), "nfev": int(fit.nfev),
                             "residual_calls": calls, "success": bool(fit.success), "message": fit.message})
        best = ranked_fit_rows(attempts)
        rows.append({"mapping_columns": list(mapping), "complete": bool(seeds) and len(attempts) == len(seeds)
                     and all(row["complete"] for row in attempts) and not provenance.get("timed_out", False),
                     "starts": seeds, "seed_provenance": provenance, "attempts": attempts, "best": best})
    return rows


def main():
    """No raw dataset, fixture definition, other epochs or truth in the endpoint mount."""
    import cv2
    from threadpoolctl import threadpool_info

    started = time.monotonic()
    request = json.loads(sys.argv[1])
    cv2.setNumThreads(1)
    pools = threadpool_info()
    if (resource.getrlimit(resource.RLIMIT_AS) != (AS_BYTES, AS_BYTES) or cv2.getNumThreads() != 1
            or not pools or any(pool["num_threads"] != 1 for pool in pools)):
        raise RuntimeError("Worker resource contract drift")
    public = Path("/input")
    with (public / "tasks.csv").open(newline="") as handle:
        tasks = list(csv.reader(handle))
    if len(tasks) != 2 or tasks[0] != ["opaque_id"] or len(tasks[1]) != 1:
        raise RuntimeError("Invalid worker roster")
    opaque, = tasks[1]
    if len(opaque) != 16 or any(c not in "0123456789abcdef" for c in opaque):
        raise RuntimeError("Invalid worker scene ID")
    scene = public / "solver_input" / f"{opaque}.jsonl"
    meta = scene.with_name("_meta.json")
    if set(public.rglob("*")) != {scene, meta, scene.parent, public / "tasks.csv"} or any(
            Path(p).exists() for p in ("/private", "/home", "/app/scripts")):
        raise RuntimeError("Worker mount whitelist drift")
    try:
        (public / "write_probe").touch()
    except OSError as exc:
        if exc.errno != errno.EROFS:
            raise
    else:
        raise RuntimeError("Worker input is writable")
    read_public_meta(meta)
    batch = read_scene(scene, scene_id=opaque)
    rows = fit_pair(batch, request["mappings"], time.monotonic() + float(request["budget_s"]),
                    shared_starts=request.get("shared_starts"))
    payload = {"scene_id": opaque, "input_sha256": batch.input_hash, "K": batch.k, "N": batch.n_a,
               "confirmation_policy": "candidate_only", "public_read_only": True, "private_not_mounted": True,
               "numeric_threads": 1, "as_bytes": AS_BYTES,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "elapsed_s": time.monotonic() - started, "fits": rows}
    print(json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
