#!/usr/bin/env python3
"""Isolated workers for the endpoint/middle stability mechanism control."""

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

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
from dualstar.geometry.refinement import check_positive_depth, pose_seeds, refine_pose
from dualstar.io.v3_reader import read_public_meta, read_scene

N = 5
AS_BYTES = 2**31
V_FLOOR = 1e-24
FIT = {"v_floor": V_FLOOR, "max_nfev": 100, "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10}
GLOBAL_SEED = 20261126101
SEED_FAMILY = "pose-middle-stability-v1"
SEED_ANCHOR = "pose-middle-stability-v1-shared-clean-anchor"
FIVE_POINT_SUBSETS = 12
STARTS_PER_CANDIDATE = 4


def unpack_pose(pose: dict) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.asarray(pose["R"], dtype=float)
    translation = np.asarray(pose["t"], dtype=float)
    if (rotation.shape != (3, 3) or translation.shape != (3,)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-9)
            or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-9, rel_tol=0)
            or not math.isclose(float(np.linalg.norm(translation)), 1.0, abs_tol=1e-9, rel_tol=0)):
        raise ValueError("Invalid frozen pose")
    return rotation, translation


def pack_pose(rotation: np.ndarray, translation: np.ndarray) -> dict:
    return {"R": rotation.tolist(), "t": translation.tolist()}


def inspect(observations, pose: dict) -> dict:
    rotation, translation = unpack_pose(pose)
    objective = evaluate_objective(essential_from_pose(rotation, translation), observations, v_floor=V_FLOOR)
    positive, _, _, depths = check_positive_depth(rotation, translation, observations)
    return {
        "J": objective.J,
        "positive_depth": positive,
        "depth_min": depths["depth_min"],
        "parallax_sine_min": depths["parallax_sine_min"],
        "depth_condition_max": depths["depth_condition_max"],
        "whitened": objective.whitened.tolist(),
    }


def ranked_fit_rows(attempts: list[dict]) -> dict | None:
    feasible = [row for row in attempts if row["complete"] and row["positive_depth"]]
    if not feasible:
        return None
    best = min(feasible, key=lambda row: (row["J"], row["start"]))
    return {key: best[key] for key in ("start", "J", "positive_depth", "pose")}


def paired_endpoints(batch, mappings):
    batch.require_core(n_supported=(N,), k_supported=(2,))
    if len(mappings) != 2 or len({tuple(mapping) for mapping in mappings}) != 2:
        raise ValueError("Expected two distinct candidate permutations")
    return [observations_for_mapping(batch, mapping) for mapping in mappings]


def make_starts(batch, mappings: list[list[int]], deadline: float) -> list[dict]:
    """Run only on repeat 0. Return a single shared list for both candidates."""
    result = []
    for observations in paired_endpoints(batch, mappings):
        seeds, provenance = pose_seeds(
            observations, input_hash=SEED_ANCHOR, global_seed=GLOBAL_SEED, seed_family=SEED_FAMILY,
            five_point_subsets=FIVE_POINT_SUBSETS, deadline=deadline,
        )
        if provenance["timed_out"] or len(seeds) < STARTS_PER_CANDIDATE:
            raise RuntimeError("Clean-endpoint start generation incomplete")
        ranked = []
        for index, (r, t, source) in enumerate(seeds):
            if time.monotonic() >= deadline:
                raise TimeoutError("Clean-endpoint start generation exceeded deadline")
            pose = pack_pose(r, t)
            row = inspect(observations, pose)
            ranked.append((not row["positive_depth"], row["J"], index, pose, source))
        result.extend({"pose": pose, "source": str(source), "seed_index": index}
                      for _, _, index, pose, source in sorted(ranked)[:STARTS_PER_CANDIDATE])
    return result


def fit_pair(batch, mappings: list[list[int]], starts: list[dict], deadline: float) -> list[dict]:
    rows = []
    seeds = [unpack_pose(row["pose"]) for row in starts]
    if len(seeds) != 2*STARTS_PER_CANDIDATE:
        raise ValueError("Invalid shared-start roster")
    for observations in paired_endpoints(batch, mappings):
        attempts = []
        for index, (rotation, translation) in enumerate(seeds):
            if time.monotonic() >= deadline:
                break
            fit = refine_pose(observations, rotation, translation, source=f"fixed-{index}", deadline=deadline, **FIT)
            objective = fit.objective.J if fit.objective is not None and math.isfinite(fit.objective.J) else None
            calls = int(fit.diagnostics["residual_calls"])
            complete = bool(
                objective is not None
                and calls > 0
                and not fit.diagnostics["stopped_by_deadline"]
                and (
                    fit.success
                    or (
                        fit.nfev == FIT["max_nfev"]
                        and "maximum number of function evaluations" in fit.message.lower()
                    )
                )
            )
            attempts.append({
                "start": index,
                "complete": complete,
                "J": objective,
                "positive_depth": bool(fit.feasible),
                "pose": pack_pose(fit.rotation, fit.translation),
                "nfev": int(fit.nfev),
                "residual_calls": calls,
                "success": bool(fit.success),
                "message": fit.message,
                "depth_min": fit.diagnostics["depth_min"],
                "parallax_sine_min": fit.diagnostics["parallax_sine_min"],
                "depth_condition_max": fit.diagnostics["depth_condition_max"],
            })
        rows.append({
            "mapping_columns": list(observations.mapping), "attempts": attempts,
            "complete": len(attempts) == len(seeds) and all(row["complete"] for row in attempts),
            "best": ranked_fit_rows(attempts),
        })
    return rows


def middle_observations(batch, mapping: list[int]):
    observations = observations_for_mapping(batch, mapping)
    fields = ("bearing_a", "bearing_b", "sigma_a_rad", "sigma_b_rad", "tangent_a", "tangent_b")
    return replace(observations, **{field: getattr(observations, field)[N:2 * N] for field in fields})


def score_middle(batch, mappings: list[list[int]], poses: list[dict]) -> dict:
    batch.require_core(n_supported=(N,), k_supported=(3,))
    if len(mappings) != 2 or len(poses) != 2:
        raise ValueError("Expected two candidate mappings and two frozen poses")
    cross = []
    for pose in poses:
        cross.append([inspect(middle_observations(batch, mapping), pose) for mapping in mappings])
    return {"cross": cross, "diagonal": [cross[index][index] for index in range(2)]}


def validate_mount(public: Path) -> tuple[str, Path]:
    tasks_path = public / "tasks.csv"
    with tasks_path.open(newline="", encoding="utf-8") as handle:
        tasks = list(csv.reader(handle))
    if len(tasks) != 2 or tasks[0] != ["opaque_id"] or len(tasks[1]) != 1:
        raise RuntimeError("invalid task roster")
    opaque = tasks[1][0]
    if len(opaque) != 16 or any(char not in "0123456789abcdef" for char in opaque):
        raise RuntimeError("invalid opaque ID")
    scene = public / "solver_input" / f"{opaque}.jsonl"
    meta = scene.with_name("_meta.json")
    expected = {tasks_path, scene, meta, scene.parent}
    if set(public.rglob("*")) != expected or any(Path(path).exists() for path in ("/private", "/home", "/app/scripts")):
        raise RuntimeError("public mount whitelist drift")
    try:
        (public / "write_probe").touch()
    except OSError as exc:
        if exc.errno != errno.EROFS:
            raise
    else:
        raise RuntimeError("public input is writable")
    read_public_meta(meta)
    return opaque, scene


def main() -> None:
    request = json.loads(sys.argv[1])
    cv2.setNumThreads(1)
    pools = threadpool_info()
    if resource.getrlimit(resource.RLIMIT_AS) != (AS_BYTES, AS_BYTES) or cv2.getNumThreads() != 1:
        raise RuntimeError("worker resource contract drift")
    if not pools or any(pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError("numeric thread contract drift")

    opaque, scene = validate_mount(Path("/input"))
    batch = read_scene(scene, scene_id=opaque)
    role = request.get("role")
    keys = {
        "start": {"mappings", "deadline"},
        "fit": {"mappings", "starts", "deadline"},
        "score": {"mappings", "poses", "deadline"},
    }
    if role not in keys or set(request) != {"role"} | keys[role]:
        raise RuntimeError("unexpected worker request fields")
    started = time.monotonic()
    deadline = float(request["deadline"])
    if started >= deadline:
        raise TimeoutError("Time budget exceeded before evaluation")
    if role == "start":
        result = {"starts": make_starts(batch, request["mappings"], deadline)}
    elif role == "fit":
        result = {"fits": fit_pair(batch, request["mappings"], request["starts"], deadline)}
    else:
        result = score_middle(batch, request["mappings"], request["poses"])
    if time.monotonic() >= deadline:
        raise TimeoutError("Time budget exceeded during evaluation")
    payload = {
        "worker_state": "returned",
        "role": role,
        "scene_id": opaque,
        "input_sha256": batch.input_hash,
        "N": batch.n_a,
        "K": batch.k,
        "core_reasons": batch.core_reasons(),
        "confirmation_policy": "candidate_only",
        "isolation": {"public_read_only": True, "private_not_mounted": True},
        "resources": {"as_bytes": AS_BYTES, "numeric_threads": 1,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        "algorithm_elapsed_s": time.monotonic() - started,
        "result": result,
    }
    print(json.dumps(payload, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
