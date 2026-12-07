#!/usr/bin/env python3
"""Post-hoc, non-scoring diagnosis of the completion-dev regression."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dualstar_assoc"
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
from dualstar.geometry.essential import essential_from_pose, tangent_basis
from dualstar.geometry.objective import (
    PairedObservations,
    evaluate_objective,
    observations_for_mapping,
)
from dualstar.geometry.refinement import check_positive_depth, refine_pose
from dualstar.io.v3_reader import read_scene


DEV = ROOT / "runs/20261125_v3_rebuild_v1_completion_dev_v1"
RUN = ROOT / "runs/20261125_v3_rebuild_v1_competition_diag_v2"
PYTHON = Path("/home/ps/anaconda3/envs/shuangxing/bin/python")
CASES = {2: "d6acb108f7669272", 3: "b78b255fa9f63a19"}
MAPPINGS = {
    "ground_truth_mapping": (2, 3, 1, 4, 0),
    "completion_winner_mapping": (2, 3, 1, 0, 4),
}
ARMS = ("g0", "wide64", "completion")
MAX_NFEV = 160
V_FLOOR = 1e-24
ROTATION_STEPS_RAD = (0.05, 0.20)
TRANSLATION_STEPS_RAD = (0.05, 0.20)
RANDOM_STARTS = 8
POSE_CLUSTER_TOL_RAD = 1e-3
J_TIE_TOL = 1e-8


def canonical(value) -> bytes:
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(f"unsupported JSON value: {type(item).__name__}")

    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"), default=convert) + "\n").encode()


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def load(path: Path):
    return json.loads(path.read_bytes())


def store_immutable(path: Path, value) -> None:
    raw = canonical(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise RuntimeError(f"immutable diagnostic receipt drift: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def source_receipt() -> dict:
    paths = [
        Path(__file__).resolve(),
        ROOT / "dualstar_assoc/dualstar/geometry/refinement.py",
        ROOT / "dualstar_assoc/dualstar/geometry/objective.py",
        ROOT / "dualstar_assoc/dualstar/geometry/essential.py",
        ROOT / "dualstar_assoc/dualstar/io/v3_reader.py",
        DEV / "registration.json",
        DEV / "prediction_lock.json",
        DEV / "summary.json",
        DEV / "scores/cdev_clustered_00/k2.json",
        DEV / "scores/cdev_clustered_00/k3.json",
    ]
    for k, opaque in CASES.items():
        paths.append(DEV / f"dataset/cdev_clustered_00/k{k}/public/solver_input/{opaque}.jsonl")
        paths.append(DEV / f"dataset/cdev_clustered_00/k{k}/private/truth.json")
        paths.extend(DEV / f"anonymous/{opaque}/{arm}.json" for arm in ARMS)
    return {
        "files": {str(path.relative_to(ROOT)): sha_file(path) for path in paths},
        "distributions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "opencv-python-headless")
        },
    }


def validate_locked_inputs() -> tuple[dict, dict[int, object], dict[int, dict]]:
    registration = load(DEV / "registration.json")
    manifest = load(DEV / "dataset/manifest.json")
    generation_lock = load(DEV / "generation_lock.json")
    prediction_lock = load(DEV / "prediction_lock.json")
    summary = load(DEV / "summary.json")
    registration_hash = sha_file(DEV / "registration.json")
    if (manifest["registration_sha256"] != registration_hash
            or generation_lock["registration_sha256"] != registration_hash
            or generation_lock["manifest_sha256"] != sha_file(DEV / "dataset/manifest.json")
            or prediction_lock["registration_sha256"] != registration_hash
            or summary["registration_sha256"] != registration_hash
            or summary["prediction_lock_sha256"] != sha_file(DEV / "prediction_lock.json")):
        raise RuntimeError("the locked development chain does not verify")
    case_rows = {
        (case["K"], case["opaque_id"]): case
        for case in manifest["cases"]
        if case["parent_id"] == "cdev_clustered_00" and case["K"] in CASES
    }
    batches = {}
    truth_rows = {}
    for k, opaque in CASES.items():
        case = case_rows.get((k, opaque))
        if case is None:
            raise RuntimeError(f"missing registered K={k} case")
        scene = DEV / f"dataset/cdev_clustered_00/k{k}/public/solver_input/{opaque}.jsonl"
        truth_path = DEV / f"dataset/cdev_clustered_00/k{k}/private/truth.json"
        if sha_file(scene) != case["input_sha256"] or sha_file(truth_path) != case["truth_sha256"]:
            raise RuntimeError(f"input/truth hash mismatch for K={k}")
        truth = load(truth_path)
        if tuple(truth["true_mapping_columns"]) != MAPPINGS["ground_truth_mapping"]:
            raise RuntimeError(f"unexpected registered mapping in K={k} truth receipt")
        batch = read_scene(scene, scene_id=opaque)
        if batch.input_hash != case["input_sha256"] or batch.core_reasons(n_supported=(5,), k_supported=(2, 3)):
            raise RuntimeError(f"invalid public input for K={k}")
        for arm in ARMS:
            lock_path = DEV / f"anonymous/{opaque}/{arm}.json"
            lock_key = f"{opaque}/{arm}"
            if prediction_lock["locks"].get(lock_key) != sha_file(lock_path):
                raise RuntimeError(f"prediction lock mismatch: {lock_key}")
            lock = load(lock_path)
            if (lock["scene_id"], lock["role"], lock["output_sha256"]) != (
                    opaque, arm, sha_bytes(canonical(lock["payload"]))):
                raise RuntimeError(f"invalid anonymous output lock: {lock_key}")
        batches[k] = batch
        truth_rows[k] = truth

    for epoch_k2, epoch_k3 in ((0, 0), (1, 2)):
        for field in ("bearing_a", "bearing_b", "sigma_a_rad", "sigma_b_rad"):
            if not np.array_equal(getattr(batches[2], field)[epoch_k2], getattr(batches[3], field)[epoch_k3]):
                raise RuntimeError("K=2/K=3 shared endpoint observations differ")
    return prediction_lock, batches, truth_rows


def registration() -> dict:
    lock, _, _ = validate_locked_inputs()
    return {
        "schema_version": "v3-rebuild-v1-competition-diagnostic-v1",
        "run_id": RUN.name,
        "created_at": "2026-11-25",
        "scope": "post-hoc mechanism diagnosis only; does not score or alter a development arm",
        "parent_id": "cdev_clustered_00",
        "cases": {str(k): CASES[k] for k in CASES},
        "mappings": {name: list(mapping) for name, mapping in MAPPINGS.items()},
        "mapping_semantics": "numeric B-column mapping under the locked sorted tracklet order",
        "fit": {
            "objective": "objective_v1",
            "max_nfev": MAX_NFEV,
            "v_floor": V_FLOOR,
            "multistart": "same public-output-derived start poses for both mappings within each K; fixed local perturbation grid plus seeded global poses",
            "rotation_steps_rad": list(ROTATION_STEPS_RAD),
            "translation_steps_rad": list(TRANSLATION_STEPS_RAD),
            "random_global_starts": RANDOM_STARTS,
            "pose_cluster_tolerance_rad": POSE_CLUSTER_TOL_RAD,
            "tie_tolerance_J": J_TIE_TOL,
        },
        "locked_prediction_lock_sha256": sha_file(DEV / "prediction_lock.json"),
        "locked_score_sha256": {
            str(k): sha_file(DEV / f"scores/cdev_clustered_00/k{k}.json") for k in CASES
        },
        "locked_inputs": lock["locks"],
        "sources": source_receipt(),
        "interpretation_limits": [
            "Multi-start local optimization is not a global optimum proof.",
            "This uses one physical parent and cannot estimate a population error rate.",
            "The diagnostic is post-hoc and cannot pass the stopped completion gate.",
            "All method outputs remain candidate_only.",
        ],
    }


def unique_poses(rows: list[dict]) -> list[dict]:
    unique = {}
    for row in rows:
        pose = row["pose"]
        key = tuple(np.round(np.asarray(pose["R"]).ravel(), 10)) + tuple(np.round(pose["t"], 10))
        unique.setdefault(key, {"R": pose["R"], "t": pose["t"], "source": row["source"]})
    return list(unique.values())


def pose_starts(k: int, batch, prediction_lock: dict) -> list[dict]:
    opaque = CASES[k]
    rows = []
    for arm in ARMS:
        payload = load(DEV / f"anonymous/{opaque}/{arm}.json")["payload"]
        if payload["worker_state"] != "returned":
            continue
        solver = payload["solver"]
        candidates = solver.get("diagnostics", {}).get("top_candidates", solver.get("top_candidates", []))
        for candidate in candidates:
            mapping = tuple(candidate.get("mapping_columns", ()))
            if mapping in MAPPINGS.values() and candidate.get("pose"):
                rows.append({"pose": candidate["pose"], "source": f"locked:{arm}:{list(mapping)}"})
    bases = unique_poses(rows)
    if len(bases) < 2:
        raise RuntimeError(f"locked predictions do not expose both diagnostic mappings for K={k}")

    starts = list(bases)
    axes = np.eye(3)
    for index, base in enumerate(bases):
        rotation0 = np.asarray(base["R"], dtype=float)
        translation0 = np.asarray(base["t"], dtype=float)
        tangent = tangent_basis(translation0)
        for angle in ROTATION_STEPS_RAD:
            for axis_index, axis in enumerate(axes):
                for sign in (-1.0, 1.0):
                    rotation = Rotation.from_rotvec(sign * angle * axis).as_matrix() @ rotation0
                    starts.append({"R": rotation.tolist(), "t": translation0.tolist(),
                                   "source": f"perturb:base{index}:rot{axis_index}:{sign:+.0f}:{angle:g}"})
        for angle in TRANSLATION_STEPS_RAD:
            for axis_index in range(2):
                for sign in (-1.0, 1.0):
                    shifted = translation0 + tangent[:, axis_index] * sign * angle
                    shifted /= np.linalg.norm(shifted)
                    starts.append({"R": rotation0.tolist(), "t": shifted.tolist(),
                                   "source": f"perturb:base{index}:trans{axis_index}:{sign:+.0f}:{angle:g}"})

    rng = np.random.default_rng(20261125 + k)
    for index in range(RANDOM_STARTS):
        rotation = Rotation.random(random_state=rng).as_matrix()
        translation = rng.normal(size=3)
        translation /= np.linalg.norm(translation)
        starts.append({"R": rotation.tolist(), "t": translation.tolist(), "source": f"global:{index}"})

    unique = {}
    for start in starts:
        rotation = np.asarray(start["R"], dtype=float)
        translation = np.asarray(start["t"], dtype=float)
        key = tuple(np.round(rotation.ravel(), 11)) + tuple(np.round(translation, 11))
        unique.setdefault(key, start)
    return list(unique.values())


def epoch_observations(batch, mapping: tuple[int, ...], epoch: int) -> PairedObservations:
    all_obs = observations_for_mapping(batch, mapping)
    start = epoch * batch.n_a
    stop = start + batch.n_a
    return PairedObservations(
        all_obs.bearing_a[start:stop], all_obs.bearing_b[start:stop],
        all_obs.sigma_a_rad[start:stop], all_obs.sigma_b_rad[start:stop],
        all_obs.tangent_a[start:stop], all_obs.tangent_b[start:stop], mapping,
    )


def replay(pose: dict, batch, mapping: tuple[int, ...]) -> dict:
    rotation = np.asarray(pose["R"], dtype=float)
    translation = np.asarray(pose["t"], dtype=float)
    objective = evaluate_objective(
        essential_from_pose(rotation, translation), observations_for_mapping(batch, mapping), v_floor=V_FLOOR,
    )
    feasible, _, _, depth = check_positive_depth(rotation, translation, observations_for_mapping(batch, mapping))
    epochs = []
    for epoch in range(batch.k):
        obs = epoch_observations(batch, mapping, epoch)
        value = evaluate_objective(essential_from_pose(rotation, translation), obs, v_floor=V_FLOOR)
        ep_feasible, _, _, ep_depth = check_positive_depth(rotation, translation, obs)
        epochs.append({"epoch": epoch, "J": value.J, "positive_depth": ep_feasible,
                       "min_depth": ep_depth["depth_min"], "parallax_sine_min": ep_depth["parallax_sine_min"]})
    return {"J": objective.J, "positive_depth": feasible, "min_depth": depth["depth_min"],
            "depth_condition_max": depth["depth_condition_max"], "epochs": epochs}


def pose_distance(left: dict, right: dict) -> tuple[float, float]:
    r_left, r_right = np.asarray(left["R"]), np.asarray(right["R"])
    relative = r_left @ r_right.T
    angle_r = math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))
    t_left = np.asarray(left["t"]); t_left /= np.linalg.norm(t_left)
    t_right = np.asarray(right["t"]); t_right /= np.linalg.norm(t_right)
    angle_t = math.acos(float(np.clip(t_left @ t_right, -1.0, 1.0)))
    return angle_r, angle_t


def summarize_minima(fits: list[dict]) -> dict:
    feasible = [fit for fit in fits if fit["positive_depth"] and fit["J"] is not None]
    feasible.sort(key=lambda fit: (fit["J"], not fit["solver_success"], fit["nfev"], fit["start"]))
    clusters = []
    for fit in feasible:
        matching = None
        for cluster in clusters:
            rotation_gap, translation_gap = pose_distance(fit["pose"], cluster["representative"]["pose"])
            if max(rotation_gap, translation_gap) <= POSE_CLUSTER_TOL_RAD:
                matching = cluster
                break
        if matching is None:
            clusters.append({"representative": fit, "count": 1, "successful_count": int(fit["solver_success"])})
        else:
            matching["count"] += 1
            matching["successful_count"] += int(fit["solver_success"])
            if (fit["J"], not fit["solver_success"]) < (
                    matching["representative"]["J"], not matching["representative"]["solver_success"]):
                matching["representative"] = fit
    best = feasible[0] if feasible else None
    return {
        "starts": len(fits),
        "feasible_fits": len(feasible),
        "successful_feasible_fits": sum(fit["solver_success"] for fit in feasible),
        "distinct_pose_basins": len(clusters),
        "best_feasible": best,
        "best_successful_feasible": next((fit for fit in feasible if fit["solver_success"]), None),
        "low_cost_basins": [cluster["representative"] | {
            "start_count": cluster["count"], "successful_start_count": cluster["successful_count"]
        } for cluster in clusters[:8]],
    }


def run_case(k: int, batch, prediction_lock: dict) -> dict:
    starts = pose_starts(k, batch, prediction_lock)
    results = {}
    for label, mapping in MAPPINGS.items():
        obs = observations_for_mapping(batch, mapping)
        attempts = []
        for index, start in enumerate(starts):
            candidate = refine_pose(
                obs, np.asarray(start["R"], dtype=float), np.asarray(start["t"], dtype=float),
                v_floor=V_FLOOR, max_nfev=MAX_NFEV, source=start["source"],
            )
            objective = candidate.objective
            attempts.append({
                "start": index,
                "start_source": start["source"],
                "J": objective.J if objective is not None and np.isfinite(objective.J) else None,
                "positive_depth": candidate.feasible,
                "solver_success": bool(candidate.success),
                "solver_message": candidate.message,
                "nfev": candidate.nfev,
                "residual_calls": candidate.diagnostics.get("residual_calls"),
                "jacobian_condition": candidate.diagnostics.get("jacobian_condition"),
                "depth_condition_max": candidate.diagnostics.get("depth_condition_max"),
                "min_depth": candidate.diagnostics.get("depth_min"),
                "parallax_sine_min": candidate.diagnostics.get("parallax_sine_min"),
                "pose": {"R": candidate.rotation.tolist(), "t": candidate.translation.tolist()},
            })
        results[label] = {"mapping_columns": list(mapping), **summarize_minima(attempts), "fit_attempts": attempts}

    locked = {}
    for arm in ARMS:
        solver = load(DEV / f"anonymous/{CASES[k]}/{arm}.json")["payload"]["solver"]
        top = solver.get("diagnostics", {}).get("top_candidates", solver.get("top_candidates", []))
        locked[arm] = {}
        for candidate in top:
            mapping = tuple(candidate.get("mapping_columns", ()))
            if mapping in MAPPINGS.values() and candidate.get("pose"):
                locked[arm][str(mapping)] = {
                    "J": candidate["J"],
                    "positive_depth": candidate["feasible"],
                    "pose": candidate["pose"],
                    "replay": replay(candidate["pose"], batch, mapping),
                }

    result = {
        "K": k,
        "opaque_id": CASES[k],
        "parent_id": "cdev_clustered_00",
        "input_sha256": batch.input_hash,
        "fit_budget": {"max_nfev": MAX_NFEV, "v_floor": V_FLOOR, "objective": "objective_v1"},
        "start_count_per_mapping": len(starts),
        "mapping_diagnostics": results,
        "locked_candidates": locked,
        "winning_margin_J": (
            results["completion_winner_mapping"]["best_feasible"]["J"]
            - results["ground_truth_mapping"]["best_feasible"]["J"]
            if all(results[name]["best_feasible"] is not None for name in MAPPINGS) else None
        ),
        "same_start_set_for_both_mappings": True,
        "performance_score_changed": False,
    }
    return result


def k2_cross_k3_replay(batches: dict[int, object], prediction_lock: dict) -> dict:
    result = {}
    wide = load(DEV / f"anonymous/{CASES[2]}/wide64.json")["payload"]["solver"]
    candidates = wide["diagnostics"]["top_candidates"]
    for label, mapping in MAPPINGS.items():
        candidate = next(row for row in candidates if tuple(row["mapping_columns"]) == mapping)
        result[label] = {
            "K2_pose_mapping_columns": list(mapping),
            "K2_locked_J": candidate["J"],
            "K2_pose_replayed_on_K3": replay(candidate["pose"], batches[3], mapping),
        }
    return {
        "endpoint_observations_exactly_equal": True,
        "source_arm": "locked wide64 top-candidate poses",
        "mappings": result,
        "interpretation": "fixed-pose cross-K replay only; not a refitted K=3 comparison",
    }


def verify_only() -> dict:
    expected = load(RUN / "registration.json")
    if expected != registration():
        raise RuntimeError("diagnostic registration or source chain changed")
    for k in CASES:
        path = RUN / "results" / f"K{k}.json"
        if not path.is_file():
            raise RuntimeError(f"missing K={k} diagnostic receipt")
        receipt = load(path)
        if receipt["input_sha256"] != expected["sources"]["files"][
                f"runs/20261125_v3_rebuild_v1_completion_dev_v1/dataset/cdev_clustered_00/k{k}/public/solver_input/{CASES[k]}.jsonl"]:
            raise RuntimeError(f"K={k} input drift in diagnostic receipt")
    summary = load(RUN / "summary.json")
    if (summary["registration_sha256"] != sha_file(RUN / "registration.json")
            or summary["status"] != "PASS_COMPETITION_DIAGNOSTIC"):
        raise RuntimeError("diagnostic summary receipt failed verification")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"use the registered environment: {PYTHON}")
    if args.verify_only:
        summary = verify_only()
        print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, ensure_ascii=False, indent=2))
        return 0

    lock, batches, truths = validate_locked_inputs()
    reg = registration()
    reg_path = RUN / "registration.json"
    store_immutable(reg_path, reg)
    reg_hash = sha_file(reg_path)
    result_root = RUN / "results"
    result_root.mkdir(parents=True, exist_ok=True)
    cases = {}
    for k in CASES:
        path = result_root / f"K{k}.json"
        if path.is_file():
            row = load(path)
            if row.get("registration_sha256") != reg_hash:
                raise RuntimeError(f"existing K={k} result belongs to a different registration")
        else:
            row = run_case(k, batches[k], lock)
            row["registration_sha256"] = reg_hash
            row["truth_mapping_columns_posthoc"] = list(truths[k]["true_mapping_columns"])
            store_immutable(path, row)
        cases[str(k)] = row
        print(json.dumps({
            "K": k,
            "starts_per_mapping": row["start_count_per_mapping"],
            "truth_best_J": row["mapping_diagnostics"]["ground_truth_mapping"]["best_feasible"]["J"],
            "competitor_best_J": row["mapping_diagnostics"]["completion_winner_mapping"]["best_feasible"]["J"],
            "winning_margin_J": row["winning_margin_J"],
        }, ensure_ascii=False), flush=True)

    summary = {
        "schema_version": "v3-rebuild-v1-competition-diagnostic-summary-v1",
        "status": "PASS_COMPETITION_DIAGNOSTIC",
        "registration_sha256": reg_hash,
        "cross_k_replay": k2_cross_k3_replay(batches, lock),
        "cases": cases,
        "does_not_change_development_scores": True,
        "does_not_claim_global_optimum_or_identity_confirmation": True,
    }
    store_immutable(RUN / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
