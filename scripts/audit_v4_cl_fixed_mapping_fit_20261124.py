"""Paired local fitting of two frozen C mappings, for used-dev diagnosis only."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

from audit_v4_fresh_dev_arms_20261123 import target_mapping
from dualstar.baselines import g0_v4 as g0, g0_v4_rank as rank
from dualstar.geometry.essential import tangent_basis
from dualstar.io.v4_reader import _camera
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "runs/20261124_v4_fresh_dev_cl_arms_v1"
OUT = ROOT / "runs/20261124_v4_cl_fixed_mapping_fit_v1"
REG = ROOT / "reports/20261124_v4_fresh_dev_cl_arms_v1_registration.json"
DIAGNOSTICS = ROOT / "reports/20261124_v4_fresh_dev_cl_arms_v1_diagnostics.json"
EVALUATION = PARENT / "evaluation.json"
PREDICTIONS = PARENT / "predictions_frozen.json"
CELLS = ((6, 0.3), (6, 3.0), (8, 0.3), (8, 3.0))
DELTA = (0.01, 0.01, 0.01, 0.1, 0.1)
CASE_LIMIT_S = 30


def _inputs():
    lock = load(PARENT / "evaluation_lock.json")
    pred = load(PREDICTIONS)
    diag = load(DIAGNOSTICS)
    parent = load(REG)
    require(digest(EVALUATION) == lock["evaluation_sha256"] == diag["evaluation_sha256"]
            and digest(PREDICTIONS) == lock["prediction_lock_sha256"] == diag["prediction_lock_sha256"]
            and digest(REG) == lock["registration_sha256"] == pred["registration_sha256"]
            and digest(PARENT / "evaluation_lock.json") == diag["evaluation_lock_sha256"],
            "Parent C/L evidence bindings differ")
    scores = {row["opaque_id"]: row["score"] for row in load(EVALUATION)["rows"]["C"]}
    manifest_path = ROOT / parent["public_root"] / "anonymous_manifest.json"
    require(digest(manifest_path) == parent["public_manifest_sha256"], "Public input manifest changed")
    return parent, pred, diag["scenes"], scores, load(manifest_path)


def _case(sid, kind, parent, prediction_lock, scores, manifest):
    relative_camera = f"anonymous_stage/{sid}/algorithm_input/camera.json"
    camera_path = ROOT / parent["public_root"] / "payload" / relative_camera
    public_path = PARENT / "C" / sid / "payload/result.json"
    require(digest(public_path) == prediction_lock["scene_artifacts"]["C"][sid]["payload/result.json"]
            and digest(camera_path) == manifest[relative_camera], f"Frozen case changed: {sid}")
    result = load(public_path)
    batch, decision = admitted(result["tracking"], _camera(camera_path), parent["jobs"]["C"])
    require(batch is not None and decision == result["admission"], f"Frozen admission differs: {sid}")
    correct, scope = target_mapping(scores[sid], batch)
    pred = result["prediction"]
    require(pred["input_hash"] == batch.input_hash and scope == "full_common_set", f"Wrong mapping scope: {sid}")
    fits = pred["diagnostics"]["candidates"]
    saved = {tuple(row["mapping_columns"]): row for row in fits}
    competitor = next((p for p in saved if p != correct), None)
    if competitor is None:
        return None
    require((tuple(fits[0]["mapping_columns"]) == correct) == (kind == "correct_control")
            and correct in saved, f"Unexpected frozen winner or absent reference in {sid}")
    rank_costs = {tuple(row["mapping_columns"]): row["rank_J"] for row in pred["diagnostics"]["ranked_beam"]}
    spec = {"opaque_id": sid, "kind": kind, "input_hash": batch.input_hash,
            "public_result_sha256": digest(public_path), "public_camera_sha256": digest(camera_path),
            "mappings": {name: {"columns": list(mapping), "saved": saved[mapping], "rank_J": rank_costs[mapping]}
                         for name, mapping in (("reference", correct), ("competitor", competitor))}}
    return spec, batch


def _registration():
    parent, pred, scenes, scores, manifest = _inputs()
    candidates = {}
    for sid, row in sorted(scenes.items()):
        c = row["arms"]["C"]
        if c["reference_mapping_scope"] == "full_common_set" and c["fate"]["state"] == "not_selected_after_feasible_fit":
            case = _case(sid, "in_beam_failure", parent, pred, scores, manifest)
            require(case is not None, f"Missing comparator for {sid}")
            candidates[sid] = case
    require(len(candidates) == 6, "Expected exactly six C failures with a saved feasible reference")
    for n, baseline in CELLS:
        for sid, row in sorted(scenes.items()):
            if row["arms"]["C"]["scene_exact"] and (row["design_n"], row["baseline_km"]) == (n, baseline):
                case = _case(sid, "correct_control", parent, pred, scores, manifest)
                if case is not None:
                    candidates[sid] = case
                    break
        else:
            raise ValueError(f"No correctly associated paired control for {(n, baseline)}")
    source_paths = ("dualstar_assoc/dualstar/baselines/g0_v4.py", "dualstar_assoc/dualstar/baselines/g0_v4_rank.py",
                    "dualstar_assoc/dualstar/geometry/refinement.py", "dualstar_assoc/dualstar/geometry/objective_v2.py")
    source_sha = {path: digest(ROOT / path) for path in source_paths}
    require(all(parent["source_sha256"][path] == value for path, value in source_sha.items()),
            "Fitting source differs from frozen prediction registration")
    registration = {
        "scope": "used_synthetic_dev_only_not_a_candidate_search_or_end_to_end_test",
        "failure_selection": "all six full-reference C failures with feasible saved reference fit",
        "control_selection": "lexicographically first exact C case with feasible wrong comparator per design cell",
        "competitor_selection": "lowest J feasible wrong mapping in C saved beam",
        "method": "replay own C fits, then equal shared starts from both saved poses and their signed axis perturbations",
        "shared_starts_per_mapping": 22, "perturbations_local_so3_s2": list(DELTA),
        "local_max_nfev_each_start": g0.MAX_NFEV, "case_deadline_s": CASE_LIMIT_S,
        "objective": g0.VERSION, "positive_depth_required": True,
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in
                          (REG, DIAGNOSTICS, PREDICTIONS, EVALUATION, PARENT / "evaluation_lock.json")},
        "source_sha256": {**source_sha, Path(__file__).name: digest(Path(__file__).resolve())},
        "cases": {sid: spec for sid, (spec, _) in candidates.items()},
    }
    return registration, candidates


def _pose(row):
    return np.array(row["pose"]["R"]), np.array(row["pose"]["t"])


def _starts(mappings):
    for name, mapping in mappings.items():
        rotation, translation = _pose(mapping["saved"])
        yield f"{name}:base", rotation, translation
        for axis, delta in enumerate(DELTA):
            for sign in (-1, 1):
                shift = np.zeros(5)
                shift[axis] = sign * delta
                r, t = g0._pose(shift, rotation, translation, tangent_basis(translation))
                yield f"{name}:{axis}:{sign:+}", r, t


def _fit_pair(spec, batch):
    stop = time.monotonic() + CASE_LIMIT_S
    mappings = spec["mappings"]
    starts = list(_starts(mappings))
    rows = {}
    for name, mapping in mappings.items():
        p = tuple(mapping["columns"])
        saved = mapping["saved"]
        diag = {"mapping_seeds": [], "refinement_attempts": 0, "refinement_errors": 0}
        replay = rank._fit_mapping(batch, p, mapping["rank_J"], stop, 1, diag)
        require(replay is not None and math.isclose(replay["J"], saved["J"], rel_tol=1e-8, abs_tol=1e-7),
                f"C fixed mapping does not replay: {spec['opaque_id']} / {name}")
        obs = batch.observations(p)
        fits = [saved]
        attempts = []
        for source, r, t in starts:
            g0._check(stop)
            value, feasible, depth = g0._evaluate(r, t, obs)
            if feasible and math.isfinite(value.J):
                fits.append(g0._pose_row(r, t, value, depth, source))
            try:
                refined = g0._refine(r, t, obs, source, stop)
                error = None
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                refined, error = None, type(exc).__name__
            if refined is not None:
                fits.append(refined)
            attempts.append({"start": source, "initial_J": value.J if math.isfinite(value.J) else None,
                             "initial_positive_depth": bool(feasible), "refined_J": None if refined is None else refined["J"],
                             "refined_nfev": None if refined is None else refined["nfev"], "error": error})
        rows[name] = {"saved_J": saved["J"], "baseline_fit_replay_J": replay["J"],
                      "baseline_refine_attempts": diag["refinement_attempts"],
                      "baseline_refine_errors": diag["refinement_errors"],
                      "shared_attempts": attempts, "best_feasible": min(fits, key=lambda row: row["J"])}
    old_gap = rows["reference"]["saved_J"] - rows["competitor"]["saved_J"]
    new_gap = rows["reference"]["best_feasible"]["J"] - rows["competitor"]["best_feasible"]["J"]
    return {"kind": spec["kind"], "saved_J_reference_minus_competitor": old_gap,
            "paired_J_reference_minus_competitor": new_gap, "fits": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    args = parser.parse_args()
    registration, cases = _registration()
    reg_path, result_path = OUT / "registration.json", OUT / "analysis.json"
    if args.mode == "prepare":
        OUT.mkdir()
        write(reg_path, registration)
        print(f"FIXED_MAPPING_PREPARED: {digest(reg_path)}; families={len(cases)}")
        return
    require(load(reg_path) == registration, "Fixed mapping configuration no longer matches its registration")
    result = {"registration_sha256": digest(reg_path), "truth_archives_reopened": False,
              "formal_assets_accessed": False, "raw_images_reopened": False,
              "permutation_search_runs": 0, "scenes": {}}
    for sid, (spec, batch) in cases.items():
        row = result["scenes"][sid] = _fit_pair(spec, batch)
        print(sid, row["kind"], row["saved_J_reference_minus_competitor"],
              row["paired_J_reference_minus_competitor"], flush=True)
    if args.mode == "run":
        write(result_path, result)
    else:
        require(load(result_path) == result, "Paired fixed mapping replay differs")
    print(f"FIXED_MAPPING_{args.mode.upper()}: {digest(result_path)}")


if __name__ == "__main__":
    main()
