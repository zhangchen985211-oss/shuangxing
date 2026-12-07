"""Explore uniform multi-start refitting of every mapping in the frozen C beam."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import audit_v4_cl_fixed_mapping_fit_20261124 as fixed
from dualstar.baselines import g0_v4 as g0, g0_v4_rank as rank
from dualstar.geometry.essential import tangent_basis
from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
FIXED_RUN = ROOT / "runs/20261124_v4_cl_fixed_mapping_fit_v1"
OUT = ROOT / "runs/20261124_v4_cl_beam_uniform_refit_v3"
FIXED_REG = FIXED_RUN / "registration.json"
CASE_LIMIT_S = 58.0
DELTA = (0.01, 0.01, 0.01, 0.1, 0.1)


def _inputs():
    parent, prediction_lock, _, scores, manifest = fixed._inputs()
    fixed_registration = load(FIXED_REG)
    require(fixed_registration["inputs_sha256"][fixed.REG.relative_to(ROOT).as_posix()] == digest(fixed.REG),
            "Fixed-mapping registration changed")
    cases = {}
    for sid, registered in fixed_registration["cases"].items():
        current = fixed._case(sid, registered["kind"], parent, prediction_lock, scores, manifest)
        require(current is not None and current[0] == registered, f"Frozen case differs: {sid}")
        cases[sid] = current[1]
    return parent, cases, fixed_registration


def _specification():
    parent, batches, fixed_registration = _inputs()
    source_paths = ("dualstar_assoc/dualstar/baselines/g0_v4.py",
                    "dualstar_assoc/dualstar/baselines/g0_v4_rank.py",
                    "dualstar_assoc/dualstar/geometry/refinement.py",
                    "dualstar_assoc/dualstar/geometry/objective_v2.py")
    source_hashes = {path: digest(ROOT / path) for path in source_paths}
    require(all(parent["source_sha256"][path] == value for path, value in source_hashes.items()),
            "Solver source differs from frozen prediction source")
    return {
        "scope": "post_hoc_uniform_refit_on_used_synthetic_dev_only",
        "status": "exploratory_not_independent_validation",
        "selection_rule": "replay every mapping in the frozen C rank-32 beam; no new mapping enumeration",
        "baseline": "replay the original fixed one-subset G0 fit for every frozen beam mapping",
        "additional_refit": "22 deterministic local starts per mapping: 11 offsets around its baseline fit and 11 around the frozen C winner pose",
        "perturbations_local_so3_s2": list(DELTA),
        "shared_starts_per_mapping": 22,
        "same_start_budget_for_every_mapping": True,
        "local_max_nfev_each_start": g0.MAX_NFEV,
        "per_scene_deadline_s": CASE_LIMIT_S,
        "positive_depth_required": True,
        "objective": g0.VERSION,
        "prediction_lock_sha256": digest(ROOT / "runs/20261124_v4_fresh_dev_cl_arms_v1/predictions_frozen.json"),
        "fixed_mapping_registration_sha256": digest(FIXED_REG),
        "source_sha256": {**source_hashes, Path(__file__).name: digest(Path(__file__).resolve())},
        "verification": "replay saved poses under original objective, positive-depth test and frozen beam order; timing is observational",
        "cases": {sid: {"kind": fixed_registration["cases"][sid]["kind"],
                         "input_hash": batches[sid].input_hash,
                         "correct_mapping_columns": fixed_registration["cases"][sid]["mappings"]["reference"]["columns"],
                         "public_result_sha256": fixed_registration["cases"][sid]["public_result_sha256"]}
                  for sid in batches},
    }


def _offset_starts(center, prefix):
    rotation = np.asarray(center["pose"]["R"], dtype=float)
    translation = np.asarray(center["pose"]["t"], dtype=float)
    basis = tangent_basis(translation)
    yield f"{prefix}:base", rotation, translation
    for axis, delta in enumerate(DELTA):
        for sign in (-1, 1):
            offset = np.zeros(5)
            offset[axis] = sign * delta
            r, t = g0._pose(offset, rotation, translation, basis)
            yield f"{prefix}:{axis}:{sign:+}", r, t


def _candidate_replay(batch, prediction, stop, sid):
    beam = prediction["diagnostics"]["ranked_beam"]
    original = prediction["diagnostics"]["candidates"]
    require(len(beam) == rank.v1.BEAM_WIDTH and len({tuple(row["mapping_columns"]) for row in beam}) == len(beam),
            f"Frozen C beam differs: {sid}")
    original_by_mapping = {tuple(row["mapping_columns"]): row for row in original}
    rank_costs = {tuple(row["mapping_columns"]): row["rank_J"] for row in beam}
    baseline_fits, full_rows = {}, {}
    for beam_row in beam:
        g0._check(stop)
        mapping = tuple(beam_row["mapping_columns"])
        diag = {"mapping_seeds": [], "refinement_attempts": 0, "refinement_errors": 0}
        fit = rank._fit_mapping(batch, mapping, rank_costs[mapping], stop, 1, diag)
        expected = original_by_mapping.get(mapping)
        require((fit is None) == (expected is None), f"Baseline feasible status differs: {sid}/{mapping}")
        if fit is not None:
            require(math.isclose(fit["J"], expected["J"], rel_tol=1e-8, abs_tol=1e-7),
                    f"Baseline mapping replay differs: {sid}/{mapping}")
        baseline_fits[mapping] = fit
        full_rows[mapping] = {"mapping_columns": list(mapping), "rank_J": rank_costs[mapping],
                              "baseline_J": None if fit is None else fit["J"],
                              "baseline_refinement_attempts": diag["refinement_attempts"],
                              "extra_refit_count": 0, "extra_refit_feasible_count": 0,
                              "extra_refit_errors": 0, "best_feasible": fit}
    incumbent_mapping = tuple(original[0]["mapping_columns"])
    incumbent = original_by_mapping[incumbent_mapping]
    require(incumbent_mapping == tuple(prediction["diagnostics"]["candidates"][0]["mapping_columns"]),
            f"Frozen incumbent missing: {sid}")
    for mapping, row in full_rows.items():
        centers = []
        if baseline_fits[mapping] is not None:
            centers.append(("own", baseline_fits[mapping]))
        else:
            centers.append(("own_missing_use_incumbent", incumbent))
        centers.append(("frozen_incumbent", incumbent))
        obs = batch.observations(mapping)
        for center_name, center in centers:
            for source, rotation, translation in _offset_starts(center, center_name):
                g0._check(stop)
                row["extra_refit_count"] += 1
                value, feasible, depth = g0._evaluate(rotation, translation, obs)
                if feasible and math.isfinite(value.J):
                    candidate = g0._pose_row(rotation, translation, value, depth, source)
                    row["extra_refit_feasible_count"] += 1
                    if row["best_feasible"] is None or candidate["J"] < row["best_feasible"]["J"]:
                        row["best_feasible"] = candidate
                try:
                    refined = g0._refine(rotation, translation, obs, source, stop)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    refined = None
                    row["extra_refit_errors"] += 1
                if refined is not None:
                    row["extra_refit_feasible_count"] += 1
                    if row["best_feasible"] is None or refined["J"] < row["best_feasible"]["J"]:
                        row["best_feasible"] = refined
    fitted = [(row["best_feasible"]["J"], tuple(row["mapping_columns"]), row["best_feasible"])
              for row in full_rows.values() if row["best_feasible"] is not None]
    require(fitted, f"No feasible mapping after refit: {sid}")
    fitted.sort(key=lambda row: (row[0], row[1]))
    return {"state": "complete", "mapping_count": len(beam),
            "extra_refit_count": sum(row["extra_refit_count"] for row in full_rows.values()),
            "extra_feasible_results": sum(row["extra_refit_feasible_count"] for row in full_rows.values()),
            "extra_refinement_errors": sum(row["extra_refit_errors"] for row in full_rows.values()),
            "winner_mapping_columns": list(fitted[0][1]), "winner_J": fitted[0][0],
            "top2_gap": None if len(fitted) == 1 else fitted[1][0] - fitted[0][0],
            "maps_to_rank_J": rank_costs[fitted[0][1]], "mappings": list(full_rows.values())}


def _analysis(registration):
    _, batches, _ = _inputs()
    fixed_eval = load(fixed.EVALUATION)
    rows = {}
    for sid, batch in batches.items():
        base = ROOT / "runs/20261124_v4_fresh_dev_cl_arms_v1/C" / sid
        result = load(base / "payload/result.json")
        status = "complete"
        start = time.monotonic()
        try:
            fit = _candidate_replay(batch, result["prediction"], start + CASE_LIMIT_S, sid)
        except g0.DeadlineExceeded:
            fit = {"state": "deadline_exceeded"}
            status = fit["state"]
        expected = tuple(registration["cases"][sid]["correct_mapping_columns"])
        original = tuple(result["prediction"]["diagnostics"]["candidates"][0]["mapping_columns"])
        fit["elapsed_s"] = time.monotonic() - start
        fit["baseline_mapping_columns"] = list(original)
        fit["baseline_scene_exact"] = original == expected
        if status == "complete":
            fit["posthoc_scene_exact"] = tuple(fit["winner_mapping_columns"]) == expected
            fit["reference_mapping_rank_position"] = next(
                (i + 1 for i, row in enumerate(result["prediction"]["diagnostics"]["ranked_beam"])
                 if tuple(row["mapping_columns"]) == expected), None)
        rows[sid] = {"kind": registration["cases"][sid]["kind"], **fit}
        write(OUT / "cases" / f"{sid}.json", rows[sid])
        print(f"{sid} {status} baseline_exact={rows[sid]['baseline_scene_exact']} "
              f"posthoc_exact={rows[sid].get('posthoc_scene_exact')} "
              f"elapsed_s={rows[sid]['elapsed_s']:.3f}", flush=True)
    complete = [row for row in rows.values() if row["state"] == "complete"]
    return {
        "registration_sha256": digest(OUT / "registration.json"),
        "scope": "post_hoc_used_dev_algorithm_exploration_not_independent_validation",
        "truth_archives_reopened": False, "raw_images_reopened": False, "formal_assets_accessed": False,
        "association_permutation_search_runs": 0,
        "baseline_exact_among_complete_cases": sum(row["baseline_scene_exact"] for row in complete),
        "posthoc_exact_among_complete_cases": sum(row["posthoc_scene_exact"] for row in complete),
        "complete_cases": len(complete), "total_cases": len(rows), "scenes": rows,
        "frozen_evaluation_sha256": digest(fixed.EVALUATION),
        "frozen_evaluation_primary": fixed_eval["primary"]["C"],
    }


def _verify(registration, result):
    _, batches, _ = _inputs()
    require(result["registration_sha256"] == digest(OUT / "registration.json")
            and result["frozen_evaluation_sha256"] == digest(fixed.EVALUATION)
            and set(result["scenes"]) == set(batches), "Saved analysis binding differs")
    for sid, batch in batches.items():
        row = result["scenes"][sid]
        require(load(OUT / "cases" / f"{sid}.json") == row,
                f"Per-scene checkpoint differs from completed analysis: {sid}")
        require(row["state"] == "complete" and row["elapsed_s"] <= CASE_LIMIT_S
                and row["mapping_count"] == 32 and row["extra_refit_count"] == 32 * 22,
                f"Incomplete fixed-beam numerical result: {sid}")
        original = load(ROOT / "runs/20261124_v4_fresh_dev_cl_arms_v1/C" / sid / "payload/result.json")["prediction"]
        expected_beam = original["diagnostics"]["ranked_beam"]
        require([mapping["mapping_columns"] for mapping in row["mappings"]]
                == [mapping["mapping_columns"] for mapping in expected_beam], f"Refit beam differs: {sid}")
        feasible = []
        for mapping in row["mappings"]:
            require(mapping["extra_refit_count"] == 22 and mapping["extra_refit_errors"] == 0,
                    f"Uniform refit allocation differs: {sid}")
            best = mapping["best_feasible"]
            if best is None:
                continue
            r, t = fixed._pose(best)
            value, valid, _ = g0._evaluate(r, t, batch.observations(tuple(mapping["mapping_columns"])))
            require(valid and math.isclose(value.J, best["J"], rel_tol=1e-9, abs_tol=1e-7),
                    f"Saved positive-depth objective does not replay: {sid}")
            feasible.append((value.J, tuple(mapping["mapping_columns"])))
        feasible.sort()
        require(feasible and list(feasible[0][1]) == row["winner_mapping_columns"]
                and math.isclose(feasible[0][0], row["winner_J"], rel_tol=1e-9, abs_tol=1e-7),
                f"Saved fixed-beam winner does not replay: {sid}")
        expected = registration["cases"][sid]["correct_mapping_columns"]
        require(row["posthoc_scene_exact"] == (row["winner_mapping_columns"] == expected),
                f"Saved post-hoc mapping assessment differs: {sid}")
    complete = list(result["scenes"].values())
    require(result["total_cases"] == result["complete_cases"] == len(complete)
            and result["baseline_exact_among_complete_cases"] == sum(row["baseline_scene_exact"] for row in complete)
            and result["posthoc_exact_among_complete_cases"] == sum(row["posthoc_scene_exact"] for row in complete),
            "Analysis totals differ from per-scene results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    args = parser.parse_args()
    registration = _specification()
    reg_path, result_path = OUT / "registration.json", OUT / "analysis.json"
    if args.mode == "prepare":
        OUT.mkdir()
        (OUT / "cases").mkdir()
        write(reg_path, registration)
        print(f"BEAM_REFIT_PREPARED: sha256={digest(reg_path)}; cases={len(registration['cases'])}")
        return
    require(load(reg_path) == registration, "Beam-refit configuration differs from its registration")
    if args.mode == "run":
        result = _analysis(registration)
        write(result_path, result)
    else:
        _verify(registration, load(result_path))
    print(f"BEAM_REFIT_{args.mode.upper()}: sha256={digest(result_path)}")


if __name__ == "__main__":
    main()
