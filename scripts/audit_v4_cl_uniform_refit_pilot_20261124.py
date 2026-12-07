"""Replay saved poses and explain remaining pilot errors without rerunning a solver."""

import argparse
from collections import Counter
import math
import os
from statistics import median

import numpy as np

from audit_v4_fresh_dev_arms_20261123 import fate, target_mapping
from dualstar.baselines import g0_v4 as g0
from dualstar.io.v4_reader import _camera
import run_v4_cl_uniform_refit_20261124 as pilot
import run_v4_cl_uniform_refit_scoring_20261124 as scorer
from v4_candidate_artifacts import digest, load, require, write


ROOT = pilot.ROOT
OUTPUT = ROOT / "reports/20261124_v4_cl_uniform_refit_pilot_v1_diagnostics.json"


def _times(values):
    values = [value for value in values if value is not None]
    return {"count": len(values), "median_s": median(values) if values else None,
            "max_s": max(values, default=None)}


def _replay_fits(prediction, batch):
    if prediction is None:
        return 0
    rows = prediction["diagnostics"]["candidates"]
    for row in rows:
        mapping = tuple(row["mapping_columns"])
        rotation = np.asarray(row["pose"]["R"])
        translation = np.asarray(row["pose"]["t"])
        value, positive, _ = g0._evaluate(rotation, translation, batch.observations(mapping))
        require(positive and math.isclose(value.J, row["J"], rel_tol=1e-11, abs_tol=1e-9)
                and math.isclose(value.q, row["q"], rel_tol=1e-11, abs_tol=1e-9),
                f"Saved feasible-pose replay differs: {batch.scene_id}/{mapping}")
    return len(rows)


def _scene_arm(registration, sid, arm, terminal, result, reference, camera):
    batch = None
    if result is not None:
        batch, decision = pilot.executor.dev.admitted(result["tracking"], camera, registration["jobs"][arm])
        require(decision == result["admission"], f"Stored-track admission replay differs: {arm}/{sid}")
    prediction = result["prediction"] if result is not None else None
    score = reference["score"]
    mapping, scope = target_mapping(score, batch)
    outcome = fate(terminal["status"], prediction, mapping, scope=scope, scene_exact=score["scene_exact"])
    if score["scene_exact"]:
        failure = None
    elif terminal["status"] != "candidate":
        failure = terminal["status"]
    elif scope != "full_common_set":
        failure = scope
    else:
        failure = outcome["state"]
    diagnostic = prediction["diagnostics"] if prediction is not None else {}
    refit = diagnostic.get("uniform_refit")
    verified_fits = _replay_fits(prediction, batch) if batch is not None else 0
    return {"terminal": terminal["status"], "actual_n": len(batch.ids_a) if batch is not None else None,
            "scene_exact": score["scene_exact"], "reference_mapping_scope": scope,
            "failure_class": failure, "fate": outcome, "losses": score["losses"],
            "saved_feasible_poses_replayed": verified_fits,
            "admission_reasons": result["admission"]["reasons"] if result is not None else None,
            "uniform_refit": ({key: refit[key] for key in
                               ("state", "expected_starts", "extra_refinement_attempts",
                                "extra_refinement_errors", "refit_s", "baseline_solver_s")}
                              if refit is not None else None),
            "verified_commit_wall_s": terminal["verified_commit_wall_s"],
            "terminal_wall_s": terminal["process_wall_s"],
            "rank_wall_s": diagnostic.get("rank_wall_s"),
            "phase_s": result["phase_s"] if result is not None else None}


def _summary(rows):
    rows = list(rows)
    full = [row for row in rows if row["reference_mapping_scope"] == "full_common_set"]
    refits = [row["uniform_refit"] for row in rows if row["uniform_refit"] is not None]
    return {"families": len(rows), "scene_exact": sum(row["scene_exact"] for row in rows),
            "failure_classes": dict(sorted(Counter(row["failure_class"] for row in rows
                                                   if row["failure_class"] is not None).items())),
            "full_common_reference_families": len(full),
            "full_reference_in_shortlist": sum(row["fate"].get("shortlist_position") is not None for row in full),
            "actual_n": dict(sorted(Counter(str(row["actual_n"]) for row in rows).items())),
            "saved_feasible_poses_replayed": sum(row["saved_feasible_poses_replayed"] for row in rows),
            "extra_refinement_attempts": sum(row["extra_refinement_attempts"] for row in refits),
            "extra_refinement_errors": sum(row["extra_refinement_errors"] for row in refits),
            "refit_states": dict(sorted(Counter(row["state"] for row in refits).items())),
            "verified_commit_wall": _times(row["verified_commit_wall_s"] for row in rows),
            "by_actual_n": {str(n): _times(row["verified_commit_wall_s"] for row in rows if row["actual_n"] == n)
                            for n in sorted({row["actual_n"] for row in rows if row["actual_n"] is not None})},
            "phase_times": {key: _times(row["phase_s"][key] for row in rows if row["phase_s"] is not None)
                            for key in ("setup_read_pair_and_digest", "frontend_admission", "solver")}}


def audit():
    registration, receipts = pilot._verify(replay_public_worker=False)
    evaluation = load(pilot.RUN / "evaluation.json")
    require(load(pilot.RUN / "evaluation_lock.json") == scorer._evaluation_lock()
            and scorer.evaluate() == evaluation, "Pilot locked scoring replay differs")
    manifest = load(pilot.RUN / "public_manifest.json")
    scenes = {}
    for index, sid in enumerate(registration["roster"]):
        camera_path = pilot.source_runner.PUBLIC / sid / "algorithm_input/camera.json"
        require(digest(camera_path) == manifest["files"][f"{sid}/algorithm_input/camera.json"],
                f"Public camera metadata changed: {sid}")
        camera = _camera(camera_path)
        scenes[sid] = {"design_n": registration["scenes"][index]["n"],
                       "baseline_km": registration["scenes"][index]["baseline_km"],
                       "arms": {arm: _scene_arm(registration, sid, arm, *receipts[arm][sid],
                                                 evaluation["rows"][arm][index], camera)
                                for arm in pilot.ARMS}}
    source_paths = ("scripts/audit_v4_cl_uniform_refit_pilot_20261124.py",
                    "scripts/audit_v4_fresh_dev_arms_20261123.py")
    return {"scope": "post_lock_used_development_pilot_diagnostics", "solver_reruns": 0,
            "truth_archives_reopened": False, "raw_images_reopened": False, "formal_assets_accessed": False,
            "registration_sha256": digest(pilot.REG),
            "prediction_lock_sha256": digest(pilot.RUN / pilot.LOCK),
            "evaluation_sha256": digest(pilot.RUN / "evaluation.json"),
            "evaluation_lock_sha256": digest(pilot.RUN / "evaluation_lock.json"),
            "audit_source_sha256": {path: digest(ROOT / path) for path in source_paths},
            "scenes": scenes,
            "arm_diagnostics": {arm: _summary(row["arms"][arm] for row in scenes.values()) for arm in pilot.ARMS},
            "gained": evaluation["primary_screening"]["gained"],
            "lost": evaluation["primary_screening"]["lost"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "verify"))
    mode = parser.parse_args().mode
    result = audit()
    if mode == "write":
        write(OUTPUT, result)
    else:
        require(load(OUTPUT) == result, "Pilot diagnostic replay differs")
    print(f"UNIFORM_REFIT_PILOT_DIAGNOSTICS_{mode.upper()} sha256={digest(OUTPUT)}")


if __name__ == "__main__":
    os.umask(0o077)
    main()
