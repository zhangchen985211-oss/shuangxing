"""Score the frozen pilot with locked identity and common-target evidence only."""

import argparse
import os
from statistics import median

import run_v4_cl_uniform_refit_20261124 as pilot
from run_v4_fresh_dev_arms_scoring_20261123 import _summary, _summary_core
from v4_candidate_artifacts import digest, load, require, write
from v4_cl_uniform_refit_pilot_scoring import score_from_frozen, screening


SCREEN = "shuangxing_v4_cl_uniform_refit_pilot_20261124"


def _table(rows):
    summary = _summary(rows)
    summary["cells"] = {f"n{n}_baseline_{distance:g}km": _summary_core(
        [row for row in rows if row["n"] == n and row["baseline_km"] == distance])
        for n in (6, 8) for distance in (.3, 3.)}
    wall = [row["verified_commit_wall_s"] for row in rows if row["verified_commit_wall_s"] is not None]
    completed = [row["uniform_refit_s"] for row in rows if row["uniform_refit_s"] is not None]
    summary["timing"] = {"verified_commit_count": len(wall),
                         "median_verified_commit_s": median(wall) if wall else None,
                         "max_verified_commit_s": max(wall, default=None),
                         "max_terminal_s": max((row["terminal_wall_s"] for row in rows), default=None),
                         "complete_refits": len(completed),
                         "median_complete_refit_s": median(completed) if completed else None,
                         "max_complete_refit_s": max(completed, default=None)}
    return summary


def _row(sid, terminal, result, reference):
    prediction = result["prediction"] if result is not None else None
    diag = prediction["diagnostics"] if prediction is not None else {}
    refit = diag.get("uniform_refit")
    refit_metadata = None if refit is None else {key: refit[key] for key in (
        "state", "expected_starts", "extra_refinement_attempts", "extra_refinement_errors")}
    return {"opaque_id": sid, "n": reference["n"], "baseline_km": reference["baseline_km"],
            "terminal": terminal["status"], "terminal_wall_s": terminal["process_wall_s"],
            "verified_commit_wall_s": (terminal["verified_commit_wall_s"]
                                       if result is not None else None),
            "uniform_refit_s": refit["refit_s"] if refit and refit["state"] == "complete" else None,
            "phase_s": result["phase_s"] if result is not None else None,
            "diagnostics": {"refinement_errors": diag.get("refinement_errors"),
                            "uniform_refit": refit_metadata},
            "score": score_from_frozen(reference["score"], terminal["status"], result)}


def evaluate():
    registration, receipts = pilot._verify(replay_public_worker=False)
    roster = registration["roster"]
    parent = pilot.source_runner.RUN
    path = parent / "evaluation.json"
    require(digest(path) == registration["frozen_evaluation_sha256"], "Frozen scoring labels changed")
    frozen = load(path)
    require(digest(path) == registration["frozen_evaluation_sha256"]
            and frozen["prediction_lock_sha256"] == registration["parent_prediction_lock_sha256"]
            and frozen["public_eligibility_sha256"] == registration["public_eligibility_sha256"]
            and frozen["predictions_recomputed"] is False, "Frozen C evaluation binding differs")
    conditional_roster = load(parent / "three_epoch_eligibility.json")["conditional_roster"]
    require(len(conditional_roster) == len(set(conditional_roster)) == 26
            and set(conditional_roster) <= set(roster), "Frozen conditional roster differs")
    old_primary, old_conditional = ([row for row in frozen[name]["C"]] for name in ("rows", "conditional_rows"))
    require([row["opaque_id"] for row in old_primary] == roster
            and [row["opaque_id"] for row in old_conditional] == conditional_roster,
            "Frozen score row order differs from the locked roster")

    def table(old_rows):
        return {arm: [_row(ref["opaque_id"], *receipts[arm][ref["opaque_id"]], ref) for ref in old_rows]
                for arm in pilot.ARMS}

    rows, conditional_rows = table(old_primary), table(old_conditional)
    baseline_differences = [old["opaque_id"] for old, new in zip(old_primary, rows["C"])
                            if old["score"] != new["score"] or old["terminal"] != new["terminal"]]
    require(all(old["score"] == new["score"] for old, new in zip(old_conditional, conditional_rows["C"])
                if old["opaque_id"] not in baseline_differences), "Conditional C scorer equivalence differs")
    gate = screening(rows)
    return {"scope": "used_synthetic_dev_full_roster_pilot_not_independent_validation",
            "registration_sha256": digest(pilot.REG), "prediction_lock_sha256": digest(pilot.RUN / pilot.LOCK),
            "frozen_evaluation_sha256": digest(path), "frozen_public_eligibility_sha256": registration["public_eligibility_sha256"],
            "raw_images_reopened_for_scoring": False, "truth_archives_reopened": False,
            "prediction_reruns_in_scoring": 0, "formal_assets_accessed": False,
            "primary": {arm: _table(rows[arm]) for arm in pilot.ARMS},
            "conditional_three_epoch": {arm: _table(conditional_rows[arm]) for arm in pilot.ARMS},
            "rows": rows, "conditional_rows": conditional_rows,
            "baseline_replay_equivalent": not baseline_differences, "baseline_differences": baseline_differences,
            "primary_screening": gate, "eligible_for_new_dev_validation": gate["passed"] and not baseline_differences}


def _evaluation_lock():
    registration = load(pilot.REG)
    return {"registration_sha256": digest(pilot.REG),
            "prediction_lock_sha256": digest(pilot.RUN / pilot.LOCK),
            "evaluation_sha256": digest(pilot.RUN / "evaluation.json"),
            "frozen_evaluation_sha256": registration["frozen_evaluation_sha256"],
            "scoring_sources_sha256": {
                path: registration["source_sha256"][path]
                for path in ("scripts/run_v4_cl_uniform_refit_scoring_20261124.py",
                             "scripts/v4_cl_uniform_refit_pilot_scoring.py",
                             "scripts/run_v4_fresh_dev_arms_scoring_20261123.py",
                             "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "verify"))
    mode = parser.parse_args().mode
    if mode == "score":
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN, "Use the dedicated pilot screen")
    outcome = evaluate()
    path = pilot.RUN / "evaluation.json"
    if mode == "score" and not path.exists():
        pilot._save_atomic(path, outcome)
    else:
        require(load(path) == outcome, "Pilot scoring replay differs")
    lock_path = pilot.RUN / "evaluation_lock.json"
    lock = _evaluation_lock()
    if mode == "score" and not lock_path.exists():
        pilot._save_atomic(lock_path, lock)
    else:
        require(load(lock_path) == lock, "Pilot evaluation lock differs")
    print(f"UNIFORM_REFIT_PILOT_{mode.upper()} C={outcome['primary']['C']['scene_exact']}/32 "
          f"U={outcome['primary']['U']['scene_exact']}/32 gate={outcome['eligible_for_new_dev_validation']} "
          f"sha256={digest(path)}")


if __name__ == "__main__":
    os.umask(0o077)
    main()
