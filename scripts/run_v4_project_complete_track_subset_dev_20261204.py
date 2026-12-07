"""Development screen for equal-size subsets of complete V4 tracks.

This run salvages only structurally rejected baseline batches. It uses no truth
while selecting tracks or generating geometry predictions.
"""

from collections import Counter
from datetime import date
from hashlib import sha256
import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "dualstar_assoc")]

import run_v4_project_transition_covariance_dev_20261204 as parent_exp
from dualstar.baselines import g0_v4_uniform_refit as uniform
from dualstar.io.v4_candidate import admit_candidate, canonical_json, SUPPORTED_N
from dualstar.io.v4_tracklets import adapt_result


RUN_ID = "20261204_v4_project_complete_track_subset_dev_v1"
OUT = ROOT / "runs" / RUN_ID
SOURCE_FILES = (
    "scripts/run_v4_project_complete_track_subset_dev_20261204.py",
    "scripts/run_v4_project_transition_covariance_dev_20261204.py",
    "scripts/audit_v4_project_generalized_parent_mapping_20261204.py",
    "scripts/v4_f0_track_worker.py",
    "dualstar_assoc/dualstar/f0_tracking.py",
    "dualstar_assoc/dualstar/io/v4_candidate.py",
    "dualstar_assoc/dualstar/io/v4_tracklets.py",
    "dualstar_assoc/dualstar/baselines/g0_v4.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_rank.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py",
    "dualstar_assoc/dualstar/geometry/essential.py",
    "dualstar_assoc/dualstar/geometry/objective_v2.py",
    "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return sha256(canonical_json(value)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def source_receipt():
    return {name: file_sha(ROOT / name) for name in SOURCE_FILES}


def _track_quality(tracking, side, track_id, first_frame, last_frame):
    tracks = tracking["variants"][0]["tracking"][side.upper()]["tracks"]
    matches = [track for track in tracks if track["track_id"] == track_id]
    require(len(matches) == 1, f"Track is absent or duplicated: {side}/{track_id}")
    track = matches[0]
    count = sum(first_frame <= ref[0] <= last_frame for ref in track["observations"])
    return (-count, -track["max_consecutive_hits"], track_id)


def _subset_raw_view(view, tracking, scene_id, source_sha256):
    """Drop incomplete track columns and deterministically trim the larger side."""
    raw = view.get("batch")
    if raw is None:
        return None, None, {"reason": "NO_RAW_BATCH"}
    exposures = raw["quality_flags"]["selected_exposures"]
    require(len(exposures) == 2, f"Unexpected selected exposure count: {scene_id}")
    choices = {}
    complete = {}
    for side in ("a", "b"):
        valid = raw[f"valid_{side}"]
        ids = raw[f"tracklet_ids_{side}"]
        complete[side] = [j for j in range(len(ids)) if all(valid[i][j] for i in range(len(valid)))]
    q = min(len(complete["a"]), len(complete["b"]))
    if q not in SUPPORTED_N:
        return None, None, {"reason": "INSUFFICIENT_COMPLETE_TRACKS", "complete_counts": [len(complete["a"]), len(complete["b"])]}

    selected_exposures = {
        "a": [p["frame_a"] for p in exposures],
        "b": [p["frame_b"] for p in exposures],
    }
    for side in ("a", "b"):
        ids = raw[f"tracklet_ids_{side}"]
        first, last = selected_exposures[side][0], selected_exposures[side][-1]
        ordered = sorted(complete[side], key=lambda j: _track_quality(
            tracking, side, ids[j], first, last))
        choices[side] = ordered[:q]

    subset = copy.deepcopy(raw)
    for side in ("a", "b"):
        cols = choices[side]
        subset[f"tracklet_ids_{side}"] = [raw[f"tracklet_ids_{side}"][j] for j in cols]
        for key in (f"times_{side}_s", f"valid_{side}", f"bearing_{side}",
                    f"covariance_{side}_tangent", f"sigma_{side}_rad"):
            subset[key] = [[row[j] for j in cols] for row in raw[key]]
        key = f"original_observations_{side}"
        subset["quality_flags"][key] = [[row[j] for j in cols]
                                         for row in raw["quality_flags"][key]]
    subset["input_hash"] = sha256(canonical_json(
        {key: value for key, value in subset.items() if key != "input_hash"})).hexdigest()
    subset_view = {**view, "batch": subset}
    batch, decision = admit_candidate(subset_view, scene_id=scene_id, tracking_sha256=source_sha256)
    require(decision["admitted"] == (batch is not None),
            f"Subset admission and batch disagree: {scene_id}")
    receipt = {
        "rule": "complete_tracks_then_rank_by_window_observation_count_desc_max_consecutive_hits_desc_track_id_asc",
        "complete_track_counts": [len(complete["a"]), len(complete["b"])],
        "selected_count_per_camera": q,
        "selected_track_ids": {
            side: [subset[f"tracklet_ids_{side}"][i] for i in range(q)] for side in ("a", "b")
        },
    }
    return batch, decision, receipt


def _candidate_spec(row, parents):
    p = row["_prepared"]
    run_id, scene_id = row["run"], row["opaque_id"]
    tracking = p["baseline_tracking"]
    source_sha = p["baseline_tracking_sha256"]
    [view] = adapt_result(tracking, p["camera"], parents[run_id]["job"]["adapter"], source_sha)
    baseline_decision = p["baseline_decision"]
    baseline_batch = p["baseline_batch"]
    if baseline_decision["admitted"]:
        return {
            "tracking": tracking,
            "tracking_sha256": source_sha,
            "batch": baseline_batch,
            "decision": baseline_decision,
            "subset_receipt": None,
            "reuses_baseline_input": True,
        }
    batch, decision, subset_receipt = _subset_raw_view(view, tracking, scene_id, source_sha)
    return {
        "tracking": tracking,
        "tracking_sha256": source_sha,
        "batch": batch,
        "decision": decision or baseline_decision,
        "subset_receipt": subset_receipt,
        "reuses_baseline_input": False,
    }


def _verified_inputs():
    registration, predictions, lock, parents, rows = parent_exp.verify_prediction_lock()
    require(len(rows) == 80 and lock["locked"] is True,
            "The 80-scene public development parent is not completely locked")
    return registration, predictions, lock, parents, rows


def screen():
    _, _, _, parents, rows = _verified_inputs()
    counts = Counter()
    details = []
    for row in rows:
        spec = _candidate_spec(row, parents)
        decision = spec["decision"]
        counts["admitted" if decision.get("admitted") else "refused"] += 1
        if spec["subset_receipt"]:
            counts["subset_attempted"] += 1
            if decision.get("admitted"):
                counts["subset_admitted"] += 1
            details.append({"run": row["run"], "scene": row["opaque_id"],
                            "original_reasons": row["_prepared"]["baseline_decision"].get("reasons", []),
                            "decision": decision.get("reasons", []), **spec["subset_receipt"]})
    print(json.dumps({"scenes": len(rows), "counts": dict(counts), "subset_scenes": details},
                     ensure_ascii=False, indent=2))


def generate():
    require(not OUT.exists(), f"Refusing to overwrite existing experiment directory: {OUT}")
    parent_reg, parent_predictions, parent_lock, parents, rows = _verified_inputs()
    specs = [_candidate_spec(row, parents) for row in rows]
    roster = [{"run": row["run"], "opaque_id": row["opaque_id"]} for row in rows]
    require(len(roster) == len({(r["run"], r["opaque_id"]) for r in roster}) == 80,
            "Subset candidate roster is incomplete or duplicated")
    selected = [{"run": row["run"], "opaque_id": row["opaque_id"],
                 "subset_receipt": spec["subset_receipt"],
                 "candidate_admitted": spec["decision"].get("admitted", False),
                 "candidate_batch_sha256": spec["batch"].input_hash if spec["batch"] else None}
                for row, spec in zip(rows, specs)]
    registration = {
        "kind": "v4_project_complete_track_subset_development_screen_v1",
        "run_id": RUN_ID,
        "date": "2026-12-04",
        "role": "train_only_development_exploratory",
        "scope": "80 already-scored UF development scenes from the two November 26 parent runs",
        "formal_test_data_accessed": False,
        "truth_accessed": False,
        "parent_covariance_reanalysis_registration_sha256": file_sha(
            ROOT / "runs/20261204_v4_transition_covariance_ufdev_v1/registration.json"),
        "parent_runs": {
            run_id: {
                "prediction_lock_sha256": parents[run_id]["prediction_lock_sha256"],
                "evaluation_sha256": parents[run_id]["evaluation_sha256"],
                "roster": parents[run_id]["registration"]["roster"],
            } for run_id in parent_exp.PARENT_RUNS
        },
        "roster": roster,
        "roster_count": len(roster),
        "parameters": {
            "activation": "only when original public baseline admission is refused",
            "first_filter": "retain stable tracks with original detections at both selected exposures",
            "target_count": "q=min(number_of_complete_tracks_A, number_of_complete_tracks_B)",
            "supported_q": list(SUPPORTED_N),
            "excess_track_selection": "descending observation count within the complete selected window, then descending max_consecutive_hits, then ascending anonymous track_id",
            "track_ids": "original anonymous ids; no detections or coordinates are synthesized",
            "solver": uniform.METHOD,
            "solver_configuration": parents[parent_exp.PARENT_RUNS[0]]["job"]["solver"],
            "prediction_reuse": "only for an identical baseline CandidateBatch input hash",
            "score_protocol": "the frozen v4-candidate-eval-v1 development protocol",
        },
        "planned_selection_receipts": selected,
        "source_sha256": source_receipt(),
        "runtime": parent_reg["runtime"],
        "threads": 1,
        "production_code_changed": False,
        "purpose": "test whether filtering incomplete tracks and using equal-size complete subsets can recover otherwise refused scenes without excessive false associations",
    }
    OUT.mkdir(parents=True, exist_ok=False)
    write_json_new(OUT / "registration.json", registration)
    reg_sha = file_sha(OUT / "registration.json")
    prediction_rows = []
    counts = Counter()
    job = parents[parent_exp.PARENT_RUNS[0]]["job"]
    with parent_exp.threadpool_limits(limits=1):
        parent_exp.assert_single_thread()
        for index, (row, spec) in enumerate(zip(rows, specs), 1):
            p = row["_prepared"]
            decision = spec["decision"]
            batch = spec["batch"]
            baseline_hash = p["baseline_decision"].get("raw_batch_sha256")
            candidate_hash = decision.get("raw_batch_sha256")
            prediction = None
            source = "refused"
            if decision.get("admitted"):
                require(batch is not None, f"Admitted subset has no batch: {row['opaque_id']}")
                if (p["baseline_decision"]["admitted"] and candidate_hash == baseline_hash
                        and p["result"]["prediction"] is not None):
                    prediction = p["result"]["prediction"]
                    require(prediction["input_hash"] == batch.input_hash,
                            f"Baseline prediction hash differs for {row['opaque_id']}")
                    source = "reused_locked_baseline_identical_input"
                elif p["baseline_decision"]["admitted"] and candidate_hash == baseline_hash:
                    source = "identical_baseline_input_without_prediction"
                else:
                    budget = min(float(job["solver"]["budget_s"]),
                                 float(job["outer_budget_s"] - job["solver_reserve_s"]))
                    prediction = uniform.solve(batch, deadline=time.monotonic() + budget)
                    require(prediction["method"] == uniform.METHOD
                            and prediction["input_hash"] == batch.input_hash
                            and prediction["confirmation_policy"] == "candidate_only",
                            f"Subset solver output does not bind to input: {row['opaque_id']}")
                    source = "new_equal_size_subset_solver"
                    counts["new_solver_runs"] += 1
            counts["candidate_admitted" if decision.get("admitted") else "candidate_refused"] += 1
            counts["subset_scenes" if spec["subset_receipt"] else "unchanged_scenes"] += 1
            prediction_rows.append({
                "run": row["run"], "opaque_id": row["opaque_id"],
                "baseline_tracking_sha256": p["baseline_tracking_sha256"],
                "candidate_tracking_sha256": spec["tracking_sha256"],
                "candidate_batch_sha256": candidate_hash,
                "candidate_decision": decision,
                "subset_receipt": spec["subset_receipt"],
                "prediction_source": source,
                "prediction_sha256": object_sha(prediction) if prediction is not None else None,
                "new_prediction": prediction if source == "new_equal_size_subset_solver" else None,
            })
            print(json.dumps({"progress": f"{index}/80", "run": row["run"],
                              "scene": row["opaque_id"], "admitted": decision.get("admitted"),
                              "prediction_source": source}, ensure_ascii=False), flush=True)
    predictions = {
        "kind": "v4_project_complete_track_subset_predictions_v1",
        "registration_sha256": reg_sha,
        "roster": roster,
        "rows": prediction_rows,
    }
    write_json_new(OUT / "predictions.json", predictions)
    lock = {
        "kind": "v4_project_complete_track_subset_prediction_lock_v1",
        "registration_sha256": reg_sha,
        "predictions_sha256": file_sha(OUT / "predictions.json"),
        "roster": roster,
        "terminal_rows": len(prediction_rows),
        "new_solver_rows": counts["new_solver_runs"],
        "truth_accessed": False,
        "formal_test_data_accessed": False,
        "locked": True,
    }
    write_json_new(OUT / "prediction_lock.json", lock)
    print(json.dumps({"run_dir": str(OUT), "counts": dict(counts),
                      "registration_sha256": reg_sha,
                      "predictions_sha256": file_sha(OUT / "predictions.json"),
                      "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
                      "truth_accessed": False, "formal_test_data_accessed": False},
                     ensure_ascii=False, indent=2), flush=True)


def score():
    require((OUT / "registration.json").is_file() and (OUT / "predictions.json").is_file()
            and (OUT / "prediction_lock.json").is_file(), "Prediction lock is incomplete")
    registration = read_json(OUT / "registration.json")
    predictions = read_json(OUT / "predictions.json")
    lock = read_json(OUT / "prediction_lock.json")
    require(registration["kind"] == "v4_project_complete_track_subset_development_screen_v1"
            and predictions["kind"] == "v4_project_complete_track_subset_predictions_v1"
            and lock["kind"] == "v4_project_complete_track_subset_prediction_lock_v1"
            and lock["locked"] is True and lock["truth_accessed"] is False,
            "Unexpected or unlocked subset prediction artifacts")
    require(file_sha(OUT / "registration.json") == lock["registration_sha256"]
            and file_sha(OUT / "predictions.json") == lock["predictions_sha256"]
            and source_receipt() == registration["source_sha256"],
            "Subset prediction lock or source receipt changed")
    _, _, _, parents, rows = _verified_inputs()
    roster = [{"run": row["run"], "opaque_id": row["opaque_id"]} for row in rows]
    require(predictions["roster"] == registration["roster"] == lock["roster"] == roster
            and len(predictions["rows"]) == lock["terminal_rows"] == len(rows) == 80,
            "Subset prediction roster differs from the frozen source roster")
    frozen = {(r["run"], r["opaque_id"]): r for r in predictions["rows"]}
    require(len(frozen) == 80, "Duplicate subset prediction rows")
    prepared = []
    for row in rows:
        p = row["_prepared"]
        fr = frozen[(row["run"], row["opaque_id"])]
        spec = _candidate_spec(row, parents)
        require(fr["baseline_tracking_sha256"] == p["baseline_tracking_sha256"]
                and fr["candidate_tracking_sha256"] == spec["tracking_sha256"]
                and fr["candidate_batch_sha256"] == spec["decision"].get("raw_batch_sha256")
                and fr["candidate_decision"] == spec["decision"]
                and fr["subset_receipt"] == spec["subset_receipt"],
                f"Subset/admission replay differs from lock: {row['run']}/{row['opaque_id']}")
        source = fr["prediction_source"]
        if source == "new_equal_size_subset_solver":
            prediction = fr["new_prediction"]
            require(spec["batch"] is not None and spec["decision"].get("admitted")
                    and prediction is not None and prediction["input_hash"] == spec["batch"].input_hash
                    and object_sha(prediction) == fr["prediction_sha256"],
                    f"New subset prediction is not bound to locked input: {row['opaque_id']}")
        elif source == "reused_locked_baseline_identical_input":
            prediction = p["result"]["prediction"]
            require(prediction is not None and object_sha(prediction) == fr["prediction_sha256"],
                    f"Reused baseline prediction differs: {row['opaque_id']}")
        elif source == "identical_baseline_input_without_prediction":
            prediction = None
            require(fr["prediction_sha256"] is None and spec["decision"].get("admitted"),
                    f"Invalid no-prediction baseline receipt: {row['opaque_id']}")
        elif source == "refused":
            prediction = None
            require(not spec["decision"].get("admitted") and fr["prediction_sha256"] is None,
                    f"Refused subset unexpectedly has a prediction: {row['opaque_id']}")
        else:
            raise ValueError(f"Unknown subset prediction source: {source}")
        prepared.append((row, spec, fr, prediction))

    scored_rows, truth_hashes = [], {}
    original_eval = {run_id: parents[run_id]["evaluation"] for run_id in parent_exp.PARENT_RUNS}
    with parent_exp.threadpool_limits(limits=1):
        parent_exp.assert_single_thread()
        for row, spec, fr, prediction in prepared:
            run_id, scene_id = row["run"], row["opaque_id"]
            p = row["_prepared"]
            truth, hashes = parent_exp.load_truth(run_id, scene_id)
            truth_hashes.update({f"{run_id}/{name}": digest for name, digest in hashes.items()})
            baseline_score = parent_exp.score_one(
                p["baseline_tracking"], p["baseline_decision"], p["result"]["prediction"], truth)
            candidate_score = parent_exp.score_one(
                spec["tracking"], spec["decision"], prediction, truth)
            expected = next(r for r in original_eval[run_id]["rows"]["UF"]
                            if r["opaque_id"] == scene_id)["score"]
            require(parent_exp.score_projection(baseline_score) == expected,
                    f"Baseline score replay differs from parent: {run_id}/{scene_id}")
            scored_rows.append({
                "run": run_id, "opaque_id": scene_id,
                "prediction_source": fr["prediction_source"],
                "subset_receipt": spec["subset_receipt"],
                "baseline_admitted": p["baseline_decision"]["admitted"],
                "candidate_admitted": spec["decision"].get("admitted", False),
                "baseline": parent_exp.score_projection(baseline_score),
                "candidate": parent_exp.score_projection(candidate_score),
            })
            print(json.dumps({"scored": len(scored_rows), "total": 80,
                              "run": run_id, "scene": scene_id,
                              "candidate": parent_exp.score_projection(candidate_score).get("edges")},
                             ensure_ascii=False), flush=True)
    groups = {}
    for run_id in parent_exp.PARENT_RUNS:
        subset = [r for r in scored_rows if r["run"] == run_id]
        groups[run_id] = {arm: parent_exp.aggregate(subset, arm) for arm in ("baseline", "candidate")}
    pooled = {arm: parent_exp.aggregate(scored_rows, arm) for arm in ("baseline", "candidate")}
    changed = [r for r in scored_rows if r["baseline"] != r["candidate"]]
    evaluation = {
        "kind": "v4_project_complete_track_subset_development_evaluation_v1",
        "run_id": RUN_ID,
        "scope": "locked equal-size complete-track subset predictions scored only on the previously used 80-scene development roster",
        "registration_sha256": file_sha(OUT / "registration.json"),
        "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
        "metric_protocol": parent_exp.metrics.evaluation_configuration(),
        "truth_archives_opened": len(truth_hashes),
        "truth_archives_sha256": truth_hashes,
        "rows": scored_rows,
        "by_parent_run": groups,
        "pooled_descriptive_only": pooled,
        "changed_scene_count": len(changed),
        "changed_scenes": [{"run": r["run"], "opaque_id": r["opaque_id"],
                            "baseline": r["baseline"], "candidate": r["candidate"]}
                           for r in changed],
        "formal_test_data_accessed": False,
        "formal_results_modified": False,
    }
    write_json_new(OUT / "evaluation.json", evaluation)
    eval_lock = {
        "kind": "v4_project_complete_track_subset_evaluation_lock_v1",
        "registration_sha256": evaluation["registration_sha256"],
        "prediction_lock_sha256": evaluation["prediction_lock_sha256"],
        "evaluation_sha256": file_sha(OUT / "evaluation.json"),
        "truth_archives_opened": len(truth_hashes),
        "formal_test_data_accessed": False,
        "locked": True,
    }
    write_json_new(OUT / "evaluation_lock.json", eval_lock)
    print(json.dumps({"run_dir": str(OUT), "pooled": pooled,
                      "changed_scenes": len(changed),
                      "evaluation_sha256": eval_lock["evaluation_sha256"],
                      "formal_test_data_accessed": False},
                     ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "generate", "score"))
    mode = parser.parse_args().mode
    if mode == "screen":
        screen()
    elif mode == "generate":
        generate()
    else:
        score()


if __name__ == "__main__":
    main()
