"""Validate the development-selected subset q gate on two unopened V4 dev batches.

Generation reads public images only, runs the frozen F0/double-fit/tracking and
uniform-refit path, and locks every baseline/gated prediction before scoring.
"""

from collections import Counter
from copy import deepcopy
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "dualstar_assoc")]

import numpy as np
from threadpoolctl import threadpool_limits

import run_v4_project_transition_covariance_dev_20261204 as parent_exp
import run_v4_project_complete_track_subset_dev_20261204 as subset_exp
import v4_cu_f0_doublefit_full_tracking_worker_20261124 as full_worker
import v4_cu_f0_doublefit_worker_20261124 as doublefit_worker
import v4_f0_track_worker as frontend
from dualstar.baselines import g0_v4_uniform_refit as uniform
from dualstar.evaluation import v4_candidate_metrics as metrics
from dualstar.io.v4_reader import read_public_sequence
from dualstar.io.v4_tracklets import adapt_result
from dualstar.io.v4_candidate import admit_candidate


RUN_ID = "20261204_v4_project_subset_q_gate_validation_v1"
OUT = ROOT / "runs" / RUN_ID
BATCHES = ("20261124_v4_fresh_dev_cl_v1", "20261124_v4_fresh_dev_cu_v1")
BASELINE_RUNS = ("20261126_v4_fullwindow_refit_v1", "20261126_v4_uf_stratified_v1")
EXCLUDED_SCENES = {
    "20261124_v4_fresh_dev_cl_v1": {
        "S5481": "Used for a prior public-image tracking smoke check; excluded from this validation roster."
    }
}
Q_MAX = 10.0
THRESHOLD = 5.0
WORKERS = 4
TOY = ROOT / "scripts" / doublefit_worker.TOY_FILENAME
_WORKER_JOB = None
_WORKER_MODEL = None
_WORKER_THREAD_LIMITER = None

SOURCE_FILES = (
    "scripts/run_v4_project_subset_q_gate_validation_20261204.py",
    "scripts/run_v4_project_complete_track_subset_dev_20261204.py",
    "scripts/run_v4_project_transition_covariance_dev_20261204.py",
    "scripts/v4_f0_track_worker.py",
    "scripts/v4_f0_worker.py",
    "scripts/v4_cu_f0_doublefit_full_tracking_worker_20261124.py",
    "scripts/v4_cu_f0_doublefit_tracking_worker_20261124.py",
    "scripts/v4_cu_f0_doublefit_worker_20261124.py",
    "scripts/v4_cu_f0_doublefit_localization_20261124.py",
    "scripts/probe_v4_cu_f0_psf_toy_20261124.py",
    "dualstar_assoc/dualstar/f0.py",
    "dualstar_assoc/dualstar/f0_tracking.py",
    "dualstar_assoc/dualstar/io/v4_reader.py",
    "dualstar_assoc/dualstar/io/v4_candidate.py",
    "dualstar_assoc/dualstar/io/v4_tracklets.py",
    "dualstar_assoc/dualstar/baselines/g0_v4.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_rank.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py",
    "dualstar_assoc/dualstar/geometry/essential.py",
    "dualstar_assoc/dualstar/geometry/objective_v2.py",
    "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
    "runs/20261126_v4_fullwindow_refit_v1/predictions/UF_job.json",
    "runs/20261126_v4_uf_stratified_v1/predictions/UF_job.json",
    *(f"runs/{batch}/{name}" for batch in BATCHES for name in
      ("registration.json", "generation_receipt.json")),
    *(f"data/v4_fresh_dev/{batch}/{name}" for batch in BATCHES for name in
      ("public_roster.json", "anonymous_manifest.json")),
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
    return sha256(parent_exp.canonical_json(value)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json_idempotent(path, value):
    path = Path(path)
    if path.exists():
        require(file_sha(path) == document_file_sha(value),
                f"Existing generated artifact differs from the frozen result: {path}")
        return
    write_json_new(path, value)


def document_file_sha(value):
    content = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                          allow_nan=False) + "\n").encode("utf-8")
    return sha256(content).hexdigest()


def source_receipt():
    return {name: file_sha(ROOT / name) for name in SOURCE_FILES}


def _unopened_roster(batch):
    run_root = ROOT / "runs" / batch
    data_root = ROOT / "data" / "v4_fresh_dev" / batch
    registration = read_json(run_root / "registration.json")
    receipt = read_json(run_root / "generation_receipt.json")
    roster_rows = read_json(data_root / "public_roster.json")
    manifest = read_json(data_root / "anonymous_manifest.json")
    require(registration["contract"]["batch_id"] == batch
            and registration["contract"]["scope"] == "synthetic_control_development_only"
            and registration["contract"]["release_authorized"] is False
            and registration["contract"]["scoring_authorized"] is False
            and receipt["batch_id"] == batch
            and receipt["status"] == "FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED"
            and receipt["formal_payload_scores_or_key_mounted"] is False,
            f"Unexpected generation state for {batch}")
    access_files = [p for p in run_root.rglob("*.json") if "label_access" in p.parts]
    score_files = [p for p in run_root.rglob("*.json")
                   if p.name in ("evaluation.json", "initial_evaluation.json")]
    require(not access_files and not score_files,
            f"Refusing validation on a previously opened/scored cohort: {batch}")
    require(isinstance(roster_rows, list) and len(roster_rows) == 32,
            f"Invalid public roster for {batch}")
    roster = [row if isinstance(row, str) else row.get("opaque_id") for row in roster_rows]
    require(all(isinstance(sid, str) for sid in roster) and len(set(roster)) == 32,
            f"Invalid opaque IDs in public roster for {batch}")
    expected_files = {f"anonymous_stage/{sid}/algorithm_input/{filename}"
                      for sid in roster for filename in ("A.npz", "B.npz", "camera.json")}
    require(set(manifest) == expected_files, f"Public manifest roster differs for {batch}")
    return registration, receipt, roster, manifest


def _make_registration(job, parents, batches, roster):
    roster_by_batch = {name: [row["opaque_id"] for row in roster if row["batch"] == name]
                       for name in BATCHES}
    input_hashes = {}
    for batch in BATCHES:
        manifest = batches[batch][3]
        public_root = ROOT / "data" / "v4_fresh_dev" / batch / "payload" / "anonymous_stage"
        for sid in roster_by_batch[batch]:
            for filename in ("A.npz", "B.npz", "camera.json"):
                manifest_key = f"anonymous_stage/{sid}/algorithm_input/{filename}"
                digest = manifest[manifest_key]
                path = public_root / sid / "algorithm_input" / filename
                require(file_sha(path) == digest,
                        f"Public input hash differs before registration: {batch}/{sid}/{filename}")
                input_hashes[f"{batch}/{sid}/{filename}"] = digest

    return {
        "kind": "v4_project_subset_q_gate_independent_development_validation_v1",
        "run_id": RUN_ID,
        "date": "2026-12-04",
        "role": "independent_development_validation_of_dev_selected_rule",
        "scope": "63 unopened synthetic-control development scenes from the CL and CU batches",
        "batches": {
            name: {
                "generation_registration_sha256": file_sha(ROOT / "runs" / name / "registration.json"),
                "generation_receipt_sha256": file_sha(ROOT / "runs" / name / "generation_receipt.json"),
                "source_roster_count": len(batches[name][2]),
                "validation_roster": roster_by_batch[name],
                "excluded_scene_ids": EXCLUDED_SCENES.get(name, {}),
                "public_manifest_sha256": file_sha(ROOT / "data/v4_fresh_dev" / name / "anonymous_manifest.json"),
            } for name in BATCHES
        },
        "input_sha256": input_hashes,
        "frozen_job": job,
        "baseline_parent_runs": {
            name: {"prediction_lock_sha256": parents[name]["prediction_lock_sha256"],
                   "evaluation_sha256": parents[name]["evaluation_sha256"]}
            for name in BASELINE_RUNS
        },
        "roster": roster,
        "roster_count": len(roster),
        "threshold_rule": {
            "trigger": "only for a baseline-refused batch when complete-track equal-size subset admission succeeds",
            "statistic": "objective_v2 q = J/(m-5), where m is the number of paired bearing observations",
            "q_max": Q_MAX,
            "acceptance": "accept the subset solver prediction iff state=candidate_only and q<=10.0; otherwise refuse",
            "selection_provenance": "q_max=10.0 was selected retrospectively on the separate 80-scene November 26 development screen; it is fixed here before any CL/CU prediction or label access",
            "baseline_admitted_scenes": "preserve the frozen baseline prediction unchanged; do not apply q gate",
        },
        "subset_rule": {
            "complete_tracks": "retain tracks observed at both selected exposures",
            "target_count": "min(complete tracks in A, complete tracks in B)",
            "trim_order": "window observations descending, max consecutive hits descending, anonymous track id ascending",
            "solver": uniform.METHOD,
            "score_protocol": metrics.evaluation_configuration(),
        },
        "source_sha256": source_receipt(),
        "runtime": parent_exp.runtime_receipt(),
        "threads": 1,
        "scene_workers": WORKERS,
        "formal_test_data_accessed": False,
        "truth_accessed_before_prediction_lock": False,
        "production_code_changed": False,
    }


def _baseline_job():
    parents = {run_id: parent_exp.verify_parent(run_id) for run_id in BASELINE_RUNS}
    jobs = [parents[run_id]["job"] for run_id in BASELINE_RUNS]
    require(jobs[0] == jobs[1], "Frozen parent baseline jobs do not match")
    require(parent_exp.runtime_receipt() == parents[BASELINE_RUNS[0]]["registration"]["runtime"],
            "Current numerical runtime differs from the frozen parent environment")
    return jobs[0], parents


def _process_tracking(batch, sid, job, model):
    t0 = time.monotonic()
    public_root = ROOT / "data" / "v4_fresh_dev" / batch / "payload" / "anonymous_stage"
    sequence = read_public_sequence(public_root, sid)
    t_read = time.monotonic()
    manifest = read_json(ROOT / "data" / "v4_fresh_dev" / batch / "anonymous_manifest.json")
    file_names = (f"{sid}/algorithm_input/A.npz", f"{sid}/algorithm_input/B.npz",
                  f"{sid}/algorithm_input/camera.json")
    input_hashes = {name: file_sha(public_root / name) for name in file_names}
    for name in file_names:
        require(input_hashes[name] == manifest[f"anonymous_stage/{name}"],
                f"Public input hash differs from the generation manifest: {batch}/{name}")

    windows = frontend.pair_windows(sequence, job["exposures"])
    baseline_frames = list(frontend.localize_continuous(sequence, job["exposures"], windows))
    t_localize = time.monotonic()
    inv_k = np.linalg.inv(sequence.camera.intrinsics)
    exposures = {"A": sequence.a, "B": sequence.b}
    refined_frames, attempts = [], []
    for frame in baseline_frames:
        side, index = frame["camera"], frame["frame"]
        peaks, frame_attempts = full_worker.refit_frame(
            exposures[side].images[index], frame["peaks"], inv_k, model)
        refined_frames.append({**frame, "peaks": peaks})
        attempts.append({"camera": side, "frame": index, "attempts": frame_attempts})
    t_refit = time.monotonic()
    variants = frontend.track_windows(refined_frames, windows, job)
    t_track = time.monotonic()
    tracking = {"opaque_id": sid, "frames": refined_frames, "variants": variants, "windows": windows}
    require(len(variants) == 1 and variants[0]["threshold"] == THRESHOLD,
            f"Unexpected frozen tracker variant for {batch}/{sid}")
    timings = {"read_s": t_read - t0, "localize_s": t_localize - t_read,
               "doublefit_s": t_refit - t_localize, "track_s": t_track - t_refit,
               "total_s": t_track - t0}
    return sequence.camera, tracking, object_sha(tracking), input_hashes, attempts, timings


def _prepare_row(batch, sid, job, model):
    camera, tracking, tracking_sha, input_hashes, attempts, timings = _process_tracking(batch, sid, job, model)
    [view] = adapt_result(tracking, camera, job["adapter"], tracking_sha)
    baseline_batch, baseline_decision = admit_candidate(view, scene_id=sid, tracking_sha256=tracking_sha)

    subset_receipt = None
    raw_candidate_batch = baseline_batch
    raw_candidate_decision = baseline_decision
    if not baseline_decision["admitted"]:
        raw_candidate_batch, subset_decision, subset_receipt = subset_exp._subset_raw_view(
            view, tracking, sid, tracking_sha)
        if subset_decision is not None:
            raw_candidate_decision = subset_decision

    baseline_prediction = None
    candidate_prediction = None
    baseline_source = "refused"
    candidate_source = "refused"
    if baseline_decision["admitted"]:
        require(baseline_batch is not None, f"Baseline admitted without a batch: {batch}/{sid}")
        budget = min(float(job["solver"]["budget_s"]),
                     float(job["outer_budget_s"] - job["solver_reserve_s"]))
        baseline_prediction = uniform.solve(baseline_batch, deadline=time.monotonic() + budget)
        require(baseline_prediction["input_hash"] == baseline_batch.input_hash
                and baseline_prediction["method"] == uniform.METHOD,
                f"Baseline prediction binding differs: {batch}/{sid}")
        baseline_source = "new_frozen_baseline_solver"
        candidate_prediction = baseline_prediction
        candidate_source = "unchanged_admitted_baseline"
        effective_candidate_decision = baseline_decision
        q_gate = {"applied": False, "accepted": True, "reason": "BASELINE_ALREADY_ADMITTED",
                  "q": baseline_prediction.get("q")}
    elif raw_candidate_decision.get("admitted"):
        require(raw_candidate_batch is not None, f"Subset admitted without a batch: {batch}/{sid}")
        budget = min(float(job["solver"]["budget_s"]),
                     float(job["outer_budget_s"] - job["solver_reserve_s"]))
        candidate_prediction = uniform.solve(raw_candidate_batch, deadline=time.monotonic() + budget)
        require(candidate_prediction["input_hash"] == raw_candidate_batch.input_hash
                and candidate_prediction["method"] == uniform.METHOD,
                f"Subset prediction binding differs: {batch}/{sid}")
        q = candidate_prediction.get("q")
        accepted = (candidate_prediction.get("state") == "candidate_only"
                    and q is not None and float(q) <= Q_MAX)
        q_gate = {"applied": True, "q": q, "q_max": Q_MAX, "accepted": accepted,
                  "reason": "Q_WITHIN_LIMIT" if accepted else "Q_ABOVE_LIMIT_OR_NO_CANDIDATE"}
        raw_candidate_decision = deepcopy(raw_candidate_decision)
        effective_candidate_decision = deepcopy(raw_candidate_decision)
        if accepted:
            candidate_source = "accepted_equal_size_subset_q_gate"
        else:
            effective_candidate_decision["admitted"] = False
            effective_candidate_decision["reasons"] = list(effective_candidate_decision.get("reasons", [])) + [
                "Q_GATE_REJECTED"]
            candidate_prediction = None
            candidate_source = "q_gate_refusal"
    else:
        q_gate = {"applied": False, "q": None, "q_max": Q_MAX, "accepted": False,
                  "reason": "NO_STRUCTURALLY_ADMITTED_SUBSET"}
        effective_candidate_decision = deepcopy(raw_candidate_decision)
        candidate_prediction = None

    require(not candidate_prediction or effective_candidate_decision["admitted"],
            f"Candidate association exists after effective refusal: {batch}/{sid}")
    return {
        "batch": batch,
        "opaque_id": sid,
        "tracking": tracking,
        "tracking_sha256": tracking_sha,
        "tracking_attempts_sha256": object_sha(attempts),
        "input_sha256": input_hashes,
        "timings": timings,
        "baseline_decision": baseline_decision,
        "baseline_batch_sha256": baseline_decision.get("raw_batch_sha256"),
        "baseline_prediction": baseline_prediction,
        "baseline_prediction_source": baseline_source,
        "raw_candidate_decision": raw_candidate_decision,
        "effective_candidate_decision": effective_candidate_decision,
        "candidate_batch_sha256": (raw_candidate_decision.get("raw_batch_sha256")
                                   if raw_candidate_decision else None),
        "candidate_prediction": candidate_prediction,
        "candidate_prediction_source": candidate_source,
        "subset_receipt": subset_receipt,
        "q_gate": q_gate,
        "doublefit_attempts": attempts,
    }


def _worker_init(job):
    global _WORKER_JOB, _WORKER_MODEL, _WORKER_THREAD_LIMITER
    import cv2 as worker_cv2
    from types import SimpleNamespace
    _WORKER_THREAD_LIMITER = threadpool_limits(limits=1)
    _WORKER_THREAD_LIMITER.__enter__()
    worker_cv2.setNumThreads(1)
    require(worker_cv2.getNumThreads() == 1, "Worker OpenCV thread limit differs")
    parent_exp.assert_single_thread()
    fn = full_worker._fit_from_frozen_source(TOY)
    _WORKER_JOB = job
    _WORKER_MODEL = SimpleNamespace(**fn.__globals__)


def _prepare_row_process(item):
    require(_WORKER_JOB is not None and _WORKER_MODEL is not None,
            "Scene worker was not initialized")
    return _prepare_row(item["batch"], item["opaque_id"], _WORKER_JOB, _WORKER_MODEL)


def _smoke_tracking_process(item):
    require(_WORKER_JOB is not None and _WORKER_MODEL is not None,
            "Smoke worker was not initialized")
    camera, tracking, tracking_sha, inputs, attempts, timings = _process_tracking(
        item["batch"], item["opaque_id"], _WORKER_JOB, _WORKER_MODEL)
    return {"batch": item["batch"], "opaque_id": item["opaque_id"],
            "tracking_sha256": tracking_sha, "timings": timings,
            "frame_count": len(tracking["frames"]),
            "track_counts": {side: len(tracking["variants"][0]["tracking"][side]["tracks"])
                             for side in ("A", "B")}}


def smoke():
    job, _ = _baseline_job()
    item = {"batch": "20261123_v4_fresh_dev_v1", "opaque_id": "S1379"}
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init, initargs=(job,)) as pool:
        result = pool.submit(_smoke_tracking_process, item).result()
    print(json.dumps({"status": "PUBLIC_PIPELINE_SMOKE_PASS", **result},
                     ensure_ascii=False, indent=2), flush=True)


def _prediction_payload(row):
    return {"batch": row["batch"], "opaque_id": row["opaque_id"],
            "baseline": row["baseline_prediction"], "candidate": row["candidate_prediction"],
            "doublefit_attempts": row["doublefit_attempts"]}


def _save_scene_artifacts(index, row):
    tracking_path = f"tracking/{index:03d}.json"
    prediction_path = f"predictions/{index:03d}.json"
    tracking_doc = {"batch": row["batch"], "opaque_id": row["opaque_id"],
                    "tracking": row["tracking"], "tracking_sha256": row["tracking_sha256"],
                    "input_sha256": row["input_sha256"]}
    prediction_doc = _prediction_payload(row)
    write_json_idempotent(OUT / tracking_path, tracking_doc)
    write_json_idempotent(OUT / prediction_path, prediction_doc)
    tracking_ref = {"path": tracking_path, "sha256": file_sha(OUT / tracking_path),
                    "object_sha256": object_sha(tracking_doc)}
    prediction_ref = {"path": prediction_path, "sha256": file_sha(OUT / prediction_path),
                      "object_sha256": object_sha(prediction_doc)}
    locked_row = {key: value for key, value in row.items()
                  if key not in ("tracking", "baseline_prediction", "candidate_prediction",
                                 "doublefit_attempts")}
    return {"row": locked_row, "tracking_artifact": tracking_ref,
            "prediction_artifact": prediction_ref}


def _validate_progress_entry(entry, index, roster_item, registration):
    row = entry["row"]
    require({key: row[key] for key in ("batch", "opaque_id")} == roster_item,
            f"Progress row does not match preregistered roster at position {index}")
    tracking_ref, prediction_ref = entry["tracking_artifact"], entry["prediction_artifact"]
    require(tracking_ref["path"] == f"tracking/{index:03d}.json"
            and prediction_ref["path"] == f"predictions/{index:03d}.json",
            f"Progress artifact paths differ at position {index}")
    tracking_path, prediction_path = OUT / tracking_ref["path"], OUT / prediction_ref["path"]
    tracking_doc, prediction_doc = read_json(tracking_path), read_json(prediction_path)
    require(file_sha(tracking_path) == tracking_ref["sha256"]
            and object_sha(tracking_doc) == tracking_ref["object_sha256"]
            and file_sha(prediction_path) == prediction_ref["sha256"]
            and object_sha(prediction_doc) == prediction_ref["object_sha256"],
            f"Previously completed scene artifact changed: {roster_item}")
    require(tracking_doc["batch"] == roster_item["batch"]
            and tracking_doc["opaque_id"] == roster_item["opaque_id"]
            and prediction_doc["batch"] == roster_item["batch"]
            and prediction_doc["opaque_id"] == roster_item["opaque_id"]
            and object_sha(tracking_doc["tracking"]) == row["tracking_sha256"]
            and object_sha(prediction_doc["doublefit_attempts"]) == row["tracking_attempts_sha256"],
            f"Previously completed scene binding differs: {roster_item}")
    sid = roster_item["opaque_id"]
    expected_inputs = {
        f"{sid}/algorithm_input/{filename}":
            registration["input_sha256"][f"{roster_item['batch']}/{sid}/{filename}"]
        for filename in ("A.npz", "B.npz", "camera.json")
    }
    require(tracking_doc["input_sha256"] == expected_inputs,
            f"Previously completed scene input binding differs: {roster_item}")
    require((prediction_doc["baseline"] is None) == (not row["baseline_decision"]["admitted"])
            and (prediction_doc["candidate"] is None) == (not row["effective_candidate_decision"]["admitted"]),
            f"Prediction presence differs from locked admission decisions: {roster_item}")
    for arm, batch_key in (("baseline", "baseline_batch_sha256"),
                           ("candidate", "candidate_batch_sha256")):
        prediction = prediction_doc[arm]
        if prediction is not None:
            require(prediction["input_hash"] == row[batch_key]
                    and prediction["method"] == uniform.METHOD,
                    f"Prediction solver input binding differs: {roster_item}/{arm}")


def _load_progress(reg_sha, registration):
    path = OUT / "generation_progress.json"
    if not path.exists():
        return {}
    progress = read_json(path)
    require(progress["registration_sha256"] == reg_sha,
            "Generation progress belongs to a different preregistration")
    roster = registration["roster"]
    index_by_key = {(item["batch"], item["opaque_id"]): index
                    for index, item in enumerate(roster, 1)}
    entries = {}
    for entry in progress["completed"]:
        row = entry["row"]
        key = (row["batch"], row["opaque_id"])
        require(key in index_by_key and key not in entries,
                f"Unknown or duplicate scene in generation progress: {key}")
        _validate_progress_entry(entry, index_by_key[key], roster[index_by_key[key] - 1], registration)
        entries[key] = entry
    require(progress["completed_scene_count"] == len(entries),
            "Generation progress count differs from its scene records")
    return entries


def _count_progress(entries, roster):
    counts = Counter()
    for item in roster:
        entry = entries.get((item["batch"], item["opaque_id"]))
        if entry is None:
            continue
        row = entry["row"]
        counts["baseline_admitted" if row["baseline_decision"]["admitted"] else "baseline_refused"] += 1
        counts["candidate_admitted" if row["effective_candidate_decision"]["admitted"] else "candidate_refused"] += 1
        counts["q_gate_applied" if row["q_gate"]["applied"] else "q_gate_not_applied"] += 1
        counts[row["candidate_prediction_source"]] += 1
    return dict(counts)


def generate():
    job, parents = _baseline_job()
    batches = {name: _unopened_roster(name) for name in BATCHES}
    roster = []
    for batch in BATCHES:
        source_roster = batches[batch][2]
        excluded = EXCLUDED_SCENES.get(batch, {})
        require(set(excluded).issubset(source_roster),
                f"Declared excluded scene is absent from source roster: {batch}")
        roster.extend({"batch": batch, "opaque_id": sid} for sid in source_roster if sid not in excluded)
    require(len(roster) == len({(row["batch"], row["opaque_id"]) for row in roster}) == 63,
            "Validation roster is incomplete or duplicated")
    ids = [row["opaque_id"] for row in roster]
    require(len(ids) == len(set(ids)), "Opaque scene IDs overlap between CL and CU batches")
    require([sum(row["batch"] == batch for row in roster) for batch in BATCHES] == [31, 32],
            "Expected 31 CL and 32 CU validation scenes after the declared smoke exclusion")

    registration = _make_registration(job, parents, batches, roster)
    if OUT.exists():
        reg_path = OUT / "registration.json"
        require(reg_path.exists(), f"Run directory exists without a preregistration: {OUT}")
        require(file_sha(reg_path) == document_file_sha(registration),
                "Existing preregistration differs from the current frozen protocol")
        require(not (OUT / "label_access").exists()
                and not (OUT / "evaluation.json").exists(),
                "This run has already opened labels or produced scores")
        if (OUT / "prediction_lock.json").exists():
            verify_prediction_lock()
            print(json.dumps({"status": "PREDICTIONS_ALREADY_LOCKED", "run_id": RUN_ID}, indent=2))
            return
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        write_json_new(OUT / "registration.json", registration)

    reg_sha = file_sha(OUT / "registration.json")
    entries = _load_progress(reg_sha, registration)
    missing = [item for item in roster if (item["batch"], item["opaque_id"]) not in entries]
    started = time.monotonic()
    with threadpool_limits(limits=1):
        cv2.setNumThreads(1)
        require(cv2.getNumThreads() == 1, "OpenCV did not accept the single-thread limit")
        parent_exp.assert_single_thread()
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_worker_init, initargs=(job,)) as pool:
            pending = {}
            next_item = 0
            while next_item < len(missing) or pending:
                while next_item < len(missing) and len(pending) < WORKERS:
                    item = missing[next_item]
                    pending[pool.submit(_prepare_row_process, item)] = item
                    next_item += 1
                completed, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                for future in completed:
                    item = pending.pop(future)
                    row = future.result()
                    index = next(i for i, candidate in enumerate(roster, 1) if candidate == item)
                    entry = _save_scene_artifacts(index, row)
                    _validate_progress_entry(entry, index, item, registration)
                    key = (item["batch"], item["opaque_id"])
                    entries[key] = entry
                    progress_rows = [entries[(scene["batch"], scene["opaque_id"])]
                                     for scene in roster
                                     if (scene["batch"], scene["opaque_id"]) in entries]
                    write_json_atomic(OUT / "generation_progress.json", {
                        "registration_sha256": reg_sha,
                        "completed_scene_count": len(entries),
                        "completed": progress_rows,
                    })
                    done = len(entries)
                    if done % 4 == 0 or done == len(roster):
                        print(json.dumps({"processed": done, "total": len(roster),
                                          "counts": _count_progress(entries, roster),
                                          "elapsed_s_this_invocation": round(time.monotonic() - started, 1)},
                                         ensure_ascii=False), flush=True)
                    del row, entry, future

    ordered_entries = [entries[(item["batch"], item["opaque_id"])] for item in roster]
    tracking_refs = [entry["tracking_artifact"] for entry in ordered_entries]
    prediction_refs = [entry["prediction_artifact"] for entry in ordered_entries]
    locked_rows = [{**entry["row"], "tracking_artifact": entry["tracking_artifact"],
                    "prediction_artifact": entry["prediction_artifact"]}
                   for entry in ordered_entries]
    predictions = {"kind": "v4_project_subset_q_gate_validation_predictions_v1",
                   "registration_sha256": reg_sha,
                   "roster": registration["roster"], "rows": locked_rows}
    write_json_idempotent(OUT / "predictions.json", predictions)
    counts = _count_progress(entries, roster)
    receipt = {
        "kind": "v4_project_subset_q_gate_validation_generation_receipt_v1",
        "run_id": RUN_ID,
        "registration_sha256": reg_sha,
        "predictions_sha256": file_sha(OUT / "predictions.json"),
        "roster_count": len(roster),
        "counts": counts,
        "tracking_artifacts": tracking_refs,
        "prediction_artifacts": prediction_refs,
        "scene_processing_time_sum_s": round(sum(
            entry["row"]["timings"]["total_s"] for entry in ordered_entries), 3),
        "truth_accessed": False,
        "formal_test_data_accessed": False,
    }
    write_json_idempotent(OUT / "generation_receipt.json", receipt)
    prediction_lock = {
        "kind": "v4_project_subset_q_gate_validation_prediction_lock_v1",
        "registration_sha256": reg_sha,
        "generation_receipt_sha256": file_sha(OUT / "generation_receipt.json"),
        "predictions_sha256": file_sha(OUT / "predictions.json"),
        "tracking_artifacts": tracking_refs,
        "prediction_artifacts": prediction_refs,
        "terminal_rows": len(locked_rows),
        "locked": True,
        "truth_accessed": False,
        "formal_test_data_accessed": False,
    }
    write_json_idempotent(OUT / "prediction_lock.json", prediction_lock)
    print(json.dumps({"status": "PREDICTIONS_LOCKED", "run_id": RUN_ID,
                      "registration_sha256": reg_sha,
                      "predictions_sha256": prediction_lock["predictions_sha256"],
                      "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
                      "counts": counts, "elapsed_s_this_invocation": round(time.monotonic() - started, 1)},
                     ensure_ascii=False, indent=2), flush=True)


def verify_prediction_lock():
    reg_path, predictions_path, lock_path, receipt_path = (OUT / name for name in
        ("registration.json", "predictions.json", "prediction_lock.json", "generation_receipt.json"))
    reg, predictions, lock, receipt = map(read_json, (reg_path, predictions_path, lock_path, receipt_path))
    require(reg["run_id"] == RUN_ID and reg["source_sha256"] == source_receipt()
            and predictions["registration_sha256"] == file_sha(reg_path)
            and lock["registration_sha256"] == file_sha(reg_path)
            and lock["generation_receipt_sha256"] == file_sha(receipt_path)
            and receipt["registration_sha256"] == file_sha(reg_path)
            and receipt["predictions_sha256"] == file_sha(predictions_path)
            and lock["predictions_sha256"] == file_sha(predictions_path)
            and lock["tracking_artifacts"] == receipt["tracking_artifacts"]
            and lock["prediction_artifacts"] == receipt["prediction_artifacts"]
            and lock["locked"] is True and lock["truth_accessed"] is False
            and lock["formal_test_data_accessed"] is False
            and receipt["truth_accessed"] is False
            and receipt["formal_test_data_accessed"] is False
            and receipt["run_id"] == RUN_ID,
            "Prediction lock, generation receipt, or frozen source receipt differs")
    roster = reg["roster"]
    count = len(roster)
    require(reg["roster_count"] == count == lock["terminal_rows"] == receipt["roster_count"] == 63
            and predictions["roster"] == roster and len(predictions["rows"]) == count
            and len(receipt["tracking_artifacts"]) == len(receipt["prediction_artifacts"]) == count,
            "Locked validation roster differs")
    require(all({"batch": row["batch"], "opaque_id": row["opaque_id"]} == item
                for item, row in zip(roster, predictions["rows"])),
            "Prediction rows are out of preregistered roster order")
    prepared = []
    for index, (roster_item, row) in enumerate(zip(roster, predictions["rows"]), 1):
        tracking_ref = row["tracking_artifact"]
        prediction_ref = row["prediction_artifact"]
        require(tracking_ref == receipt["tracking_artifacts"][index - 1]
                and prediction_ref == receipt["prediction_artifacts"][index - 1],
                f"Prediction row artifact references differ from the immutable receipt: {roster_item}")
        row_without_refs = {key: value for key, value in row.items()
                            if key not in ("tracking_artifact", "prediction_artifact")}
        entry = {"row": row_without_refs, "tracking_artifact": tracking_ref,
                 "prediction_artifact": prediction_ref}
        _validate_progress_entry(entry, index, roster_item, reg)
        tracking_doc = read_json(OUT / tracking_ref["path"])
        prediction_doc = read_json(OUT / prediction_ref["path"])
        prepared.append({**row_without_refs, "tracking": tracking_doc["tracking"], **prediction_doc})
    require(receipt["counts"] == _count_progress(
        { (row["batch"], row["opaque_id"]): {"row": row} for row in predictions["rows"] }, roster),
        "Generation receipt counts do not match locked rows")
    return reg, predictions, lock, prepared


def _load_truth(batch, sid, ordinal, phase="score"):
    directory = ROOT / "data" / "v4_fresh_dev" / batch / "payload" / "private_truth" / sid
    truth, hashes = {}, {}
    for side in ("A", "B"):
        path = directory / f"{side}_truth.npz"
        access_root = OUT / "label_access" / phase
        access_base = f"{ordinal:03d}_{side}"
        access_context = {
            "phase": phase,
            "batch": batch,
            "opaque_id": sid,
            "archive": path.relative_to(ROOT).as_posix(),
        }
        write_json_idempotent(access_root / f"{access_base}_started.json", {
            **access_context, "status": "ACCESS_STARTED",
        })
        digest = file_sha(path)
        hashes[f"{sid}/{side}_truth.npz"] = digest
        with np.load(path, allow_pickle=False) as archive:
            truth[side] = metrics.truth_camera({key: archive[key] for key in metrics.FIELDS})
        write_json_idempotent(access_root / f"{access_base}_accessed.json", {
            **access_context,
            "status": "ACCESS_COMPLETED",
            "sha256": digest,
            "access_reason": ("score_frozen_independent_development_predictions"
                              if phase == "score" else "replay_locked_score_for_independent_verification"),
        })
    return truth, hashes


def _score_one(tracking, decision, prediction, truth):
    variant = tracking["variants"][0]
    tracks = {side: variant["tracking"][side]["tracks"] for side in ("A", "B")}
    frozen_ids = {side: [track["track_id"] for track in tracks[side]] for side in ("A", "B")}
    return metrics.score_scene(frames=tracking["frames"], tracks=tracks,
                               selected_exposures=decision.get("selected_exposures", []),
                               truth=truth, threshold=THRESHOLD,
                               admitted=decision["admitted"], prediction=prediction,
                               frozen_ids=frozen_ids)


def score():
    registration, predictions, lock, rows = verify_prediction_lock()
    if (OUT / "evaluation_lock.json").exists():
        verify_scored()
        print(json.dumps({"status": "SCORING_ALREADY_LOCKED", "run_id": RUN_ID}, indent=2))
        return
    require(not (OUT / "label_access" / "verify_replay").exists(),
            "Score replay began before the evaluation was locked")
    scored, truth_hashes = [], {}
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        truth, hashes = _load_truth(row["batch"], row["opaque_id"], index)
        truth_hashes.update({f"{row['batch']}/{key}": value for key, value in hashes.items()})
        tracking = row["tracking"]
        baseline_score = _score_one(tracking, row["baseline_decision"], row["baseline"], truth)
        candidate_score = _score_one(tracking, row["effective_candidate_decision"], row["candidate"], truth)
        scored.append({"batch": row["batch"], "opaque_id": row["opaque_id"],
                       "baseline_admitted": row["baseline_decision"]["admitted"],
                       "candidate_admitted": row["effective_candidate_decision"]["admitted"],
                       "q_gate": row["q_gate"], "subset_receipt": row["subset_receipt"],
                       "baseline": parent_exp.score_projection(baseline_score),
                       "candidate": parent_exp.score_projection(candidate_score)})
        if index % 8 == 0 or index == len(rows):
            print(json.dumps({"scored": index, "total": len(rows),
                              "elapsed_s": round(time.monotonic() - started, 1)}, ensure_ascii=False), flush=True)

    groups = {batch: {arm: parent_exp.aggregate([r for r in scored if r["batch"] == batch], arm)
                      for arm in ("baseline", "candidate")} for batch in BATCHES}
    pooled = {arm: parent_exp.aggregate(scored, arm) for arm in ("baseline", "candidate")}
    evaluation = {
        "kind": "v4_project_subset_q_gate_independent_development_evaluation_v1",
        "run_id": RUN_ID,
        "scope": "locked predictions scored on 63 previously unopened synthetic-control development scenes",
        "registration_sha256": file_sha(OUT / "registration.json"),
        "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
        "metric_protocol": metrics.evaluation_configuration(),
        "truth_archives_opened": len(truth_hashes),
        "truth_archives_sha256": truth_hashes,
        "rows": scored,
        "by_batch": groups,
        "pooled_descriptive_only": pooled,
        "formal_test_data_accessed": False,
        "formal_results_modified": False,
        "test_set_claim": False,
    }
    write_json_idempotent(OUT / "evaluation.json", evaluation)
    evaluation_lock = {"kind": "v4_project_subset_q_gate_validation_evaluation_lock_v1",
                       "registration_sha256": file_sha(OUT / "registration.json"),
                       "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
                       "evaluation_sha256": file_sha(OUT / "evaluation.json"),
                       "truth_archives_sha256": truth_hashes,
                       "truth_archives_opened": len(truth_hashes), "locked": True}
    write_json_idempotent(OUT / "evaluation_lock.json", evaluation_lock)
    print(json.dumps({"status": "SCORING_LOCKED", "baseline": pooled["baseline"],
                      "candidate": pooled["candidate"], "by_batch": groups,
                      "evaluation_sha256": evaluation_lock["evaluation_sha256"]},
                     ensure_ascii=False, indent=2), flush=True)


def verify_scored():
    registration, _predictions, prediction_lock, frozen_rows = verify_prediction_lock()
    evaluation = read_json(OUT / "evaluation.json")
    evaluation_lock = read_json(OUT / "evaluation_lock.json")
    require(evaluation_lock["locked"] is True
            and evaluation_lock["registration_sha256"] == file_sha(OUT / "registration.json")
            and evaluation_lock["prediction_lock_sha256"] == file_sha(OUT / "prediction_lock.json")
            and evaluation_lock["evaluation_sha256"] == file_sha(OUT / "evaluation.json")
            and evaluation["prediction_lock_sha256"] == file_sha(OUT / "prediction_lock.json")
            and evaluation["registration_sha256"] == file_sha(OUT / "registration.json")
            and evaluation_lock["truth_archives_sha256"] == evaluation["truth_archives_sha256"]
            and evaluation_lock["truth_archives_opened"] == evaluation["truth_archives_opened"],
            "Evaluation seal does not bind to frozen predictions")
    rows = evaluation["rows"]
    require(len(rows) == prediction_lock["terminal_rows"] == 63
            and len(frozen_rows) == len(rows)
            and evaluation["truth_archives_opened"] == 2 * len(rows),
            "Scored validation roster is incomplete")

    expected_truth_hashes = {}
    for index, (scored_row, frozen_row) in enumerate(zip(rows, frozen_rows), 1):
        require((scored_row["batch"], scored_row["opaque_id"])
                == (frozen_row["batch"], frozen_row["opaque_id"]),
                "Scored row order differs from the frozen prediction roster")
        truth, hashes = _load_truth(frozen_row["batch"], frozen_row["opaque_id"], index,
                                    phase="verify_replay")
        expected_truth_hashes.update({f"{frozen_row['batch']}/{key}": value
                                      for key, value in hashes.items()})
        baseline_replay = parent_exp.score_projection(_score_one(
            frozen_row["tracking"], frozen_row["baseline_decision"], frozen_row["baseline"], truth))
        candidate_replay = parent_exp.score_projection(_score_one(
            frozen_row["tracking"], frozen_row["effective_candidate_decision"],
            frozen_row["candidate"], truth))
        require(scored_row["baseline"] == baseline_replay
                and scored_row["candidate"] == candidate_replay,
                f"Per-scene score replay differs: {frozen_row['batch']}/{frozen_row['opaque_id']}")
    require(expected_truth_hashes == evaluation["truth_archives_sha256"]
            and len(expected_truth_hashes) == 2 * len(rows),
            "Truth archive hashes differ from the scored evaluation")

    score_access = OUT / "label_access" / "score"
    for index, row in enumerate(rows, 1):
        for side in ("A", "B"):
            base = f"{index:03d}_{side}"
            started = read_json(score_access / f"{base}_started.json")
            accessed = read_json(score_access / f"{base}_accessed.json")
            truth_key = f"{row['batch']}/{row['opaque_id']}/{side}_truth.npz"
            require(started["status"] == "ACCESS_STARTED"
                    and accessed["status"] == "ACCESS_COMPLETED"
                    and accessed["sha256"] == evaluation["truth_archives_sha256"][truth_key],
                    f"Truth access ledger differs: {row['batch']}/{row['opaque_id']}/{side}")
    groups = {batch: {arm: parent_exp.aggregate([r for r in rows if r["batch"] == batch], arm)
                      for arm in ("baseline", "candidate")} for batch in BATCHES}
    pooled = {arm: parent_exp.aggregate(rows, arm) for arm in ("baseline", "candidate")}
    require(groups == evaluation["by_batch"] and pooled == evaluation["pooled_descriptive_only"],
            "Independent score aggregate replay differs")
    require(evaluation["formal_test_data_accessed"] is False
            and evaluation["formal_results_modified"] is False
            and evaluation["test_set_claim"] is False,
            "Invalid formal/test-set status")
    print(json.dumps({"status": "PASS", "rows": len(rows), "by_batch": groups,
                      "pooled_descriptive_only": pooled,
                      "evaluation_sha256": file_sha(OUT / "evaluation.json")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "generate", "score", "verify"))
    mode = parser.parse_args().mode
    if mode == "smoke":
        smoke()
    elif mode == "generate":
        generate()
    elif mode == "score":
        score()
    else:
        verify_scored()
