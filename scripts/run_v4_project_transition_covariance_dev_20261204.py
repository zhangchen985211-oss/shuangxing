"""Generate and score a locked public-development transition-covariance candidate.

Generation uses cached, already public UF tracking streams and never opens truth.
Scoring is a separate mode that refuses to run until prediction artifacts lock.
This is a development reanalysis, not a held-out or test-set confirmation.
"""

from collections import Counter
from datetime import date
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import cv2
from threadpoolctl import threadpool_info, threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "dualstar_assoc")]

import audit_v4_project_generalized_parent_mapping_20261204 as parent_audit
import dualstar.f0_tracking as tracker
from dualstar.baselines import g0_v4_uniform_refit as uniform
from dualstar.evaluation import v4_candidate_metrics as metrics
from dualstar.io.v4_candidate import admit_candidate, canonical_json
from dualstar.io.v4_reader import _camera
from dualstar.io.v4_tracklets import adapt_result
from v4_f0_track_worker import track_windows
import v4_psf_internal_covariance_conservative_path_pair_guard_20261204 as guard


RUN_ID = "20261204_v4_transition_covariance_ufdev_v1"
OUT = ROOT / "runs" / RUN_ID
PARENT_RUNS = ("20261126_v4_fullwindow_refit_v1", "20261126_v4_uf_stratified_v1")
SCREEN = ROOT / "runs/20261204_project_development_generalized_parent_mapping_screen_v3.json"
SOURCE_FILES = (
    "scripts/run_v4_project_transition_covariance_dev_20261204.py",
    "scripts/audit_v4_project_generalized_parent_mapping_20261204.py",
    "scripts/v4_psf_internal_covariance_conservative_path_pair_guard_20261204.py",
    "scripts/v4_f0_track_worker.py",
    "dualstar_assoc/dualstar/f0_tracking.py",
    "dualstar_assoc/dualstar/io/v4_candidate.py",
    "dualstar_assoc/dualstar/io/v4_reader.py",
    "dualstar_assoc/dualstar/io/v4_tracklets.py",
    "dualstar_assoc/dualstar/baselines/g0_v4.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_rank.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py",
    "dualstar_assoc/dualstar/geometry/essential.py",
    "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
)
THRESHOLD = 5.0
SCALE = 0.10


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


def runtime_receipt():
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "opencv-python-headless": version("opencv-python-headless"),
        "Pillow": version("Pillow"),
        "threadpoolctl": version("threadpoolctl"),
    }


def assert_single_thread():
    pools = threadpool_info()
    require(bool(pools) and {pool["num_threads"] for pool in pools} == {1},
            f"Expected all numerical libraries to use one thread: {pools}")


def verify_parent(run_id):
    run = ROOT / "runs" / run_id
    predictions = run / "predictions"
    reg_path = run / "prediction_registration.json"
    lock_path = predictions / "predictions_frozen.json"
    public_lock_path = predictions / "public_frozen.json"
    manifest_path = predictions / "public_manifest.json"
    job_path = predictions / "UF_job.json"
    evaluation_path = run / "evaluation.json"
    evaluation_lock_path = run / "evaluation_lock.json"
    replay_path = run / "evaluation_replay.json"

    reg, lock = read_json(reg_path), read_json(lock_path)
    public_lock, manifest = read_json(public_lock_path), read_json(manifest_path)
    job, evaluation = read_json(job_path), read_json(evaluation_path)
    evaluation_lock, replay = read_json(evaluation_lock_path), read_json(replay_path)
    reg_sha, lock_sha = file_sha(reg_path), file_sha(lock_path)
    require(reg["batch_id"] == run_id and reg["roster"] == lock["roster"],
            f"Parent registration/lock roster mismatch: {run_id}")
    require(lock["registration_sha256"] == reg_sha and lock["truth_opened"] is False,
            f"Parent prediction lock mismatch or truth opened before lock: {run_id}")
    require(public_lock["registration_sha256"] == reg_sha
            and public_lock["manifest_sha256"] == file_sha(manifest_path)
            and lock["public_frozen_sha256"] == file_sha(public_lock_path),
            f"Parent public input lock mismatch: {run_id}")
    require(job == reg["jobs"]["UF"] and job["solver"] == reg["arms"]["UF"]
            and job["solver"]["method"] == uniform.METHOD,
            f"Parent UF solver is not the frozen uniform-refit arm: {run_id}")
    expected_runtime = reg["runtime"]
    current_runtime = runtime_receipt()
    require(current_runtime == expected_runtime,
            f"Pinned runtime mismatch for {run_id}: expected {expected_runtime}, got {current_runtime}")
    for relative, expected in reg["source_sha256"].items():
        path = ROOT / relative
        require(path.is_file() and file_sha(path) == expected,
                f"Parent pinned source changed: {run_id}/{relative}")
    require(evaluation_lock["evaluation_sha256"] == file_sha(evaluation_path)
            and evaluation_lock["prediction_lock_sha256"] == lock_sha
            and replay["byte_bound_evaluation_sha256"] == file_sha(evaluation_path)
            and replay["evaluation_lock_sha256"] == file_sha(evaluation_lock_path)
            and replay["prediction_lock_sha256"] == lock_sha and replay["replayed_equal"] is True,
            f"Parent score seal/replay mismatch: {run_id}")
    require(evaluation["formal_results_modified"] is False
            and evaluation["formal_truth_permitted"] is False,
            f"Parent development run has unexpected formal/test status: {run_id}")
    tracking_hashes = {
        row["opaque_id"]: row["tracking_sha256"]
        for row in evaluation["rows"]["UF"]
    }
    require(set(tracking_hashes) == set(reg["roster"]),
            f"Parent UF tracking-hash roster differs: {run_id}")
    require(job["solver"]["method"] == "g0-v4-uniform-local-refit-v1"
            and job["solver"]["baseline_method"] == "g0-v4-rank-norm_r2-v1",
            f"Parent solver route differs from locked UF route: {run_id}")
    return {
        "run": run,
        "registration": reg,
        "registration_sha256": reg_sha,
        "lock": lock,
        "prediction_lock_sha256": lock_sha,
        "public_manifest": manifest,
        "public_manifest_sha256": file_sha(manifest_path),
        "job": job,
        "job_sha256": file_sha(job_path),
        "evaluation": evaluation,
        "evaluation_sha256": file_sha(evaluation_path),
        "evaluation_tracking_sha256": tracking_hashes,
    }


def reconstruct_candidate(parent, sid):
    run_id = parent["run"].name
    run = parent["run"]
    job = parent["job"]
    result_path = run / "predictions" / "UF" / sid / "payload" / "result.json"
    result = read_json(result_path)
    source_hashes = parent["lock"]["scene_artifacts"]["UF"][sid]
    require(file_sha(result_path) == source_hashes["payload/result.json"],
            f"Parent result changed since its lock: {run_id}/{sid}")
    require(result["arm"] == "UF" and result["opaque_id"] == result["tracking"]["opaque_id"] == sid
            and result["failure"] is None and result["job_sha256"] == parent["job_sha256"],
            f"Invalid parent result binding: {run_id}/{sid}")

    tracking = result["tracking"]
    baseline_tracking_sha = object_sha(tracking)
    require(baseline_tracking_sha == parent["evaluation_tracking_sha256"][sid],
            f"Parent UF tracking hash differs from the scored prediction receipt: {run_id}/{sid}")
    require(track_windows(tracking["frames"], tracking["windows"], job) == tracking["variants"],
            f"Baseline tracker does not replay exactly: {run_id}/{sid}")

    camera_rel = f"{sid}/algorithm_input/camera.json"
    camera_path = run / ".." / ".." / "data" / "v4_fresh_dev" / run_id / "payload" / "anonymous_stage" / camera_rel
    camera_path = camera_path.resolve()
    require(camera_path.is_file() and file_sha(camera_path) == parent["public_manifest"]["files"][camera_rel],
            f"Parent public camera differs from its lock: {run_id}/{sid}")
    camera = _camera(camera_path)
    inverse_k = np.linalg.inv(camera.intrinsics)
    configuration = tracker.TrackingConfig(**job["tracking"])

    selected_frames = {}
    camera_rows = {}
    for side in ("A", "B"):
        refined = [frame for frame in tracking["frames"] if frame["camera"] == side]
        baseline = [frame for frame in result["frontend_refit"]["baseline_frames"]
                    if frame["camera"] == side]
        sources = parent_audit._support_sources(result["frontend_refit"]["frames"], refined)
        effective, mask, receipts, local_counts = parent_audit._augment(
            baseline, refined, sources, inverse_k)
        choice = guard.track_camera_window_guard(refined, effective, THRESHOLD, configuration, tracker)
        selected_source = choice["selection_receipt"]["selected_source"]
        selected_frames[side] = effective if selected_source == "effective" else refined
        camera_rows[side] = {
            "selected_source": selected_source,
            "selection_receipt": choice["selection_receipt"],
            "transition_frame_count": sum(mask),
            "applied_peaks": local_counts["applied_peaks"],
            "nonzero_delta_peaks": local_counts["nonzero_delta_peaks"],
            "raw_effective_tracking_changed": choice["raw_effective_tracking"] != choice["refined_tracking"],
            "parent_mapping_receipt_sha256": object_sha(receipts),
        }

    candidate_frames = selected_frames["A"] + selected_frames["B"]
    candidate_variants = track_windows(candidate_frames, tracking["windows"], job)
    require(len(candidate_variants) == len(tracking["variants"]) == 1
            and candidate_variants[0]["threshold"] == THRESHOLD,
            f"Unexpected frozen tracking variant grid: {run_id}/{sid}")
    for side in ("A", "B"):
        replay = tracker.track_camera(selected_frames[side], THRESHOLD, configuration)
        require(candidate_variants[0]["tracking"][side] == replay,
                f"Combined candidate tracker differs from camera replay: {run_id}/{sid}/{side}")
    candidate_tracking = {**tracking, "frames": candidate_frames, "variants": candidate_variants}
    candidate_tracking_sha = object_sha(candidate_tracking)

    [baseline_view] = adapt_result(tracking, camera, job["adapter"], baseline_tracking_sha)
    baseline_batch, baseline_decision = admit_candidate(
        baseline_view, scene_id=sid, tracking_sha256=baseline_tracking_sha)
    require(baseline_decision == result["admission"],
            f"Baseline admission does not replay exactly: {run_id}/{sid}")

    [candidate_view] = adapt_result(candidate_tracking, camera, job["adapter"], candidate_tracking_sha)
    candidate_batch, candidate_decision = admit_candidate(
        candidate_view, scene_id=sid, tracking_sha256=candidate_tracking_sha)
    return {
        "result": result,
        "result_path": result_path,
        "result_sha256": file_sha(result_path),
        "camera_path": camera_path,
        "camera_sha256": file_sha(camera_path),
        "camera": camera,
        "baseline_tracking": tracking,
        "baseline_tracking_sha256": baseline_tracking_sha,
        "candidate_tracking": candidate_tracking,
        "candidate_tracking_sha256": candidate_tracking_sha,
        "candidate_frames_sha256": object_sha(candidate_frames),
        "candidate_variants_sha256": object_sha(candidate_variants),
        "camera_rows": camera_rows,
        "baseline_batch": baseline_batch,
        "baseline_decision": baseline_decision,
        "candidate_batch": candidate_batch,
        "candidate_decision": candidate_decision,
    }


def source_receipt():
    return {relative: file_sha(ROOT / relative) for relative in SOURCE_FILES}


def generate():
    require(not OUT.exists(), f"Refusing to overwrite existing run directory: {OUT}")
    screen = read_json(SCREEN)
    require(screen["kind"] == "project_development_generalized_parent_mapping_compatibility_screen_v3"
            and screen["scene_count"] == 80 and screen["camera_count"] == 160
            and screen["counts"]["ok"] == 160,
            "Parent covariance compatibility screen is incomplete")

    parents = {run_id: verify_parent(run_id) for run_id in PARENT_RUNS}
    common_jobs = [parents[run_id]["job"] for run_id in PARENT_RUNS]
    require(common_jobs[0] == common_jobs[1], "The two parent UF jobs are not identical")
    job = common_jobs[0]
    expected_runtime = parents[PARENT_RUNS[0]]["registration"]["runtime"]
    require(runtime_receipt() == expected_runtime,
            f"Current runtime differs from frozen development runtime: {runtime_receipt()}")

    roster = []
    parent_receipts = {}
    rows = []
    counts = Counter()
    solver_started = time.monotonic()
    with threadpool_limits(limits=1):
        assert_single_thread()
        for run_id in PARENT_RUNS:
            parent = parents[run_id]
            ids = parent["registration"]["roster"]
            require(len(ids) == len(set(ids)) and len(ids) == len(parent["lock"]["scene_artifacts"]["UF"]),
                    f"Invalid parent UF roster: {run_id}")
            for sid in ids:
                prepared = reconstruct_candidate(parent, sid)
                result = prepared["result"]
                baseline_decision = prepared["baseline_decision"]
                candidate_decision = prepared["candidate_decision"]
                baseline_hash = baseline_decision.get("raw_batch_sha256")
                candidate_hash = candidate_decision.get("raw_batch_sha256")
                same_batch = baseline_hash == candidate_hash
                base_prediction = result["prediction"]
                new_prediction = None
                prediction_source = "refused"

                if candidate_decision["admitted"]:
                    require(prepared["candidate_batch"] is not None,
                            f"Admitted candidate has no solver batch: {run_id}/{sid}")
                    if same_batch and base_prediction is not None:
                        require(base_prediction["input_hash"] == prepared["candidate_batch"].input_hash
                                and base_prediction["method"] == uniform.METHOD,
                                f"Cannot reuse unbound baseline solver result: {run_id}/{sid}")
                        prediction_source = "reused_locked_baseline_identical_input"
                        prediction_sha256 = object_sha(base_prediction)
                    else:
                        deadline = time.monotonic() + min(
                            float(job["solver"]["budget_s"]),
                            float(job["outer_budget_s"] - job["solver_reserve_s"]))
                        new_prediction = uniform.solve(prepared["candidate_batch"], deadline=deadline)
                        require(new_prediction["method"] == uniform.METHOD
                                and new_prediction["input_hash"] == prepared["candidate_batch"].input_hash
                                and new_prediction["confirmation_policy"] == "candidate_only",
                                f"Candidate solver output binding differs: {run_id}/{sid}")
                        prediction_source = "new_g0_v4_uniform_refit_solve"
                        prediction_sha256 = object_sha(new_prediction)
                        counts["new_solver_runs"] += 1
                else:
                    require(prepared["candidate_batch"] is None,
                            f"Refused candidate unexpectedly has a solver batch: {run_id}/{sid}")
                    prediction_sha256 = None

                row = {
                    "run": run_id,
                    "opaque_id": sid,
                    "parent_result_sha256": prepared["result_sha256"],
                    "camera_json_sha256": prepared["camera_sha256"],
                    "baseline_tracking_sha256": prepared["baseline_tracking_sha256"],
                    "candidate_tracking_sha256": prepared["candidate_tracking_sha256"],
                    "candidate_frames_sha256": prepared["candidate_frames_sha256"],
                    "candidate_variants_sha256": prepared["candidate_variants_sha256"],
                    "camera_decisions": prepared["camera_rows"],
                    "baseline_admission": baseline_decision,
                    "candidate_admission": candidate_decision,
                    "baseline_batch_sha256": baseline_hash,
                    "candidate_batch_sha256": candidate_hash,
                    "candidate_admitted": candidate_decision["admitted"],
                    "prediction_source": prediction_source,
                    "prediction_sha256": prediction_sha256,
                    "new_prediction": new_prediction,
                }
                rows.append(row)
                roster.append({"run": run_id, "opaque_id": sid})
                counts["candidate_admitted" if candidate_decision["admitted"] else "candidate_refused"] += 1
                counts["candidate_batch_changed" if not same_batch else "candidate_batch_same"] += 1
                counts["new_admissions" if candidate_decision["admitted"] and not baseline_decision["admitted"]
                       else "no_new_admission"] += 1
                counts["new_refusals" if not candidate_decision["admitted"] and baseline_decision["admitted"]
                       else "no_new_refusal"] += 1
                if base_prediction is not None and prediction_source == "reused_locked_baseline_identical_input":
                    counts["reused_locked_baseline_predictions"] += 1
                elif new_prediction is not None:
                    counts["new_candidate_predictions"] += 1
                else:
                    counts["no_prediction_after_admission_refusal"] += 1

    require(len(rows) == 80 and counts["new_solver_runs"] == 3,
            f"Candidate roster or solver workload changed unexpectedly: {dict(counts)}")
    sources = source_receipt()
    parent_receipts = {
        run_id: {
            "prediction_registration_sha256": parents[run_id]["registration_sha256"],
            "prediction_lock_sha256": parents[run_id]["prediction_lock_sha256"],
            "public_manifest_sha256": parents[run_id]["public_manifest_sha256"],
            "UF_job_sha256": parents[run_id]["job_sha256"],
            "evaluation_sha256": parents[run_id]["evaluation_sha256"],
            "roster": parents[run_id]["registration"]["roster"],
            "source_sha256": parents[run_id]["registration"]["source_sha256"],
        }
        for run_id in PARENT_RUNS
    }
    registration = {
        "kind": "v4_project_transition_covariance_candidate_development_reanalysis_v1",
        "run_id": RUN_ID,
        "date": date.today().isoformat(),
        "role": "train_only_development_reanalysis",
        "scope": "80 already-scored UF development scenes from two sealed November 26 runs; no image or test data access",
        "parameters": {
            "f0_threshold": THRESHOLD,
            "covariance_displacement_scale": SCALE,
            "support_signal": "any accepted full-window doublefit attempt in that frame receipt",
            "transition_mask": "supported frame adjacent to a frame with a different support state",
            "pixel_covariance_update": "C_refined + 0.10 * outer(xy_refined - xy_baseline, xy_refined - xy_baseline)",
            "window_guard": "use effective stream only if ambiguity frames are a subset, refined endpoint paths are retained, and track pair count does not decrease",
            "guard_scope": "per camera over the complete 32-second selected window",
            "solver": "g0_v4_uniform_refit",
            "solver_method": uniform.METHOD,
            "solver_configuration": job["solver"],
            "reused_prediction_rule": "reuse the locked baseline result only when candidate raw batch SHA-256 is identical",
        },
        "parent_runs": parent_receipts,
        "roster": roster,
        "roster_count": len(roster),
        "source_sha256": sources,
        "compatibility_screen_sha256": file_sha(SCREEN),
        "runtime": runtime_receipt(),
        "threads": 1,
        "solver_runs": counts["new_solver_runs"],
        "truth_accessed": False,
        "formal_test_data_accessed": False,
        "production_code_changed": False,
        "generation_elapsed_s": time.monotonic() - solver_started,
    }
    OUT.mkdir(parents=True, exist_ok=False)
    registration_path = OUT / "registration.json"
    predictions_path = OUT / "predictions.json"
    write_json_new(registration_path, registration)
    predictions_doc = {
        "kind": "v4_project_transition_covariance_candidate_predictions_v1",
        "registration_sha256": file_sha(registration_path),
        "roster": roster,
        "rows": rows,
    }
    write_json_new(predictions_path, predictions_doc)
    lock = {
        "kind": "v4_project_transition_covariance_candidate_prediction_lock_v1",
        "registration_sha256": file_sha(registration_path),
        "predictions_sha256": file_sha(predictions_path),
        "roster": roster,
        "terminal_rows": len(rows),
        "new_solver_rows": counts["new_solver_runs"],
        "truth_accessed": False,
        "formal_test_data_accessed": False,
        "locked": True,
    }
    write_json_new(OUT / "prediction_lock.json", lock)
    print(json.dumps({
        "run_dir": str(OUT),
        "registration_sha256": file_sha(registration_path),
        "predictions_sha256": file_sha(predictions_path),
        "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
        "counts": dict(sorted(counts.items())),
        "new_solver_scenes": [
            {"run": row["run"], "sid": row["opaque_id"], "state": row["new_prediction"]["state"]}
            for row in rows if row["new_prediction"] is not None
        ],
        "truth_accessed": False,
        "formal_test_data_accessed": False,
    }, ensure_ascii=False, indent=2))


def score_projection(score):
    edges = score.get("edges")
    return {
        "scene_exact": score["scene_exact"],
        "edges": None if edges is None else {key: edges[key] for key in ("TP", "FP", "FN")},
        "losses": score.get("losses"),
    }


def aggregate(rows, arm):
    chosen = [row[arm] for row in rows]
    defined = [score for score in chosen if score.get("edges") is not None]
    tp = sum(score["edges"]["TP"] for score in defined)
    fp = sum(score["edges"]["FP"] for score in defined)
    fn = sum(score["edges"]["FN"] for score in defined)
    losses = {key: sum(score["losses"][key] for score in defined)
              for key in ("front_end", "admission", "association_misses", "extra_edges")}
    return {
        "scenes": len(chosen),
        "scenes_with_defined_window": len(defined),
        "scene_exact": sum(bool(score["scene_exact"]) for score in chosen),
        "scene_exact_rate": sum(bool(score["scene_exact"]) for score in chosen) / len(chosen) if chosen else None,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "micro_precision": tp / (tp + fp) if tp + fp else None,
        "micro_recall": tp / (tp + fn) if tp + fn else None,
        "losses": losses,
    }


def verify_prediction_lock():
    registration_path = OUT / "registration.json"
    predictions_path = OUT / "predictions.json"
    lock_path = OUT / "prediction_lock.json"
    registration = read_json(registration_path)
    predictions = read_json(predictions_path)
    lock = read_json(lock_path)
    require(registration["run_id"] == RUN_ID and predictions["registration_sha256"] == file_sha(registration_path)
            and lock["registration_sha256"] == file_sha(registration_path)
            and lock["predictions_sha256"] == file_sha(predictions_path)
            and lock["locked"] is True and lock["truth_accessed"] is False,
            "Candidate prediction lock does not bind its registration and predictions")
    require(predictions["roster"] == registration["roster"] == lock["roster"]
            and len(predictions["rows"]) == lock["terminal_rows"] == 80,
            "Candidate prediction roster is incomplete or changed")
    require(source_receipt() == registration["source_sha256"],
            "Candidate source changed after prediction lock")
    parents = {run_id: verify_parent(run_id) for run_id in PARENT_RUNS}
    prepared_rows = []
    with threadpool_limits(limits=1):
        assert_single_thread()
        for frozen_row in predictions["rows"]:
            run_id, sid = frozen_row["run"], frozen_row["opaque_id"]
            require(run_id in parents, f"Unexpected run in locked candidate roster: {run_id}")
            prepared = reconstruct_candidate(parents[run_id], sid)
            require(prepared["result_sha256"] == frozen_row["parent_result_sha256"]
                    and prepared["camera_sha256"] == frozen_row["camera_json_sha256"]
                    and prepared["candidate_tracking_sha256"] == frozen_row["candidate_tracking_sha256"]
                    and prepared["candidate_frames_sha256"] == frozen_row["candidate_frames_sha256"]
                    and prepared["candidate_variants_sha256"] == frozen_row["candidate_variants_sha256"]
                    and prepared["candidate_decision"] == frozen_row["candidate_admission"],
                    f"Candidate tracking/admission replay differs from lock: {run_id}/{sid}")
            require(prepared["camera_rows"] == frozen_row["camera_decisions"],
                    f"Candidate camera selection receipt differs from lock: {run_id}/{sid}")
            candidate_batch = prepared["candidate_batch"]
            source = frozen_row["prediction_source"]
            if frozen_row["candidate_admitted"]:
                require(candidate_batch is not None
                        and candidate_batch.input_hash == frozen_row["candidate_batch_sha256"],
                        f"Candidate solver input differs from lock: {run_id}/{sid}")
                if source == "reused_locked_baseline_identical_input":
                    prediction = prepared["result"]["prediction"]
                    require(prediction is not None
                            and prediction["input_hash"] == candidate_batch.input_hash
                            and object_sha(prediction) == frozen_row["prediction_sha256"],
                            f"Reused prediction is not bound to identical locked input: {run_id}/{sid}")
                elif source == "new_g0_v4_uniform_refit_solve":
                    prediction = frozen_row["new_prediction"]
                    require(prediction is not None and prediction["method"] == uniform.METHOD
                            and prediction["input_hash"] == candidate_batch.input_hash
                            and object_sha(prediction) == frozen_row["prediction_sha256"],
                            f"New candidate prediction is not bound to the locked solver input: {run_id}/{sid}")
                else:
                    raise ValueError(f"Unknown prediction source for admitted case: {run_id}/{sid}/{source}")
            else:
                prediction = None
                require(candidate_batch is None and frozen_row["prediction_sha256"] is None
                        and frozen_row["new_prediction"] is None,
                        f"Refused case has a solver prediction: {run_id}/{sid}")
            frozen_row["_prepared"] = prepared
            frozen_row["_prediction"] = prediction
            prepared_rows.append(frozen_row)
    return registration, predictions, lock, parents, prepared_rows


def load_truth(run_id, sid):
    directory = ROOT / "data" / "v4_fresh_dev" / run_id / "payload" / "private_truth" / sid
    truth, hashes = {}, {}
    for side in ("A", "B"):
        path = directory / f"{side}_truth.npz"
        hashes[f"{sid}/{side}_truth.npz"] = file_sha(path)
        with np.load(path, allow_pickle=False) as archive:
            truth[side] = metrics.truth_camera({key: archive[key] for key in metrics.FIELDS})
    return truth, hashes


def score_one(tracking, decision, prediction, truth):
    variant = tracking["variants"][0]
    tracks = {side: variant["tracking"][side]["tracks"] for side in ("A", "B")}
    frozen_ids = {side: [track["track_id"] for track in tracks[side]] for side in ("A", "B")}
    return metrics.score_scene(
        frames=tracking["frames"], tracks=tracks,
        selected_exposures=decision.get("selected_exposures", []),
        truth=truth, threshold=THRESHOLD, admitted=decision["admitted"],
        prediction=prediction, frozen_ids=frozen_ids,
    )


def score_locked_predictions():
    registration, predictions, lock, parents, prepared_rows = verify_prediction_lock()
    scored_rows, truth_hashes = [], {}
    original_eval = {run_id: parents[run_id]["evaluation"] for run_id in PARENT_RUNS}
    with threadpool_limits(limits=1):
        assert_single_thread()
        for frozen_row in prepared_rows:
            run_id, sid = frozen_row["run"], frozen_row["opaque_id"]
            prepared = frozen_row["_prepared"]
            prediction = frozen_row["_prediction"]
            truth, hashes = load_truth(run_id, sid)
            truth_hashes.update({f"{run_id}/{name}": digest for name, digest in hashes.items()})
            baseline_score = score_one(
                prepared["baseline_tracking"], prepared["baseline_decision"],
                prepared["result"]["prediction"], truth)
            candidate_score = score_one(
                prepared["candidate_tracking"], prepared["candidate_decision"],
                prediction, truth)

            expected = next(row for row in original_eval[run_id]["rows"]["UF"]
                            if row["opaque_id"] == sid)["score"]
            require(score_projection(baseline_score) == expected,
                    f"Baseline metric replay differs from sealed development score: {run_id}/{sid}")
            scored_rows.append({
                "run": run_id,
                "opaque_id": sid,
                "prediction_source": frozen_row["prediction_source"],
                "baseline_admitted": prepared["baseline_decision"]["admitted"],
                "candidate_admitted": prepared["candidate_decision"]["admitted"],
                "baseline_tracking_sha256": prepared["baseline_tracking_sha256"],
                "candidate_tracking_sha256": prepared["candidate_tracking_sha256"],
                "baseline_batch_sha256": prepared["baseline_decision"].get("raw_batch_sha256"),
                "candidate_batch_sha256": prepared["candidate_decision"].get("raw_batch_sha256"),
                "baseline": score_projection(baseline_score),
                "candidate": score_projection(candidate_score),
            })

    groups = {}
    for run_id in PARENT_RUNS:
        subset = [row for row in scored_rows if row["run"] == run_id]
        groups[run_id] = {arm: aggregate(subset, arm) for arm in ("baseline", "candidate")}
    pooled = {arm: aggregate(scored_rows, arm) for arm in ("baseline", "candidate")}
    changed = [row for row in scored_rows if row["baseline"] != row["candidate"]]
    evaluation = {
        "kind": "v4_project_transition_covariance_candidate_development_evaluation_v1",
        "run_id": RUN_ID,
        "scope": "locked candidate predictions scored only on the two already-used development batches; no held-out/test inference",
        "registration_sha256": file_sha(OUT / "registration.json"),
        "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
        "metric_protocol": metrics.evaluation_configuration(),
        "baseline_score_replayed_against_parent_evaluations": len(scored_rows),
        "truth_archives_opened": len(truth_hashes),
        "truth_archives_sha256": truth_hashes,
        "rows": scored_rows,
        "by_parent_run": groups,
        "pooled_descriptive_only": pooled,
        "changed_scene_count": len(changed),
        "changed_scenes": [{
            "run": row["run"], "opaque_id": row["opaque_id"],
            "baseline": row["baseline"], "candidate": row["candidate"],
        } for row in changed],
        "formal_results_modified": False,
        "formal_test_data_accessed": False,
        "test_set_claim": False,
    }
    write_json_new(OUT / "evaluation.json", evaluation)
    evaluation_lock = {
        "kind": "v4_project_transition_covariance_candidate_evaluation_lock_v1",
        "registration_sha256": file_sha(OUT / "registration.json"),
        "prediction_lock_sha256": file_sha(OUT / "prediction_lock.json"),
        "evaluation_sha256": file_sha(OUT / "evaluation.json"),
        "truth_archives_sha256": truth_hashes,
        "truth_archives_opened": len(truth_hashes),
        "locked": True,
    }
    write_json_new(OUT / "evaluation_lock.json", evaluation_lock)
    print(json.dumps({
        "evaluation_sha256": evaluation_lock["evaluation_sha256"],
        "baseline": pooled["baseline"],
        "candidate": pooled["candidate"],
        "changed_scene_count": len(changed),
        "changed_scenes": evaluation["changed_scenes"],
        "by_parent_run": groups,
        "formal_test_data_accessed": False,
    }, ensure_ascii=False, indent=2))


def verify_scored_artifacts():
    registration, predictions, prediction_lock, _parents, prepared_rows = verify_prediction_lock()
    evaluation_path, evaluation_lock_path = OUT / "evaluation.json", OUT / "evaluation_lock.json"
    evaluation, evaluation_lock = read_json(evaluation_path), read_json(evaluation_lock_path)
    require(evaluation_lock["locked"] is True
            and evaluation_lock["registration_sha256"] == file_sha(OUT / "registration.json")
            and evaluation_lock["prediction_lock_sha256"] == file_sha(OUT / "prediction_lock.json")
            and evaluation_lock["evaluation_sha256"] == file_sha(evaluation_path)
            and evaluation["prediction_lock_sha256"] == file_sha(OUT / "prediction_lock.json"),
            "Evaluation lock does not bind the frozen candidate predictions")
    rows = evaluation["rows"]
    require(len(rows) == len(prepared_rows) == 80
            and [(r["run"], r["opaque_id"]) for r in rows]
                == [(r["run"], r["opaque_id"]) for r in predictions["rows"]],
            "Evaluation roster differs from frozen prediction roster")
    for row in rows:
        for arm in ("baseline", "candidate"):
            score = row[arm]
            edges = score["edges"]
            if edges is not None:
                require(edges["TP"] + edges["FP"] >= 0 and edges["TP"] + edges["FN"] >= 0,
                        f"Invalid edge totals: {row['run']}/{row['opaque_id']}/{arm}")
    groups = {
        run_id: {arm: aggregate([row for row in rows if row["run"] == run_id], arm)
                 for arm in ("baseline", "candidate")}
        for run_id in PARENT_RUNS
    }
    pooled = {arm: aggregate(rows, arm) for arm in ("baseline", "candidate")}
    require(groups == evaluation["by_parent_run"] and pooled == evaluation["pooled_descriptive_only"],
            "Independent aggregate recomputation differs from locked evaluation")
    require(evaluation["formal_results_modified"] is False
            and evaluation["formal_test_data_accessed"] is False
            and evaluation["test_set_claim"] is False,
            "Evaluation carries an invalid formal/test status")
    print(json.dumps({
        "status": "PASS",
        "prediction_rows": len(predictions["rows"]),
        "score_rows": len(rows),
        "parent_baseline_score_parity": evaluation["baseline_score_replayed_against_parent_evaluations"],
        "pooled_descriptive_only": pooled,
        "evaluation_sha256": file_sha(evaluation_path),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "score", "verify"))
    args = parser.parse_args()
    if args.mode == "generate":
        generate()
    elif args.mode == "score":
        score_locked_predictions()
    else:
        verify_scored_artifacts()


if __name__ == "__main__":
    main()
