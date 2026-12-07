"""Versioned public-only 2x2 smoke with dispatch-argument and CPU-limit receipts."""

from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import threadpoolctl
from threadpoolctl import threadpool_info

import v4_affine_trial_worker as affine
import v4_fresh_dev_arm_worker as baseline
import v4_fullwindow_refit_worker_20261126 as full
import v4_f0_track_worker as frontend
from dualstar.baselines import g0_v4_rank as rank
from dualstar.f0_exact import detect_frame
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_1_dev_public_probe import public_arrays
from v4_1_full_dev_worker import MEMORY_BYTES, SOLVER_RESERVE_S, admitted
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import isolation_receipt, pair_windows
from solver_dispatch_receipt_20261201 import (
    build_dispatch_receipt,
    require_unchanged_dispatch_state,
)
from threadpool_runtime_receipt_20261201 import (
    mapped_cpu_libraries,
    validate_threadpool_snapshot,
)

FILE_BYTES = baseline.FILE_BYTES

ARMS = {
    "FC_SC": ("C", "C"),
    "FC_SU": ("C", "UA"),
    "FU_SC": ("UA", "C"),
    "FU_SU": ("UA", "UA"),
}


def _frontend_frames(sequence, cfg, windows, frontend_name, deadline):
    # Match the frozen C / full-window-UA front-end branches without modifying them.
    frontend.detect_frame = detect_frame
    original = list(frontend.localize_continuous(sequence, cfg["exposures"], windows))
    require(len(original) == 34, "Unexpected 17-frame/two-camera smoke roster")
    receipt = {"kind": frontend_name, "baseline_frame_count": len(original), "refit_frame_count": 0,
               "fit_attempts": 0, "fit_accepted": 0}
    if frontend_name == "C":
        frames = original
    else:
        baseline_frames = [{k: v for k, v in row.items() if k != "f0_elapsed_s"} for row in original]
        toy = Path(full.__file__).with_name(full.TOY_FILENAME)
        require(digest(toy) == full.FIT_SHA, "Frozen full-window fit source differs")
        model = SimpleNamespace(**full._fit_from_frozen_source(toy).__globals__)
        frames, attempts = full.fit_frames(sequence, original, model, deadline)
        receipt["refit_frame_count"] = len(frames)
        receipt["fit_attempts"] = sum(len(row["attempts"]) for row in attempts)
        receipt["fit_accepted"] = sum(bool(a["accepted"]) for row in attempts for a in row["attempts"])
        require(len(baseline_frames) == len(original), "Baseline frame receipt differs")
    # Clock measurements are deliberately excluded from tracking identity.
    for row in frames:
        row.pop("f0_elapsed_s", None)
    receipt["tracking_frames_sha256"] = sha256(json.dumps(
        frames, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return frames, receipt


def _solve(solver_name, batch, tracking, camera, deadline, solver_config):
    if solver_name == "C":
        call_args = (batch, "norm_r2")
        call_kwargs = {"subsets": 1, "deadline": deadline}
        binding = {"kind": "keyword", "key": "deadline"}
        call = lambda: rank.solve(*call_args, **call_kwargs)
        dispatch = "g0_v4_rank.solve(norm_r2, subsets=1)"
    else:
        require(solver_name == "UA", "Unknown solver factor")
        call_args = (batch, tracking, camera, deadline)
        call_kwargs = {}
        binding = {"kind": "positional", "index": 3}
        call = lambda: affine.solve_affine(*call_args)
        dispatch = "v4_affine_trial_worker.solve_affine"

    context = {
        "tracking": tracking,
        "camera": camera,
        "solver_config": solver_config,
    }

    def snapshot():
        return build_dispatch_receipt(
            solver=solver_name,
            positional_args=call_args,
            keyword_args=call_kwargs,
            deadline=deadline,
            deadline_binding=binding,
            context=context,
        )

    before_started = time.monotonic()
    before = snapshot()
    before_s = time.monotonic()
    prediction = call()
    solve_done = time.monotonic()
    after = snapshot()
    after_s = time.monotonic()
    require_unchanged_dispatch_state(before, after)
    return prediction, {
        "solver": solver_name,
        "dispatch": dispatch,
        "argument_receipt_before": before,
        "argument_receipt_after": after,
        "argument_state_unchanged": True,
        "receipt_before_s": before_s - before_started,
        "solver_call_s": solve_done - before_s,
        "receipt_after_s": after_s - solve_done,
    }


def _no_truth_or_score(value):
    # Reject explicit truth/evaluation fields recursively. A numeric diagnostic
    # named "score" is intentionally allowed; it is not an evaluation result.
    forbidden = {"truth", "truth_files", "truth_mapping", "ground_truth", "evaluation",
                 "evaluation_result", "label_access", "scoring_result"}
    if isinstance(value, dict):
        require(not (forbidden & set(value)), "Forbidden truth/evaluation field in smoke payload")
        for child in value.values():
            _no_truth_or_score(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _no_truth_or_score(child)


def main():
    require(len(sys.argv) == 4, "Expected scene ID, deadline, and smoke arm")
    sid, deadline_raw, arm = sys.argv[1:]
    sid, deadline = sequence_id(sid), float(deadline_raw)
    require(arm in ARMS, "Unknown factorial smoke arm")
    front_name, solver_name = ARMS[arm]
    started = time.monotonic()
    cfg = load(Path("/config.json"))
    require(cfg["arm"] == arm and cfg["factorial_smoke"] == {"frontend": front_name, "solver": solver_name},
            "Smoke job/factor assignment differs")
    require(0 < deadline - started <= 60.0, "Invalid smoke deadline")
    cv2.setNumThreads(1)
    scanner_rows = threadpool_info()
    pools = [p["num_threads"] for p in scanner_rows]
    threadpool_receipt = validate_threadpool_snapshot(
        mapped_cpu_libraries(), scanner_rows, opencv_threads=cv2.getNumThreads()
    )
    require(threadpool_receipt["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK",
            "Independent threadpool inventory differs: " + "; ".join(threadpool_receipt["issues"]))
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    files = list(resource.getrlimit(resource.RLIMIT_FSIZE))
    require(pools and set(pools) == {1} and cv2.getNumThreads() == 1
            and limits == [MEMORY_BYTES] * 2 and files == [FILE_BYTES] * 2,
            "Smoke resource contract differs")
    iso = isolation_receipt(sid)
    require(not Path("/private_truth").exists() and not Path("/evaluation_only").exists()
            and not Path("/legacy").exists(), "Truth or legacy inputs are mounted")

    sequence = read_public_sequence(Path("/input"), sid)
    arrays = public_arrays(sequence)
    windows = pair_windows(sequence, cfg["exposures"])
    expected_pairs = pair_windows(sequence, baseline.job_config("C")["exposures"])[0]["pairs"]
    require(windows[0]["pairs"] == expected_pairs and len(expected_pairs) == 2
            and sequence.camera.width == sequence.camera.height == 512,
            "Unexpected fixed public smoke schedule")
    t_loaded = time.monotonic()
    frames, front_receipt = _frontend_frames(sequence, cfg, windows, front_name,
                                              deadline - SOLVER_RESERVE_S - 1.0)
    tracking = {"opaque_id": sid, "frames": frames, "windows": windows,
                "variants": frontend.track_windows(frames, windows, cfg)}
    batch, decision = admitted(tracking, sequence.camera, cfg)
    t_admitted = time.monotonic()
    prediction, solver_receipt = None, {"solver": solver_name, "dispatch": "skipped_not_admitted"}
    if batch is not None:
        prediction, solver_receipt = _solve(solver_name, batch, tracking, sequence.camera,
                                             deadline - SOLVER_RESERVE_S, cfg["solver"])
    t_solved = time.monotonic()
    if prediction is not None:
        require(prediction.get("confirmation_policy") == "candidate_only"
                and prediction.get("state") in ("candidate_only", "undetermined"),
                "Smoke emitted a non-candidate-only result")
    else:
        require(batch is None, "Admitted smoke input produced no prediction")

    result = {
        "kind": "v4_c_ua_factorial_dispatch_receipt_engineering_smoke_v1",
        "opaque_id": sid, "arm": arm, "frontend_factor": front_name,
        "solver_factor": solver_name, "job_sha256": digest(Path("/config.json")),
        "isolation": iso, "arrays": arrays, "frontend_receipt": front_receipt,
        "tracking": tracking, "admission": decision, "prediction": prediction,
        "solver_receipt": solver_receipt,
        "resources": {"address_space_limits": limits, "file_size_limits": files,
                      "library_threads": pools, "opencv_threads": cv2.getNumThreads(),
                      "threadpool_receipt": threadpool_receipt,
                      "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                                  "threadpoolctl": threadpoolctl.__version__,
                                  "python_executable": sys.executable},
                      "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        "phase_s": {"read_and_pair": t_loaded - started,
                    "frontend_and_tracking": t_admitted - t_loaded,
                    "solver": t_solved - t_admitted},
        "truth_opened": False, "scoring_performed": False,
        "elapsed_s": t_solved - started,
    }
    _no_truth_or_score(result)
    pending = Path("/output/result.pending")
    write(pending, result)
    pending.rename(Path("/output/result.json"))


if __name__ == "__main__":
    main()
