"""Public-only C/UA tracking and admission coverage probe; never invokes a solver."""

from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import scipy
import threadpoolctl
from threadpoolctl import threadpool_info

import v4_fullwindow_refit_worker_20261126 as full
import v4_f0_track_worker as frontend
from dualstar.f0_exact import detect_frame
from dualstar.io.v4_candidate import admit_candidate, canonical_json
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from dualstar.io.v4_tracklets import adapt_result
from v4_1_dev_public_probe import public_arrays
from v4_candidate_artifacts import digest, load, require
from v4_f0_worker import isolation_receipt, pair_windows
from solver_dispatch_receipt_20261201 import canonical_fingerprint
from threadpool_runtime_receipt_20261201 import mapped_cpu_libraries, validate_threadpool_snapshot

MEMORY_BYTES = 2**31
FILE_BYTES = 64 * 2**20
WALL_S = 60.0
SOLVER_RESERVE_S = 2.0
FRONTEND_FINISH_RESERVE_S = 1.0


def _write_once(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _tracking_digest(frames):
    raw = json.dumps(frames, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(raw).hexdigest()


def _admit(tracking, camera, cfg):
    tracking_sha = sha256(canonical_json(tracking)).hexdigest()
    [view] = adapt_result(tracking, camera, cfg["adapter"], tracking_sha)
    batch, decision = admit_candidate(view, scene_id=tracking["opaque_id"], tracking_sha256=tracking_sha)
    require(view["status"] != "input_invalid" and "INPUT_INVALID" not in decision["reasons"],
            "Public tracking-to-admission handoff is internally inconsistent")
    require((batch is not None) == bool(decision["admitted"]), "Admission decision and batch presence differ")
    return batch, decision


def _front_end(sequence, cfg, windows, deadline):
    frontend.detect_frame = detect_frame
    original = list(frontend.localize_continuous(sequence, cfg["exposures"], windows))
    require(len(original) == 34, "Unexpected 17-frame/two-camera front-end roster")
    fit = {"refit_frame_count": 0, "attempt_count": 0, "accepted_count": 0}
    frames = original
    if cfg["frontend"] == "UA":
        toy = Path(full.__file__).with_name(full.TOY_FILENAME)
        require(digest(toy) == full.FIT_SHA, "Frozen full-window fit source differs")
        model = SimpleNamespace(**full._fit_from_frozen_source(toy).__globals__)
        fit_deadline = deadline - SOLVER_RESERVE_S - FRONTEND_FINISH_RESERVE_S
        frames, attempts = full.fit_frames(sequence, original, model, fit_deadline)
        fit = {
            "refit_frame_count": len(frames),
            "attempt_count": sum(len(row["attempts"]) for row in attempts),
            "accepted_count": sum(bool(item["accepted"]) for row in attempts for item in row["attempts"]),
        }
    else:
        require(cfg["frontend"] == "C", "Unknown front-end factor")
    # Exclude wall-clock measurements from algorithm-state identity, matching the
    # already frozen four-arm engineering smoke.
    for row in frames:
        row.pop("f0_elapsed_s", None)
    return frames, fit


def _forbidden_output_keys(value):
    forbidden = {"truth", "truth_files", "truth_mapping", "ground_truth", "evaluation", "evaluation_result",
                 "label", "labels", "prediction", "predictions", "predicted_mapping", "candidate", "score"}
    if isinstance(value, dict):
        require(not (forbidden & set(value)), "Coverage output contains a forbidden truth/prediction/score field")
        for child in value.values():
            _forbidden_output_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _forbidden_output_keys(child)


def main():
    require(len(sys.argv) == 3, "Expected public scene ID and host deadline")
    sid, deadline = sequence_id(sys.argv[1]), float(sys.argv[2])
    started = time.monotonic()
    cfg_path = Path("/config.json")
    cfg = load(cfg_path)
    require(set(cfg) == {"kind", "frontend", "exposures", "tracking", "adapter", "admission",
                         "frontend_backend", "frontend_doublefit", "address_space_bytes", "outer_budget_s",
                         "solver_reserve_s", "frontend_finish_reserve_s", "role", "release_authorized"}
            and cfg["kind"] == "v4_c_ua_frontend_coverage_probe_job_v1"
            and cfg["role"] == "engineering_coverage_probe_only" and cfg["release_authorized"] is False
            and cfg["frontend"] in ("C", "UA") and "solver" not in cfg,
            "Probe job is not the frozen no-solver public configuration")
    require(0 < deadline - started <= WALL_S and cfg["address_space_bytes"] == MEMORY_BYTES
            and cfg["outer_budget_s"] == WALL_S and cfg["solver_reserve_s"] == SOLVER_RESERVE_S
            and cfg["frontend_finish_reserve_s"] == FRONTEND_FINISH_RESERVE_S,
            "Probe deadline/resource contract differs")

    cv2.setNumThreads(1)
    scanner = threadpool_info()
    threadpool_receipt = validate_threadpool_snapshot(
        mapped_cpu_libraries(), scanner, opencv_threads=cv2.getNumThreads()
    )
    require(threadpool_receipt["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK"
            and not threadpool_receipt["issues"], "Runtime threadpool cross-check failed")
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    files = list(resource.getrlimit(resource.RLIMIT_FSIZE))
    pools = [row["num_threads"] for row in scanner]
    require(limits == [MEMORY_BYTES, MEMORY_BYTES] and files == [FILE_BYTES, FILE_BYTES]
            and pools and set(pools) == {1} and cv2.getNumThreads() == 1,
            "Worker resource contract differs")
    iso = isolation_receipt(sid)
    require(not any(Path(path).exists() for path in ("/private_truth", "/evaluation_only", "/legacy", "/eval")),
            "A private, evaluation, or legacy mount is present")

    sequence = read_public_sequence(Path("/input"), sid)
    arrays = public_arrays(sequence)
    windows = pair_windows(sequence, cfg["exposures"])
    require(windows and windows[0]["status"] == "paired" and len(windows[0]["pairs"]) == 2,
            "Registered exposure schedule did not produce exactly two paired epochs")
    after_read = time.monotonic()
    frames, fit = _front_end(sequence, cfg, windows, deadline)
    tracking = {"opaque_id": sid, "frames": frames, "windows": windows,
                "variants": frontend.track_windows(frames, windows, cfg)}
    tracking_ready = time.monotonic()
    batch, decision = _admit(tracking, sequence.camera, cfg)
    admitted_at = time.monotonic()

    output = {
        "kind": "v4_c_ua_frontend_coverage_probe_result_v1",
        "opaque_id": sid,
        "frontend": cfg["frontend"],
        "job_sha256": digest(cfg_path),
        "isolation": iso,
        "arrays": arrays,
        "windows_sha256": canonical_fingerprint(windows)["sha256"],
        "tracking_frames_sha256": _tracking_digest(frames),
        "tracking_sha256": canonical_fingerprint(tracking)["sha256"],
        "fit": fit,
        "admission": {
            "admitted": bool(decision["admitted"]),
            "primary_reason": decision.get("primary_reason"),
            "reasons": list(decision.get("reasons", [])),
            "actual_track_counts": decision.get("actual_track_counts"),
            "complete_track_counts": decision.get("complete_track_counts"),
            "raw_batch_sha256": decision.get("raw_batch_sha256"),
            "decision_sha256": canonical_fingerprint(decision)["sha256"],
        },
        "resources": {
            "address_space_limits": limits,
            "file_size_limits": files,
            "library_threads": pools,
            "opencv_threads": cv2.getNumThreads(),
            "threadpool_receipt": threadpool_receipt,
            "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                        "threadpoolctl": threadpoolctl.__version__, "opencv-python-headless": version("opencv-python-headless"),
                        "Pillow": version("Pillow")},
            "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "phase_s": {"read_and_pair": after_read - started,
                    "track": tracking_ready - after_read,
                    "admission": admitted_at - tracking_ready},
        "truth_opened": False,
        "scoring_performed": False,
        "solver_invoked": False,
        "candidate_output_present": False,
        "batch_object_persisted": False,
        "elapsed_s": admitted_at - started,
    }
    require(batch is None or decision["admitted"], "Unexpected non-null batch state")
    _forbidden_output_keys(output)
    pending = Path("/output/result.pending")
    _write_once(pending, output)
    pending.rename(Path("/output/result.json"))


if __name__ == "__main__":
    main()
