"""Keep the frozen F0 interiors; replay the original tracker with enriched endpoints."""

from collections import Counter
from pathlib import Path
import resource
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from dualstar.f0 import _bearing
from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_candidate_artifacts import digest, load, require, write
from v4_cu_f0_doublefit_localization_20261124 import predict
from v4_cu_f0_doublefit_worker_20261124 import ENDPOINTS, MEMORY, SIDES, TOY_FILENAME, _fit_from_frozen_source, _frame
from v4_f0_track_worker import track_windows
from v4_f0_worker import exposure_digest, isolation_receipt


def enrich(image, locked_row, inv_k, model):
    recorded = []

    def capture(raw):
        fit = predict(raw, model)
        recorded.append(fit)
        return fit

    lean, attempts = _frame(image, locked_row["baseline"], capture)
    require(lean == locked_row["doublefit"] and attempts == locked_row["attempts"], "Fit/veto no longer matches endpoint probe")
    fits = {a["source_detection"]: fit for a, fit in zip(attempts, recorded, strict=True) if a["accepted"]}
    updated, used = [], Counter()
    for peak in lean:
        if "doublefit_parent" not in peak:
            updated.append(peak)
            continue
        j = peak["doublefit_parent"]
        fit = fits[j]
        p = np.array(fit["component_covariance_px2"][used[j]], dtype=float)
        used[j] += 1
        xy = peak["location"]
        bearing, basis, t = _bearing(xy["u"], xy["v"], p, inv_k)
        t = (t + t.T) / 2
        require(np.linalg.eigvalsh(p)[0] > 0 and np.linalg.eigvalsh(t)[0] > 0, "Nonpositive split covariance")
        updated.append({**peak, "flags": {"edge": False, "saturated": False, "merged": False},
                        "location": {**xy, "bearing": bearing.tolist(), "tangent_basis": basis.tolist(),
                                     "covariance_px2": p.tolist(), "covariance_tangent_rad2": t.tolist(),
                                     "residual_rms_adu": fit["residual_rms_adu"]}})
    return updated


def main():
    [sid] = sys.argv[1:]
    sid = sequence_id(sid)
    job_path = Path("/config.json")
    job = load(job_path)
    original = job["original"]
    fit_path = Path(__file__).with_name(TOY_FILENAME)
    require(original["opaque_id"] == sid and digest(fit_path) == job["fit_sha256"], "Tracking job differs")
    model = SimpleNamespace(**_fit_from_frozen_source(fit_path).__globals__)
    iso = isolation_receipt(sid)
    require(not any(Path(p).exists() for p in ("/legacy", "/evaluation_only", "/private_truth")), "Non-public mount seen")
    cv2.setNumThreads(1)
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    pools = sorted({p["num_threads"] for p in threadpool_info()})
    require(limits == [MEMORY]*2 and pools == [1] and cv2.getNumThreads() == 1, "Tracking worker resources differ")
    seq = read_public_sequence(Path("/input"), sid)
    sides = dict(zip(SIDES, (seq.a, seq.b), strict=True))
    inv_k = np.linalg.inv(seq.camera.intrinsics)
    frames = []
    for frame in original["frames"]:
        side, index = frame["camera"], frame["frame"]
        if index in ENDPOINTS:
            frozen = job["probe"][side][str(index)]
            require(frame["peaks"] == frozen["baseline"] and frame["timestamp_s"] == frozen["timestamp_s"], "F0 endpoint changed")
            frame = {**frame, "peaks": enrich(sides[side].images[index], frozen, inv_k, model)}
        frames.append(frame)
    require(track_windows(original["frames"], original["windows"], job["config"]) == original["variants"],
            "Original tracker did not replay exactly")
    replay = {**original, "frames": frames, "variants": track_windows(frames, original["windows"], job["config"])}
    pending = Path("/output/result.pending")
    write(pending, {"opaque_id": sid, "job_sha256": digest(job_path), "isolation": iso,
                    "arrays": {side: exposure_digest(value) for side, value in sides.items()},
                    "limits": limits, "threads": pools, "opencv_threads": cv2.getNumThreads(), "tracking": replay})
    pending.rename(pending.with_name("result.json"))


if __name__ == "__main__":
    main()
