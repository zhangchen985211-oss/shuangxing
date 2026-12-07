"""Apply the frozen two-PSF decision to each original frame of the 17-frame window."""

from collections import Counter
import hashlib
import json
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


FRAMES = tuple(range(ENDPOINTS[0], ENDPOINTS[-1] + 1))


def digest_json(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def strip_split(peak):
    """Remove only the tracking fields added to a split component."""
    if "doublefit_parent" not in peak:
        return peak
    return {"status": peak["status"], "score": peak["score"], "doublefit_parent": peak["doublefit_parent"],
            "location": {k: peak["location"][k] for k in ("u", "v")}}


def refit_frame(image, peaks, inv_k, model):
    """Use the same fit and veto as the endpoint probe, preserving every unsplit peak."""
    fits = []

    def estimate(raw):
        fit = predict(raw, model)
        fits.append(fit)
        return fit

    lean, attempts = _frame(image, peaks, estimate)
    accepted = {a["source_detection"]: fit for a, fit in zip(attempts, fits, strict=True) if a["accepted"]}
    components, updated = Counter(), []
    for peak in lean:
        parent = peak.get("doublefit_parent")
        if parent is None:
            updated.append(peak)
            continue
        fit = accepted[parent]
        p = np.asarray(fit["component_covariance_px2"][components[parent]], dtype=float)
        components[parent] += 1
        xy = peak["location"]
        direction, basis, t = _bearing(xy["u"], xy["v"], p, inv_k)
        t = (t + t.T) / 2
        require(np.linalg.eigvalsh(p)[0] > 0 and np.linalg.eigvalsh(t)[0] > 0, "Nonpositive split covariance")
        updated.append({**peak, "flags": {"edge": False, "saturated": False, "merged": False},
                        "location": {**xy, "bearing": direction.tolist(), "tangent_basis": basis.tolist(),
                                     "covariance_px2": p.tolist(), "covariance_tangent_rad2": t.tolist(),
                                     "residual_rms_adu": fit["residual_rms_adu"]}})
    return updated, attempts


def main():
    [sid] = sys.argv[1:]
    sid = sequence_id(sid)
    job_path = Path("/config.json")
    job = load(job_path)
    original = job["original"]
    fit_path = Path(__file__).with_name(TOY_FILENAME)
    require(original["opaque_id"] == sid and digest(fit_path) == job["fit_sha256"], "Full-window configuration changed")
    model = SimpleNamespace(**_fit_from_frozen_source(fit_path).__globals__)
    iso = isolation_receipt(sid)
    require(not any(Path(p).exists() for p in ("/legacy", "/evaluation_only", "/private_truth")), "Non-public mount seen")
    cv2.setNumThreads(1)
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    pools = sorted({p["num_threads"] for p in threadpool_info()})
    require(limits == [MEMORY] * 2 and pools == [1] and cv2.getNumThreads() == 1, "Worker resource contract changed")
    seq = read_public_sequence(Path("/input"), sid)
    sides = dict(zip(SIDES, (seq.a, seq.b), strict=True))
    inv_k = np.linalg.inv(seq.camera.intrinsics)
    require([(f["camera"], f["frame"]) for f in original["frames"]] == [(c, i) for c in SIDES for i in FRAMES],
            "Unexpected continuous exposures")
    frames, all_attempts = [], []
    baseline_digests = {side: {} for side in SIDES}
    for frame in original["frames"]:
        side, index = frame["camera"], frame["frame"]
        exposure = sides[side]
        require(float(exposure.timestamps_s[index]) == frame["timestamp_s"], "Original timestamp changed")
        baseline_digests[side][str(index)] = digest_json(frame["peaks"])
        peaks, attempts = refit_frame(exposure.images[index], frame["peaks"], inv_k, model)
        if index in ENDPOINTS:
            probe = job["endpoint_probes"][side][str(index)]
            require(frame["peaks"] == probe["baseline"]
                    and [strip_split(p) for p in peaks] == probe["doublefit"]
                    and attempts == probe["attempts"], "Endpoint changed from its frozen two-PSF result")
        frames.append({**frame, "peaks": peaks})
        all_attempts.append({"camera": side, "frame": index, "attempts": attempts})
    require(track_windows(original["frames"], original["windows"], job["config"]) == original["variants"],
            "Original tracker did not replay exactly")
    tracking = {**original, "frames": frames, "variants": track_windows(frames, original["windows"], job["config"])}
    pending = Path("/output/result.pending")
    write(pending, {"opaque_id": sid, "job_sha256": digest(job_path), "isolation": iso,
                    "arrays": {side: exposure_digest(exposure) for side, exposure in sides.items()},
                    "limits": limits, "threads": pools, "opencv_threads": cv2.getNumThreads(),
                    "tracking": tracking, "refit_attempts": all_attempts,
                    "baseline_peak_sha256": baseline_digests})
    pending.rename(pending.with_name("result.json"))


if __name__ == "__main__":
    main()
