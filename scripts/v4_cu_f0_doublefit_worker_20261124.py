"""Use the frozen artificial two-PSF rule on registered public endpoint frames."""

import ast
import math
from pathlib import Path
import resource
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import read_public_sequence, sequence_id
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import exposure_digest, isolation_receipt


MEMORY, ENDPOINTS = 2**31, (22, 38)
BASE, SIDES = 5., ("A", "B")
TOY_FILENAME = "probe_v4_cu_f0_psf_toy_20261124.py"
FIT_NAMES = {"_grid", "_psf", "_model", "_predict", "FIT_GRID", "GENERATION_GRID", "SIDE", "BIAS", "READ_E",
             "SIGMA", "FLUX_UNIT", "MIN_DELTA_W", "MIN_FLUX", "MIN_RATIO", "MIN_SEP", "MAX_SEP",
             "MAX_CENTER_STD", "HIT_RADIUS", "SEED_BASE", "ITERATIONS", "SQRT2PI"}


def _fit_from_frozen_source(path):
    """Load only the existing numerical fit, not the toy generator or host driver."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    body, seen = [], set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {name.id for target in node.targets for name in ast.walk(target) if isinstance(name, ast.Name)}
        elif isinstance(node, ast.FunctionDef):
            names = {node.name}
        else:
            continue
        if names and names <= FIT_NAMES:
            body.append(node)
            seen |= names
    require(seen == FIT_NAMES, "Frozen toy fit extraction differs")
    exports = {"math": math, "np": np, "least_squares": least_squares}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), exports)
    return exports["_predict"]


def _cluster(peaks, indices):
    remaining = set(indices)
    groups = []
    while remaining:
        group = {min(remaining)}
        remaining -= group
        while True:
            joins = {j for i in group for j in remaining
                     if np.hypot(peaks[i]["location"]["u"] - peaks[j]["location"]["u"],
                                 peaks[i]["location"]["v"] - peaks[j]["location"]["v"]) <= 4.0}
            if not joins:
                break
            group |= joins
            remaining -= joins
        groups.append(sorted(group, key=lambda i: (-peaks[i]["score"], i)))
    return groups


def _point(peak):
    return peak["location"]["u"], peak["location"]["v"]


def _frame(image, peaks, predict):
    usable = [i for i, p in enumerate(peaks) if p["status"] == "ok" and p["score"] >= BASE]
    replacements = {}
    attempts = []
    for group in _cluster(peaks, usable):
        if len(group) != 1:
            continue
        i = group[0]
        peak = peaks[i]
        u, v = _point(peak)
        x, y = int(round(u)), int(round(v))
        if x < 5 or y < 5 or x >= image.shape[1] - 5 or y >= image.shape[0] - 5:
            continue
        raw = image[y-5:y+6, x-5:x+6]
        require(raw.shape == (11, 11), "Unexpected endpoint crop")
        candidate = predict(raw)
        pair = [(x + p, y + q) for p, q in candidate["points"]] if candidate["accepted"] else []
        reason = candidate["reason"]
        if pair:
            others = [_point(peaks[j]) for j in usable if j != i]
            others.extend(_point(r) for group in replacements.values() for r in group)
            if min(math.dist(p, (u, v)) for p in pair) > 1.5:
                reason = "no_component_near_parent"
            elif any(math.dist(p, q) <= 1.5 for p in pair for q in others):
                reason = "overlaps_other_detection"
        accepted = reason is None
        attempts.append({"source_detection": i, "accepted": accepted, "reason": reason,
                         "weighted_loss_improvement": candidate.get("weighted_loss_improvement"),
                         "fitted_separation_px": candidate.get("fitted_separation_px")})
        if accepted:
            replacements[i] = [{"status": "ok", "score": peak["score"], "doublefit_parent": i,
                                 "location": {"u": p, "v": q}} for p, q in pair]
    return [p for i, original in enumerate(peaks) for p in replacements.get(i, [original])], attempts


def main():
    [sid] = sys.argv[1:]
    sid = sequence_id(sid)
    job = load(Path("/config.json"))
    require(job["opaque_id"] == sid and job["frames"] == list(ENDPOINTS)
            and job["sides"] == list(SIDES), "Endpoint double-fit scene config differs")
    toy_path = Path(__file__).with_name(TOY_FILENAME)
    require(digest(toy_path) == job["fit_source_sha256"], "Different two-PSF fit source mounted")
    predict = _fit_from_frozen_source(toy_path)
    iso = isolation_receipt(sid)
    require(not any(Path(p).exists() for p in ("/legacy", "/evaluation_only", "/private_truth")),
            "A non-public mount was exposed to the endpoint worker")
    cv2.setNumThreads(1)
    limits = list(resource.getrlimit(resource.RLIMIT_AS))
    require(limits == [MEMORY, MEMORY] and set(p["num_threads"] for p in threadpool_info()) == {1}
            and cv2.getNumThreads() == 1, "Endpoint worker resource contract differs")
    seq = read_public_sequence(Path("/input"), sid)
    exposure_by_side = {"A": seq.a, "B": seq.b}
    predictions, exposure_hashes = {}, {}
    for side in SIDES:
        exposure = exposure_by_side[side]
        exposure_hashes[side] = exposure_digest(exposure)
        predictions[side] = {}
        for frame_id in ENDPOINTS:
            original = job["baseline"][side][str(frame_id)]
            updated, attempts = _frame(exposure.images[frame_id], original, predict)
            predictions[side][str(frame_id)] = {"timestamp_s": float(exposure.timestamps_s[frame_id]),
                "baseline": original, "doublefit": updated, "attempts": attempts}
    output = {"opaque_id": sid, "job_sha256": digest(Path("/config.json")), "isolation": iso,
              "arrays": exposure_hashes, "limits": limits,
              "native_threads": sorted({p["num_threads"] for p in threadpool_info()}),
              "opencv_threads": cv2.getNumThreads(), "predictions": predictions}
    pending = Path("/output/result.pending")
    write(pending, output)
    pending.rename(pending.with_name("result.json"))


if __name__ == "__main__":
    main()
