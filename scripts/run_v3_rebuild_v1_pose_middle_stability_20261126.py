#!/usr/bin/env python3
"""Freeze, run, and independently replay an artificial endpoint/middle perturbation control."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
import run_v3_rebuild_v1_mechanism_artificial_20261125 as fixture
import v3_rebuild_v1_pose_middle_stability_worker as worker
from dualstar.io.v3_reader import read_scene

ROOT, PYTHON = geom.ROOT, geom.PYTHON
RUN_ID = "20261126_v3_rebuild_v1_pose_middle_stability_v1"
RUN = ROOT / "runs" / RUN_ID
SPEC = ROOT / "docs/审查附件/v3_rebuild_v1端点中帧稳定性机制对照预登记_v1.0.md"
MAIN = ROOT / "技术实施方案_从零实现_完整版_20261117.md"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.63.md"
LAUNCHER = Path(__file__).with_name("run_v3_rebuild_v1_pose_middle_stability_screen_20261126.sh").resolve()
WORKER = Path(worker.__file__).resolve()
ATTRIBUTION = ROOT / "reports/20261125_v3_rebuild_v1_heldout_dev_pose_noise_attribution_v2.json"
UPSTREAM_DEV = ROOT / "runs/20261125_v3_rebuild_v1_heldout_dev_v1/summary.json"
UPSTREAM_GATE = ROOT / "runs/20261125_v3_rebuild_v1_mechanism_v1/verification.json"
CONTROLS = ("nominal", "low_parallax", "indistinguishable")
TIMES = (0., .5, 1.)
N, REPEATS = 5, 5
SIGMA, LOW_SCALE = 2e-4, .2
TIE, STRONG_J, POSE_RAD = 1e-8, 100., .01
DEPTH_MARGIN, PARALLAX_FLOOR = 1e-9, 1e-10
WALL_S, RESERVE_S = 30., 2.
canonical, digest, sha = geom.canonical, geom.sha_bytes, geom.sha_file


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or invalid receipt: {path}")
    return json.loads(path.read_bytes())


def seal(path, value, verify=False):
    if verify or path.exists() or path.is_symlink():
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == canonical(value),
                f"Missing or changed immutable receipt: {path}")
    else:
        geom.store(path, value)
    return sha(path)


def domain(control, label):
    return digest(f"{RUN_ID}|{control}|{label}".encode())


def rng(control, label):
    return np.random.Generator(np.random.PCG64(int(domain(control, label)[:32], 16)))


def paired_domain(control):
    return "nominal" if control == "low_parallax" else control


def parameters(control):
    require(control in CONTROLS, "Unregistered control")
    source = "lowinfo" if control == "indistinguishable" else "nominal"
    start, end, r, center = fixture.parameters(source)
    return start, end, r, center * LOW_SCALE if control == "low_parallax" else center


def identity(control):
    ids = {cam: rng(paired_domain(control), f"permute-{cam}").permutation(fixture.CS[cam]).tolist()
           for cam in ("A", "B")}
    b = sorted(ids["B"])
    a_order = sorted(range(N), key=ids["A"].__getitem__)
    truth = [b.index(ids["B"][i]) for i in a_order]
    swap = truth.copy()
    u, v = a_order.index(0), a_order.index(1)
    swap[u], swap[v] = swap[v], swap[u]
    # Ordering carries no information about the ground-truth slot.
    return ids, truth, sorted([truth, swap])


def observations(control, arm, repeat):
    start, end, r, center = parameters(control)
    ids, _, _ = identity(control)
    require(arm in {"endpoint", "middle", "clean_middle"} and 0 <= repeat < REPEATS
            and (arm != "clean_middle" or repeat == 0), "Unregistered observation view")
    rows = []
    for epoch, t in enumerate(TIMES):
        if arm == "endpoint" and epoch == 1:
            continue
        a = (1.-t)*start + t*end
        perturb = repeat > 0 and (arm == "endpoint" or arm == "middle" and epoch == 1)
        for cam, points in (("A", a), ("B", (a - center) @ r.T)):
            for target, tracklet in enumerate(ids[cam]):
                source = 0 if cam == "A" and target == 1 and control == "indistinguishable" else target
                offset = (rng(paired_domain(control), f"noise|{arm}|{repeat}|{cam}|{epoch}|{source}")
                          .normal(0., SIGMA, size=2)) if perturb else np.zeros(2)
                ray = geom.observed_ray(points[source], offset)
                require(ray[2] >= math.cos(math.radians(geom.FOV_HALF_DEG)), "Out-of-field fixture")
                rows.append({"epoch": (1 if epoch == 2 and arm == "endpoint" else epoch), "camera": cam,
                             "tracklet": tracklet, "bearing": ray.tolist(), "sigma_rad": SIGMA, "frame_time_s": t})
    return sorted(rows, key=lambda row: (row["epoch"], row["camera"], row["tracklet"]))


def case_id(control, arm, repeat):
    return f"{arm}_{control}_{repeat:02d}"


def case_roster():
    return {case_id(c, arm, i): {"control": c, "arm": arm, "repeat": i,
                                 "K": 2 if arm == "endpoint" else 3}
            for c in CONTROLS for arm in ("endpoint", "clean_middle", "middle")
            for i in range(1 if arm == "clean_middle" else REPEATS)}


def registration():
    previous, contrast, attribution = map(load, (UPSTREAM_DEV, UPSTREAM_GATE, ATTRIBUTION))
    require(previous["status"] == "STOP_HELDOUT_DEV" and contrast["status"] == "PASS_ARTIFICIAL_MECHANISM_GATE"
            and attribution["status"] == "PASS_READONLY_ATTRIBUTION"
            and attribution["source_hashes"]["summary"] == sha(UPSTREAM_DEV), "Previous evidence binding drift")
    sources = (Path(__file__).resolve(), WORKER, LAUNCHER, SPEC, PLAN, Path(geom.__file__).resolve(),
               Path(fixture.__file__).resolve())
    return {"schema_version": "v3-pose-middle-stability-registration-v1", "run_id": RUN_ID,
            "date": "2026-11-26", "role": "artificial_control_only", "confirmation_policy": "candidate_only",
            "N": N, "times_s": list(TIMES), "repeats_per_arm": REPEATS, "independent_dev_parents": 0,
            "sigma_rad": SIGMA, "low_baseline_factor": LOW_SCALE,
            "noise": "PCG64(first128 SHA256 run|domain|noise|arm|rep|cam|epoch|target); nominal/low share draws; negative A01 share ray and draw",
            "controls": {c: {"mappings": identity(c)[2], "ordered_geometry_sha256": digest(canonical({
                "geometry": [arr.tolist() for arr in parameters(c)], "ids": identity(c)[0]}))} for c in CONTROLS},
            "case_roster": case_roster(),
            "criteria": {"numeric_tie_rel": TIE, "strong_J": STRONG_J, "pose_angle_rad": POSE_RAD,
                         "depth_margin": DEPTH_MARGIN, "parallax_floor": PARALLAX_FLOOR,
                         "development_release": False},
            "start_seed": {"global": worker.GLOBAL_SEED, "family": worker.SEED_FAMILY,
                           "anchor": worker.SEED_ANCHOR, "five_point_subsets": worker.FIVE_POINT_SUBSETS,
                           "starts_per_candidate": worker.STARTS_PER_CANDIDATE},
            "fit": worker.FIT, "resources": {"wall_s": WALL_S, "publish_reserve_s": RESERVE_S,
                                            "as_bytes": worker.AS_BYTES, "threads": 1, "terminal_retries": 0},
            "python": str(PYTHON), "python_version": sys.version.split()[0],
            "distributions": {p: importlib.metadata.version(p) for p in
                              ("numpy", "scipy", "opencv-python-headless", "threadpoolctl")},
            "upstream": {str(p.relative_to(ROOT)): sha(p) for p in (UPSTREAM_DEV, UPSTREAM_GATE, ATTRIBUTION)},
            "source": {**geom.source_hashes(), **{str(p.relative_to(ROOT)): sha(p) for p in sources}}}


def scene_path(root, case, opaque):
    return root / case / "public" / "solver_input" / f"{opaque}.jsonl"


def public_blobs(case, spec):
    opaque = digest(f"{RUN_ID}|{case}".encode())[:16]
    rows = observations(spec["control"], spec["arm"], spec["repeat"])
    files = {"tasks.csv": f"opaque_id\n{opaque}\n".encode(),
             "solver_input/_meta.json": canonical(geom.PUBLIC_META),
             f"solver_input/{opaque}.jsonl": b"".join(map(canonical, rows))}
    return opaque, files


def prepare_views(reg, reg_sha, sealed):
    outer = RUN / "views"
    roster = reg["case_roster"]
    metadata = {}
    for case, spec in roster.items():
        opaque, files = public_blobs(case, spec)
        metadata[case] = {**spec, "opaque": opaque, "public_sha256": {k: digest(v) for k, v in files.items()},
                          "input_sha256": digest(files[f"solver_input/{opaque}.jsonl"])}
    truths = {c: {"control": c, "true_mapping": identity(c)[1]} for c in CONTROLS}
    if not outer.exists():
        require(not sealed, "Missing view tree")
        with tempfile.TemporaryDirectory(dir=RUN, prefix=".views-") as temp:
            tmp = Path(temp) / "views"
            (tmp / "private").mkdir(parents=True, mode=0o700)
            for c, value in truths.items():
                geom.store(tmp / "private" / f"{c}.json", value)
            for case, spec in roster.items():
                _, files = public_blobs(case, spec)
                for name, contents in files.items():
                    target = tmp / case / "public" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as handle:
                        handle.write(contents)
                        handle.flush()
                        os.fsync(handle.fileno())
            os.replace(tmp, outer)
    require(not outer.is_symlink() and {p.name for p in outer.iterdir()} == set(roster) | {"private"}, "View roster drift")
    batches = {}
    for case, meta in metadata.items():
        public = outer / case / "public"
        require(not (outer / case).is_symlink() and geom.public_hashes(public) == meta["public_sha256"],
                f"Public bytes drift: {case}")
        batch = read_scene(scene_path(outer, case, meta["opaque"]), scene_id=meta["opaque"])
        batch.require_core(n_supported=(N,), k_supported=(meta["K"],))
        batches[case] = batch
    audit_inputs(batches, reg)
    manifest = {"registration_sha256": reg_sha, "cases": metadata,
                "private_sha256": {c: digest(canonical(truth)) for c, truth in truths.items()}}
    return batches, manifest, seal(RUN / "generation_lock.json", manifest, sealed)


def equal_epochs(left, right, left_indices, right_indices):
    return all(np.array_equal(getattr(left, f"tracklet_ids_{cam}"), getattr(right, f"tracklet_ids_{cam}")) and
               all(np.array_equal(getattr(left, f"{field}_{cam}{suffix}")[left_indices],
                                  getattr(right, f"{field}_{cam}{suffix}")[right_indices])
                   for field, suffix in (("times", "_s"), ("bearing", ""), ("sigma", "_rad"), ("valid", "")))
               for cam in ("a", "b"))


def audit_inputs(batches, reg):
    for c in CONTROLS:
        base = batches[case_id(c, "endpoint", 0)]
        clean = batches[case_id(c, "clean_middle", 0)]
        require(equal_epochs(base, clean, [0, 1], [0, 2]), "Clean K=2/3 endpoint mismatch")
        for i in range(REPEATS):
            end = batches[case_id(c, "endpoint", i)]
            mid = batches[case_id(c, "middle", i)]
            require(equal_epochs(base, mid, [0, 1], [0, 2]), "Mid-arm endpoint drift")
            require(equal_epochs(end, base, [0, 1], [0, 1]) == (i == 0), "Wrong endpoint intervention")
            require(equal_epochs(mid, clean, [1], [1]) == (i == 0), "Wrong middle intervention")
            for batch in (end, mid, clean):
                require(np.array_equal(batch.times_a_s[:, 0], [0., 1.] if batch.k == 2 else TIMES), "Epoch drift")
                require(np.all(batch.sigma_a_rad == SIGMA) and np.all(batch.sigma_b_rad == SIGMA), "Sigma drift")
                if c == "indistinguishable":
                    m0, m1 = reg["controls"][c]["mappings"]
                    u, v = [j for j in range(N) if m0[j] != m1[j]]
                    require(np.array_equal(batch.bearing_a[:, u], batch.bearing_a[:, v]), "Swap symmetry lost")
    for arm, count in (("endpoint", REPEATS), ("middle", REPEATS), ("clean_middle", 1)):
        for i in range(count):
            a, b = (batches[case_id(c, arm, i)] for c in ("nominal", "low_parallax"))
            require(np.array_equal(a.tracklet_ids_a, b.tracklet_ids_a)
                    and np.array_equal(a.tracklet_ids_b, b.tracklet_ids_b)
                    and np.array_equal(a.bearing_a, b.bearing_a), "Paired low-baseline control mismatch")


def worker_command(case, request):
    template = geom.worker_command(RUN / "views" / case, {})
    argv = template[:template.index("/runtime/bin/python")]
    mount = argv.index("--remount-ro")
    argv[mount:mount] = ["--ro-bind", str(WORKER), f"/app/{WORKER.name}"]
    return argv + ["/usr/bin/prlimit", f"--as={worker.AS_BYTES}:{worker.AS_BYTES}", "--", "/runtime/bin/python",
                   "-B", f"/app/{WORKER.name}", json.dumps(request, allow_nan=False, sort_keys=True)]


def run_worker(label, case, view, upstream, request, sealed):
    path = RUN / "receipts" / f"{label}.json"
    identity_record = {"case": case, "input_sha256": view["input_sha256"], "upstream_sha256": upstream,
                       "public_sha256": view["public_sha256"], "request": request}
    started = time.monotonic()
    require(geom.public_hashes(RUN / "views" / case / "public") == view["public_sha256"], "Mount drift at dispatch")
    if sealed or path.exists() or path.is_symlink():
        receipt = load(path)
        require(set(receipt) == set(identity_record) | {"wall_s", "payload", "payload_sha256"}
                and all(receipt[k] == v for k, v in identity_record.items()), f"Receipt binding drift: {label}")
    else:
        absolute = started + WALL_S
        try:
            proc = subprocess.run(worker_command(case, {**request, "deadline": absolute - RESERVE_S}),
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=max(0., absolute-time.monotonic()))
            if proc.returncode or proc.stderr.strip():
                payload = {"worker_state": "worker_failed", "exit_code": proc.returncode, "stderr": proc.stderr[-2000:]}
            else:
                payload = json.loads(proc.stdout)
                require(isinstance(payload, dict), "Invalid worker JSON object")
                canonical(payload)
        except subprocess.TimeoutExpired:
            payload = {"worker_state": "wall_timeout"}
        except (OSError, RuntimeError, ValueError) as exc:
            payload = {"worker_state": "worker_failed", "reason": str(exc)}
        raw = canonical(payload)
        with tempfile.TemporaryFile(dir=RUN) as buffer:
            buffer.write(raw)
            buffer.flush()
            os.fsync(buffer.fileno())
            wall = time.monotonic() - started
        receipt = {**identity_record, "payload": payload, "payload_sha256": digest(raw), "wall_s": wall}
        seal(path, receipt)
        print(f"locked {label} {payload.get('worker_state')} {wall:.3f}s", flush=True)
    payload, wall = receipt["payload"], receipt["wall_s"]
    require(receipt["payload_sha256"] == digest(canonical(payload)) and math.isfinite(wall) and wall >= 0.,
            f"Worker payload hash or timing drift: {label}")
    require(payload.get("worker_state") in {"returned", "wall_timeout", "worker_failed"}, f"Invalid terminal state: {label}")
    if payload["worker_state"] != "returned":
        return payload["worker_state"], None, sha(path), wall, None
    resources = payload["resources"]
    require((payload["role"], payload["scene_id"], payload["input_sha256"], payload["N"], payload["K"],
             payload["core_reasons"], payload["confirmation_policy"], payload["isolation"]) == (
                 request["role"], view["opaque"], view["input_sha256"], N, view["K"], [], "candidate_only",
                 {"public_read_only": True, "private_not_mounted": True})
            and resources["as_bytes"] == worker.AS_BYTES and resources["numeric_threads"] == 1
            and 0. <= payload["algorithm_elapsed_s"] <= wall and 0 < resources["peak_rss_kib"] <= worker.AS_BYTES//1024,
            f"Resource, input or isolation contract drift: {label}")
    return ("returned" if wall <= WALL_S else "wall_budget_overrun", payload["result"], sha(path),
            wall, resources["peak_rss_kib"])


def independent_score(batch, mapping, pose, epochs):
    """Independent tangent projection and two-column depth least squares; no fit or objective module."""
    r, t = worker.unpack_pose(pose)
    essential = np.cross(t, r.T).T
    zs, depths, sines, conditions = [], [], [], []
    for epoch in epochs:
        for a, b in enumerate(mapping):
            ua, ub = batch.bearing_a[epoch, a], batch.bearing_b[epoch, b]
            sa, sb = batch.sigma_a_rad[epoch, a], batch.sigma_b_rad[epoch, b]
            ea, etb = essential @ ua, essential.T @ ub
            variance = sa**2 * np.linalg.norm(np.cross(ua, etb))**2 + sb**2 * np.linalg.norm(np.cross(ub, ea))**2
            zs.append(float((ub @ ea) / math.sqrt(max(worker.V_FLOOR, variance))))
            ru = r @ ua
            sine = float(np.linalg.norm(np.cross(ru, ub)))
            sines.append(sine)
            if sine > PARALLAX_FLOOR:
                depths.extend(np.linalg.lstsq(np.column_stack((ru, -ub)), -t, rcond=None)[0].tolist())
                conditions.append((1 + abs(float(ru @ ub))) / sine)
    stable = len(depths) == 2*len(zs)
    return {"J": math.fsum(z*z for z in zs), "whitened": zs,
            "positive_depth": bool(stable and min(depths) > DEPTH_MARGIN), "depth_min": min(depths, default=None),
            "parallax_sine_min": min(sines), "depth_condition_max": max(conditions) if stable else None}


def compare_score(actual, expected):
    require(actual["positive_depth"] == expected["positive_depth"] and
            math.isclose(actual["J"], expected["J"], abs_tol=1e-8, rel_tol=1e-8), "Independent J/depth replay disagrees")
    for key in ("depth_min", "parallax_sine_min", "depth_condition_max"):
        a, b = actual[key], expected[key]
        require((a is None and b is None) or (a is not None and b is not None and
                math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-6)), f"Independent {key} replay disagrees")
    if "whitened" in actual:
        require(len(actual["whitened"]) == len(expected["whitened"]) and
                np.allclose(actual["whitened"], expected["whitened"], rtol=1e-8, atol=1e-8), "Residual replay disagrees")


def decision(scores):
    if scores is None:
        return {"state": "not_scored", "slot": None, "delta_J_slot1_minus_slot0": None, "strong": False}
    j0, j1 = (row["J"] for row in scores)
    gap = j1-j0
    valid = all(row["positive_depth"] for row in scores)
    ranked = valid and abs(gap) > TIE*max(1., abs(j0), abs(j1))
    state = "ranked_candidate" if ranked else "keep_both" if valid else "unresolved_depth"
    return {"state": state, "slot": int(gap < 0.) if ranked else None, "delta_J_slot1_minus_slot0": gap,
            "strong": ranked and abs(gap) >= STRONG_J}


def pose_distance(left, right):
    r0, t0 = worker.unpack_pose(left)
    r1, t1 = worker.unpack_pose(right)
    r = r1 @ r0.T
    sine = np.linalg.norm([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]]) / 2
    b0, b1 = -r0.T @ t0, -r1.T @ t1
    return {"rotation_rad": math.atan2(float(sine), float((np.trace(r)-1)/2)),
            "directed_baseline_a_rad": math.atan2(float(np.linalg.norm(np.cross(b0, b1))), float(b0 @ b1))}


def neighborhood(selected, baseline, attempts):
    if selected is None or baseline is None:
        return {"class": "unresolved_fit"}
    dist = pose_distance(selected["pose"], baseline["pose"])
    close_starts = [a["start"] for a in attempts if a["complete"] and a["positive_depth"]
                    and max(pose_distance(selected["pose"], a["pose"]).values()) <= POSE_RAD]
    return {**dist, "current_start": selected["start"], "clean_start": baseline["start"],
            "close_clean_start_indices": close_starts,
            "class": ("near_clean_selected" if max(dist.values()) <= POSE_RAD else
                      "matches_alternative_clean_fit" if close_starts else "large_unmatched_shift")}


def assess_fit(result, batch, mappings, starts):
    fits = result["fits"]
    require([fit["mapping_columns"] for fit in fits] == mappings, "Endpoint candidate roster changed")
    for fit, mapping in zip(fits, mappings, strict=True):
        attempts = fit["attempts"]
        complete = len(attempts) == len(starts) and all(a["complete"] for a in attempts)
        require(fit["complete"] == complete and len(attempts) <= len(starts) and
                [a["start"] for a in attempts] == list(range(len(attempts))), "Endpoint start ledger changed")
        best = worker.ranked_fit_rows(attempts)
        require(fit["best"] == best, "Best feasible endpoint ledger changed")
        for a in attempts:
            if a["J"] is not None:
                compare_score(a, independent_score(batch, mapping, a["pose"], (0, 1)))
    return fits


def execute(verify=False):
    paths = [RUN / n for n in ("registration.json", "generation_lock.json", "starts_lock.json", "endpoint_lock.json",
                               "prediction_lock.json", "summary.json")]
    reached = [p.exists() for p in paths]
    require(reached[0] and reached == sorted(reached, reverse=True), "Missing registration or earlier phase lock")
    rpath, gpath, spath, epath, ppath, out = paths
    reg = registration()
    rsha = seal(rpath, reg, True)
    batches, generation, gsha = prepare_views(reg, rsha, verify or gpath.exists())
    print(f"audit inputs: {len(batches)} views; K=2/3 pairing and swap symmetry passed; generation={gsha}", flush=True)
    cases = generation["cases"]
    receipts = {}

    def stage(label, case, upstream, request, sealed):
        result, payload, receipt, wall, rss = run_worker(label, case, cases[case], upstream, request, sealed)
        receipts[label] = {"state": result, "sha256": receipt, "wall_s": wall, "peak_rss_kib": rss}
        return result, payload

    st_by_control = {}
    for c in CONTROLS:
        case = case_id(c, "endpoint", 0)
        mappings = reg["controls"][c]["mappings"]
        state, raw = stage(f"start_{c}", case, gsha, {"role": "start", "mappings": mappings}, verify or spath.exists())
        starts = raw["starts"] if state == "returned" else None
        if starts is not None:
            require(len(starts) == 2*worker.STARTS_PER_CANDIDATE, "Start roster drift")
            for s in starts:
                worker.unpack_pose(s["pose"])
        st_by_control[c] = starts
    ssha = seal(spath, {"generation_sha256": gsha, "starts": st_by_control, "receipts": receipts.copy()}, verify or spath.exists())

    fits, endpoint_state = {}, {}
    for c in CONTROLS:
        mappings = reg["controls"][c]["mappings"]
        for i in range(REPEATS):
            case = case_id(c, "endpoint", i)
            starts = st_by_control[c]
            state, raw = ("no_locked_starts", None) if starts is None else stage(f"fit_{case}", case, ssha, {
                "role": "fit", "mappings": mappings, "starts": starts}, verify or epath.exists())
            fits[case] = assess_fit(raw, batches[case], mappings, starts) if state == "returned" else None
            endpoint_state[case] = (state if fits[case] is None else "incomplete_fit" if not all(x["complete"] for x in fits[case])
                                    else "no_feasible_pair" if any(x["best"] is None for x in fits[case]) else "complete")
    esha = seal(epath, {"starts_sha256": ssha, "fits": fits, "states": endpoint_state, "receipts": receipts.copy()},
                verify or epath.exists())
    print(f"audit handoff: endpoint-only fits bound to fixed starts; states={dict(Counter(endpoint_state.values()))}; endpoint={esha}",
          flush=True)

    predictions = {c: {"endpoint": [], "middle": []} for c in CONTROLS}
    for c in CONTROLS:
        mappings = reg["controls"][c]["mappings"]
        for arm in ("endpoint", "middle"):
            for i in range(REPEATS):
                source = case_id(c, "endpoint", i if arm == "endpoint" else 0)
                target = case_id(c, "clean_middle", 0) if arm == "endpoint" else case_id(c, "middle", i)
                poses, result, state = None, None, endpoint_state[source]
                if state == "complete":
                    poses = [row["best"]["pose"] for row in fits[source]]
                    state, result = stage(f"score_{case_id(c, arm, i)}", target, esha,
                                          {"role": "score", "mappings": mappings, "poses": poses}, verify or ppath.exists())
                if state != "returned":
                    scores = None
                else:
                    scores = result["cross"]
                    require(len(scores) == 2 and all(len(row) == 2 for row in scores), "Middle score grid drift")
                    require(result["diagonal"] == [scores[i][i] for i in range(2)], "Wrong middle score diagonal")
                    for j, pose in enumerate(poses):
                        for k, mapping in enumerate(mappings):
                            compare_score(scores[j][k], independent_score(batches[target], mapping, pose, (1,)))
                predictions[c][arm].append({"repeat": i, "pose_case": source, "score_case": target, "state": state,
                    "cross": scores, "decision": decision(None if scores is None else [scores[j][j] for j in range(2)])})
        base0, base1 = (predictions[c][arm][0] for arm in ("endpoint", "middle"))
        require(base0["pose_case"] == base1["pose_case"] and base0["cross"] == base1["cross"]
                and base0["decision"] == base1["decision"], "Baseline arms disagree")
    psha = seal(ppath, {"endpoint_sha256": esha, "confirmation_policy": "candidate_only", "rows": predictions,
                       "receipts": receipts.copy()}, verify or ppath.exists())
    print(f"audit predictions: isolated fixed-pose replay finished; prediction={psha}", flush=True)

    controls = {}
    for c in CONTROLS:
        truth_file = RUN / "views" / "private" / f"{c}.json"
        truth = load(truth_file)
        require(sha(truth_file) == generation["private_sha256"][c] and truth["control"] == c, "Private label drift")
        true_slot = reg["controls"][c]["mappings"].index(truth["true_mapping"])
        output = {"true_slot": true_slot}
        baseline = fits[case_id(c, "endpoint", 0)]
        variations = []
        for i in range(REPEATS):
            current = fits[case_id(c, "endpoint", i)]
            variations.append([neighborhood(current[j]["best"] if current else None, baseline[j]["best"] if baseline else None,
                                            baseline[j]["attempts"] if baseline else []) for j in range(2)])
        output["endpoint_pose_vs_clean"] = variations
        for arm, rows in predictions[c].items():
            evidence = []
            for row in rows:
                d, scores = row["decision"], row["cross"]
                delta = d["delta_J_slot1_minus_slot0"]
                s = d["slot"]
                evidence.append({"repeat": row["repeat"], "status": row["state"], **d,
                    "truth_relative_order": (d["state"] if s is None else "truth_lower" if s == true_slot else "competitor_lower"),
                    "delta_J_competitor_minus_truth": delta if true_slot == 0 or delta is None else -delta,
                    "diag_positive_depth": None if scores is None else [scores[j][j]["positive_depth"] for j in range(2)]})
            output[arm] = evidence
        controls[c] = output
    neg = predictions["indistinguishable"]
    negative_rows = neg["endpoint"] + neg["middle"]
    negative_invariance = all(row["cross"] is not None and all(
        left["positive_depth"] == right["positive_depth"] and decision([left, right])["slot"] is None
        and math.isclose(left["J"], right["J"], abs_tol=TIE, rel_tol=TIE) for left, right in row["cross"])
        for row in negative_rows)
    neg_fit = all(row["decision"]["state"] == "keep_both" for row in negative_rows)
    positive_baseline = all(controls[c]["endpoint"][0]["truth_relative_order"] == "truth_lower" and
                            controls[c]["endpoint"][0]["strong"] for c in ("nominal", "low_parallax"))
    require(registration() == reg, "Sources or previous evidence changed during run")
    require({p.stem for p in (RUN / "receipts").glob("*.json")} == set(receipts), "Unexpected receipt roster")
    technical_ok = len(receipts) == 48 and all(x["state"] == "returned" for x in receipts.values()) and all(
        s == "complete" for s in endpoint_state.values())
    walls = [r["wall_s"] for r in receipts.values()]
    out_summary = {"schema_version": "v3-pose-middle-stability-summary-v1", "scope": "artificial_control_only",
        "status": "PASS_STABILITY_DIAGNOSTIC" if technical_ok and neg_fit and negative_invariance and positive_baseline
                  else "STOP_STABILITY_DIAGNOSTIC",
        "registration_sha256": rsha, "generation_sha256": gsha, "starts_sha256": ssha, "endpoint_sha256": esha,
        "prediction_sha256": psha, "case_count": len(cases), "worker_receipts": len(receipts),
        "gates": {"technical_complete": technical_ok, "negative_diagonal_all_ties": neg_fit,
                  "negative_shared_pose_invariance": negative_invariance, "clean_positive_baselines": positive_baseline},
        "resources": {"worker_states": dict(Counter(r["state"] for r in receipts.values())),
                      "median_wall_s": statistics.median(walls), "max_wall_s": max(walls),
                      "max_peak_rss_kib": max((r["peak_rss_kib"] or 0 for r in receipts.values()), default=0)},
        "pose_fit_states": dict(Counter(endpoint_state.values())), "controls": controls,
        "independent_dev_parents": 0, "deployable_reranker_registered": False,
        "action": "ARCHIVE_DIAGNOSTIC_DO_NOT_OPEN_NEW_DEV", "confirmation_policy": "candidate_only"}
    seal(out, out_summary, verify or out.exists())
    return out_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--register-only", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == PYTHON.resolve(), "Use the shuangxing environment")
    if args.register_only:
        require(MAIN.read_bytes() == PLAN.read_bytes(), "Current main plan does not match frozen v1.63")
        reg = registration()
        RUN.mkdir(mode=0o700, exist_ok=False)
        print(f'registered before generation: {seal(RUN / "registration.json", reg)}', flush=True)
    else:
        require(bool(os.environ.get("STY")), "Run or verify inside screen")
        require(RUN.is_dir() and not RUN.is_symlink(), "Missing registered run directory")
        fd = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if args.verify_only else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            if not (args.resume or args.verify_only):
                require({p.name for p in RUN.iterdir()} == {"registration.json"}, "Use --resume for a previously started run")
            result = execute(args.verify_only)
        finally:
            os.close(fd)
        print(json.dumps({"status": result["status"], "views": result["case_count"], "workers": result["worker_receipts"],
                          "gates": result["gates"], "readonly_replay": args.verify_only}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
